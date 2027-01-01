import EndymionMemory
import EndymionTools
import Foundation
import Synchronization
import Testing
@testable import EndymionRAG

@Suite("RAGPipeline (Hybrid FTS5 + Accelerate Int8 + RRF)", .timeLimit(.minutes(1)))
struct RAGPipelineTests {
    // MARK: - Local Test Doubles (Zero Network / Zero Metal)

    /// Thread-safe spy wrapping any `TextEmbeddingProvider` to verify `embed`, concurrency, and `unload` contracts.
    private final class SpyEmbedder: TextEmbeddingProvider, Sendable {
        struct State {
            var embedCallCount = 0
            var unloadCallCount = 0
            var activeEmbeds = 0
            var maxConcurrentEmbeds = 0
            var unloadWhileActiveCount = 0
            var shouldFailNextEmbed = false
        }

        private let inner: any TextEmbeddingProvider
        private let embedDelay: Duration?
        private let state = Mutex(State())

        var dimension: Int { inner.dimension }

        init(
            inner: any TextEmbeddingProvider = DeterministicHashEmbedder(),
            embedDelay: Duration? = nil
        ) {
            self.inner = inner
            self.embedDelay = embedDelay
        }

        var embedCallCount: Int { state.withLock { $0.embedCallCount } }
        var unloadCallCount: Int { state.withLock { $0.unloadCallCount } }
        var maxConcurrentEmbeds: Int { state.withLock { $0.maxConcurrentEmbeds } }
        var unloadWhileActiveCount: Int { state.withLock { $0.unloadWhileActiveCount } }

        func failNextEmbed() {
            state.withLock { $0.shouldFailNextEmbed = true }
        }

        func embed(texts: [String]) async throws -> [[Float]] {
            let shouldFail = state.withLock { s -> Bool in
                s.embedCallCount += 1
                s.activeEmbeds += 1
                s.maxConcurrentEmbeds = max(s.maxConcurrentEmbeds, s.activeEmbeds)
                if s.shouldFailNextEmbed {
                    s.shouldFailNextEmbed = false
                    return true
                }
                return false
            }
            defer {
                state.withLock { $0.activeEmbeds -= 1 }
            }
            if let embedDelay {
                try await Task.sleep(for: embedDelay)
            }
            if shouldFail {
                throw EmbeddingError.emptyResult
            }
            return try await inner.embed(texts: texts)
        }

        func unload() async {
            state.withLock { s in
                s.unloadCallCount += 1
                if s.activeEmbeds > 0 {
                    s.unloadWhileActiveCount += 1
                }
            }
            await inner.unload()
        }
    }

    /// Controlled embedder mapping exact texts to predefined vectors to test RRF math deterministically.
    private struct ControlledEmbedder: TextEmbeddingProvider, Sendable {
        let dimension: Int
        let vectorsBySubstring: [(substring: String, vector: [Float])]

        func embed(texts: [String]) async throws -> [[Float]] {
            texts.map { text in
                for entry in vectorsBySubstring where text.localizedCaseInsensitiveContains(entry.substring) {
                    return entry.vector
                }
                return [Float](repeating: 0.0, count: dimension)
            }
        }

        func unload() async {}
    }

    private final class MockTransport: WebDocsTransport, Sendable {
        private let calls = Mutex<[URL]>([])
        private let handler: @Sendable (URL) async throws -> (Data, HTTPURLResponse)

        init(handler: @escaping @Sendable (URL) async throws -> (Data, HTTPURLResponse)) {
            self.handler = handler
        }

        var callCount: Int { calls.withLock { $0.count } }

        func fetch(url: URL) async throws -> (Data, HTTPURLResponse) {
            calls.withLock { $0.append(url) }
            return try await handler(url)
        }
    }

    private struct StaticPublicResolver: HostResolver, Sendable {
        func resolveAddresses(host: String) async throws -> [String] {
            ["93.184.216.34"]
        }
    }

    private static func makeStore() throws -> MemoryStore {
        let database = try EndymionDatabase.inMemory()
        return MemoryStore(database: database)
    }

    private static func sampleLibraryURL() -> URL {
        // #filePath -> <WORKTREE>/Tests/EndymionRAGTests/RAGPipelineTests.swift
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent() // EndymionRAGTests
            .deletingLastPathComponent() // Tests
            .deletingLastPathComponent() // WORKTREE root
            .appendingPathComponent("sample-library", isDirectory: true)
    }

    private static func milliseconds(from duration: Duration) -> Double {
        Double(duration.components.seconds) * 1_000.0
            + Double(duration.components.attoseconds) / 1e15
    }

    // MARK: - Tests

    @Test("Indexes real sample-library/ CC0 notes and returns exact CS chunks in top-3 within 5 ms")
    func sampleLibraryIntegrationAndLatency() async throws {
        let libraryURL = Self.sampleLibraryURL()
        #expect(FileManager.default.fileExists(atPath: libraryURL.path))

        let store = try Self.makeStore()
        let pipeline = RAGPipeline(
            store: store,
            embedder: DeterministicHashEmbedder(),
            autoUnloadEmbedder: true
        )

        let indexedDocs = try await pipeline.indexDirectory(at: libraryURL, licenseTag: "cc0-1.0")
        // sample-library/ has README.md + 3 CC0 CS notes.
        #expect(indexedDocs.count >= 3)
        #expect(indexedDocs.contains { $0.title.contains("Concurrency") })
        #expect(indexedDocs.contains { $0.title.contains("Virtual Memory") })
        #expect(indexedDocs.contains { $0.title.contains("Raft") })
        #expect(await pipeline.indexedVectorCount >= 8)

        // Warm SQLite page cache and Accelerate dispatch once before timing assertions.
        _ = try await pipeline.search(query: "cache coherence", topK: 3)

        let clock = ContinuousClock()

        // 1. False sharing & cache line query.
        let t1Start = clock.now
        let falseSharingHits = try await pipeline.search(query: "false sharing cache line", topK: 3)
        let t1Ms = Self.milliseconds(from: t1Start.duration(to: clock.now))
        #expect(!falseSharingHits.isEmpty)
        #expect(
            falseSharingHits.contains {
                $0.documentTitle.contains("Concurrency")
                    && $0.headingPath.contains("Cache Lines and False Sharing")
                    && $0.content.localizedCaseInsensitiveContains("false sharing")
            }
        )
        #expect(t1Ms < 5.0, "false sharing query took \(t1Ms) ms (expected < 5 ms)")

        // 2. TLB shootdown & page fault query.
        let t2Start = clock.now
        let tlbHits = try await pipeline.search(query: "TLB shootdown page fault", topK: 3)
        let t2Ms = Self.milliseconds(from: t2Start.duration(to: clock.now))
        #expect(!tlbHits.isEmpty)
        #expect(
            tlbHits.contains {
                $0.documentTitle.contains("Virtual Memory")
                    && ($0.headingPath.contains("TLB Shootdown") || $0.content.localizedCaseInsensitiveContains("TLB shootdown"))
            }
        )
        #expect(t2Ms < 5.0, "TLB shootdown query took \(t2Ms) ms (expected < 5 ms)")

        // 3. Raft Figure 8 commit rule query.
        let t3Start = clock.now
        let raftHits = try await pipeline.search(query: "Raft Figure 8 commit rule", topK: 3)
        let t3Ms = Self.milliseconds(from: t3Start.duration(to: clock.now))
        #expect(!raftHits.isEmpty)
        #expect(
            raftHits.contains {
                $0.documentTitle.contains("Raft")
                    && $0.headingPath.contains("Figure 8 Commit Rule")
            }
        )
        #expect(t3Ms < 5.0, "Raft Figure 8 query took \(t3Ms) ms (expected < 5 ms)")

        // 4. Domain filtering restricts search strictly to the requested topic area (token-exact).
        let raftOnly = try await pipeline.search(query: "commit majority", domain: "Raft", topK: 5)
        #expect(!raftOnly.isEmpty)
        #expect(raftOnly.allSatisfy { $0.documentTitle.contains("Raft") })

        // Short token "os" must match ONLY os-virtual-memory.md, never "Across" in distributed-systems-raft.md.
        let osOnly = try await pipeline.search(query: "page table TLB virtual memory", domain: "os", topK: 5)
        #expect(!osOnly.isEmpty)
        #expect(osOnly.allSatisfy { $0.documentTitle.contains("Virtual Memory") })

        let raftAcrossWithOSFilter = try await pipeline.search(
            query: "Replicating a State Machine Across Unreliable Nodes",
            domain: "os",
            topK: 5
        )
        #expect(raftAcrossWithOSFilter.allSatisfy { $0.documentTitle.contains("Virtual Memory") })
        #expect(!raftAcrossWithOSFilter.contains { $0.documentTitle.contains("Raft") })
    }

    @Test("Re-indexing identical Markdown or directory is idempotent without duplicating chunks")
    func idempotentReindexing() async throws {
        let store = try Self.makeStore()
        let spy = SpyEmbedder()
        let pipeline = RAGPipeline(store: store, embedder: spy, autoUnloadEmbedder: true)

        let markdown = """
        # Memory Ordering

        ## Release-Acquire

        A release store synchronizes with a matching acquire load.
        """

        let firstDoc = try await pipeline.indexMarkdown(
            content: markdown,
            title: "Memory Ordering",
            licenseTag: "cc0"
        )
        let firstChunks = try store.fetchChunks(forDocument: firstDoc.id)
        let embedsAfterFirst = spy.embedCallCount
        #expect(embedsAfterFirst == 1)
        #expect(!firstChunks.isEmpty)

        // Second index of identical content returns the exact existing document and skips re-embedding.
        let secondDoc = try await pipeline.indexMarkdown(
            content: markdown,
            title: "Memory Ordering",
            licenseTag: "cc0"
        )
        #expect(secondDoc.id == firstDoc.id)
        #expect(try store.listStudyDocuments().count == 1)
        #expect(try store.fetchChunks(forDocument: firstDoc.id).count == firstChunks.count)
        #expect(spy.embedCallCount == embedsAfterFirst)

        // Calling indexDirectory twice on sample-library/ is idempotent with zero duplicate rows or extra embeds.
        let dirStore = try Self.makeStore()
        let dirSpy = SpyEmbedder()
        let dirPipeline = RAGPipeline(store: dirStore, embedder: dirSpy, autoUnloadEmbedder: true)
        let libraryURL = Self.sampleLibraryURL()

        let firstPassDocs = try await dirPipeline.indexDirectory(at: libraryURL, licenseTag: "cc0")
        let embedsAfterDirPass1 = dirSpy.embedCallCount
        let unloadsAfterDirPass1 = dirSpy.unloadCallCount
        let chunkCountAfterDirPass1 = try dirStore.fetchAllEmbeddedChunks().count

        let secondPassDocs = try await dirPipeline.indexDirectory(at: libraryURL, licenseTag: "cc0")
        #expect(secondPassDocs.map(\.id) == firstPassDocs.map(\.id))
        #expect(try dirStore.listStudyDocuments().count == firstPassDocs.count)
        #expect(try dirStore.fetchAllEmbeddedChunks().count == chunkCountAfterDirPass1)
        #expect(dirSpy.embedCallCount == embedsAfterDirPass1)
        #expect(dirSpy.unloadCallCount == unloadsAfterDirPass1)
    }

    @Test("Concurrent search and indexMarkdown share embedder leases without spurious cancellation or premature unload")
    func concurrentSearchAndIndexEmbedderLeasing() async throws {
        let store = try Self.makeStore()
        let spy = SpyEmbedder(embedDelay: .milliseconds(15))
        let pipeline = RAGPipeline(store: store, embedder: spy, autoUnloadEmbedder: true)

        // Seed one initial document so concurrent searches exercise the embedder too.
        _ = try await pipeline.indexMarkdown(
            content: "# Seed\n\nApple Silicon AMX accelerates matrix-vector operations.",
            title: "Seed"
        )
        let unloadsBeforeBurst = spy.unloadCallCount
        #expect(unloadsBeforeBurst == 1)

        try await withThrowingTaskGroup(of: Void.self) { group in
            for idx in 0..<4 {
                group.addTask {
                    let hits = try await pipeline.search(query: "Apple Silicon AMX \(idx)", topK: 3)
                    #expect(!hits.isEmpty)
                }
                group.addTask {
                    _ = try await pipeline.indexMarkdown(
                        content: "# Concurrent Note \(idx)\n\nUnique concurrent passage number \(idx) about memory models.",
                        title: "Concurrent Note \(idx)"
                    )
                }
            }
            try await group.waitForAll()
        }

        // Overlap really occurred, unload NEVER ran while any embed was active, and embedder unloaded once idle.
        #expect(spy.maxConcurrentEmbeds >= 2)
        #expect(spy.unloadWhileActiveCount == 0)
        #expect(spy.unloadCallCount > unloadsBeforeBurst)
        #expect(try store.listStudyDocuments().count == 5)
    }

    @Test("Respects autoUnloadEmbedder lifecycle on indexing, search, and embedding errors")
    func autoUnloadEmbedderLifecycle() async throws {
        let store = try Self.makeStore()
        let spyAuto = SpyEmbedder()
        let autoPipeline = RAGPipeline(store: store, embedder: spyAuto, autoUnloadEmbedder: true)

        _ = try await autoPipeline.indexMarkdown(
            content: "# Locks\n\nSpinlocks busy-wait while mutexes sleep.",
            title: "Locks"
        )
        #expect(spyAuto.unloadCallCount == 1)

        _ = try await autoPipeline.search(query: "spinlocks", topK: 3)
        #expect(spyAuto.unloadCallCount == 2)

        // Even when embedding throws an error, auto-unload must still release Metal memory.
        spyAuto.failNextEmbed()
        await #expect(throws: EmbeddingError.emptyResult) {
            _ = try await autoPipeline.indexMarkdown(
                content: "# Unique Failure Content\n\nShould still unload on failure.",
                title: "Failure Case"
            )
        }
        #expect(spyAuto.unloadCallCount == 3)

        // With autoUnloadEmbedder = false, embedder stays loaded.
        let spyManual = SpyEmbedder()
        let manualPipeline = RAGPipeline(
            store: try Self.makeStore(),
            embedder: spyManual,
            autoUnloadEmbedder: false
        )
        _ = try await manualPipeline.indexMarkdown(
            content: "# Cache\n\nSpatial locality exploits cache lines.",
            title: "Cache"
        )
        _ = try await manualPipeline.search(query: "spatial locality", topK: 3)
        #expect(spyManual.unloadCallCount == 0)
    }

    @Test("Indexes a temporary 2-page PDF via indexFile and preserves page 1 and page 2 citations")
    func temporaryPDFEndToEndCitationSearch() async throws {
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("endymion-rag-pdf-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let pdfURL = tempDir.appendingPathComponent("systems-handbook.pdf")
        try DocumentChunkerTests.writeTwoPageTestPDF(
            to: pdfURL,
            documentTitle: "Systems Handbook",
            page1Heading: "Cache Line Ping-Pong",
            page1Body: "False sharing occurs when two CPU cores repeatedly invalidate the same 128-byte cache line.",
            page2Heading: "Write-Ahead Logging Checkpoints",
            page2Body: "Database durability guarantees redo log records reach non-volatile storage before dirty pages flush."
        )

        let store = try Self.makeStore()
        let pipeline = RAGPipeline(store: store, embedder: DeterministicHashEmbedder())

        let doc = try await pipeline.indexFile(at: pdfURL, licenseTag: "cc0")
        #expect(doc.title == "Systems Handbook")

        let page1Hits = try await pipeline.search(query: "128-byte cache line false sharing", topK: 3)
        let page1Hit = try #require(page1Hits.first)
        #expect(page1Hit.pageNumber == 1)
        #expect(page1Hit.citationHeader.contains("(p. 1)"))

        let page2Hits = try await pipeline.search(query: "redo log records dirty pages flush", topK: 3)
        let page2Hit = try #require(page2Hits.first)
        #expect(page2Hit.pageNumber == 2)
        #expect(page2Hit.citationHeader.contains("(p. 2)"))
    }

    @Test("Reciprocal Rank Fusion combines BM25 and Int8 vector ranks with exact 1/(k+rank) math")
    func reciprocalRankFusionScoringContract() async throws {
        let store = try Self.makeStore()
        let controlled = ControlledEmbedder(
            dimension: 4,
            vectorsBySubstring: [
                ("both_signals", [0.95, 0.31, 0, 0]),
                ("vector_only", [1.0, 0, 0, 0]),
                ("bm25_only", [0, 1, 0, 0]),
                ("alpha_query", [1, 0, 0, 0])
            ]
        )
        let pipeline = RAGPipeline(store: store, embedder: controlled, autoUnloadEmbedder: false)

        _ = try await pipeline.indexMarkdown(
            content: "# Doc A\n\nalpha_query keyword appears here for both_signals.",
            title: "Doc A"
        )
        _ = try await pipeline.indexMarkdown(
            content: "# Doc B\n\nSemantic vector_only passage without the query token.",
            title: "Doc B"
        )
        _ = try await pipeline.indexMarkdown(
            content: "# Doc C\n\nalpha_query alpha_query alpha_query keyword repeated for bm25_only.",
            title: "Doc C"
        )

        let hits = try await pipeline.search(query: "alpha_query", topK: 3, rrfK: 60.0)
        #expect(hits.count == 3)

        // Chunk present in BOTH BM25 and vector top candidates must outrank single-signal hits.
        let topHit = try #require(hits.first)
        #expect(topHit.content.contains("both_signals"))
        let bm25Rank = try #require(topHit.bm25Rank)
        let vectorRank = try #require(topHit.vectorRank)
        let expectedRRF = (1.0 / (60.0 + Double(bm25Rank))) + (1.0 / (60.0 + Double(vectorRank)))
        #expect(abs(topHit.rrfScore - expectedRRF) < 1e-12)

        // Verify the two single-signal hits really received only their respective rankers.
        let vectorOnlyHit = try #require(hits.first { $0.content.contains("vector_only") })
        #expect(vectorOnlyHit.bm25Rank == nil)
        #expect(vectorOnlyHit.vectorRank == 1)

        let bm25OnlyHit = try #require(hits.first { $0.content.contains("bm25_only") })
        #expect(bm25OnlyHit.bm25Rank == 1)
        #expect(bm25OnlyHit.vectorRank == nil)
    }

    @Test("fetchAndIndexWebDoc enforces Offline Mode and caches version-tagged docs for offline search")
    func offlineGatedWebDocCachingAndOfflineReuse() async throws {
        let store = try Self.makeStore()
        let releaseNoteURL = try #require(URL(string: "https://swift.org/blog/swift-6-2-release-notes"))

        let htmlReleaseNote = """
        <!doctype html>
        <html>
          <head><title>Swift 6.2 Release Notes</title></head>
          <body>
            <h1>Swift 6.2 Concurrency Updates</h1>
            <h2>InlineArray and Noncopyable Generics</h2>
            <p>Swift 6.2 introduces InlineArray for fixed-size stack-allocated buffers and approachable concurrency defaults.</p>
            <pre><code>var buffer: InlineArray&lt;4, Int&gt; = [1, 2, 3, 4]</code></pre>
          </body>
        </html>
        """

        let transport = MockTransport { url in
            let response = HTTPURLResponse(
                url: url,
                statusCode: 200,
                httpVersion: "HTTP/1.1",
                headerFields: ["Content-Type": "text/html; charset=utf-8"]
            )!
            return (Data(htmlReleaseNote.utf8), response)
        }

        // 1. Offline Mode (default) MUST refuse fetching with zero network calls and zero DB writes.
        let offlineFetcher = WebDocsFetcher(
            policy: .offline,
            transport: transport,
            resolver: StaticPublicResolver()
        )
        let pipeline = RAGPipeline(store: store, embedder: DeterministicHashEmbedder())

        await #expect(throws: WebDocsError.offlineModeEnabled) {
            _ = try await pipeline.fetchAndIndexWebDoc(
                url: releaseNoteURL,
                toolName: "Swift",
                toolVersion: "6.2",
                fetcher: offlineFetcher
            )
        }
        #expect(transport.callCount == 0)
        #expect(try store.listStudyDocuments().isEmpty)

        // 2. Enabling online docs fetches once and persists version-tagged chunks into SQLite.
        let onlineFetcher = WebDocsFetcher(
            policy: DocsPolicy(allowOnlineDocs: true),
            transport: transport,
            resolver: StaticPublicResolver()
        )
        let cachedDoc = try await pipeline.fetchAndIndexWebDoc(
            url: releaseNoteURL,
            toolName: "Swift",
            toolVersion: "6.2",
            fetcher: onlineFetcher
        )
        #expect(transport.callCount == 1)
        #expect(cachedDoc.title == "Swift 6.2 Release Notes")
        #expect(cachedDoc.toolVersion == "Swift 6.2")
        #expect(cachedDoc.fetchedAt != nil)
        #expect(cachedDoc.sourceURL == releaseNoteURL.absoluteString)

        // Re-fetching the unchanged document is idempotent (no duplicate study_document rows).
        let refetchedDoc = try await pipeline.fetchAndIndexWebDoc(
            url: releaseNoteURL,
            toolName: "Swift",
            toolVersion: "6.2",
            fetcher: onlineFetcher
        )
        #expect(refetchedDoc.id == cachedDoc.id)
        #expect(try store.listStudyDocuments().count == 1)

        // 3. Subsequent search on a fresh offline RAGPipeline (no fetcher!) finds the cached release note.
        let offlinePipeline = RAGPipeline(store: store, embedder: DeterministicHashEmbedder())
        let versionMatchedHits = try await offlinePipeline.search(
            query: "InlineArray stack-allocated buffers",
            toolVersion: "6.2",
            topK: 3
        )
        let hit = try #require(versionMatchedHits.first)
        #expect(hit.documentTitle == "Swift 6.2 Release Notes")
        #expect(hit.toolVersion == "Swift 6.2")
        #expect(hit.sourceURL == releaseNoteURL.absoluteString)
        #expect(hit.content.contains("InlineArray"))
        #expect(hit.citationHeader.contains("[Swift 6.2]"))

        // Hyphenated and tool-qualified version queries match while different tools/versions are excluded.
        let hyphenVersionHits = try await offlinePipeline.search(
            query: "InlineArray stack-allocated buffers",
            toolVersion: "swift-6.2",
            topK: 3
        )
        #expect(hyphenVersionHits.first?.documentID == cachedDoc.id)

        let fullNameVersionHits = try await offlinePipeline.search(
            query: "InlineArray stack-allocated buffers",
            toolVersion: "Swift 6.2",
            topK: 3
        )
        #expect(fullNameVersionHits.first?.documentID == cachedDoc.id)

        let otherToolSameVersionHits = try await offlinePipeline.search(
            query: "InlineArray stack-allocated buffers",
            toolVersion: "Python 6.2",
            topK: 3
        )
        #expect(otherToolSameVersionHits.isEmpty)

        // Querying an older tool version excludes the 6.2 release note.
        let wrongVersionHits = try await offlinePipeline.search(
            query: "InlineArray stack-allocated buffers",
            toolVersion: "5.9",
            topK: 3
        )
        #expect(wrongVersionHits.isEmpty)

        // Typed SearchStudySourcesArguments tool overload works identically offline.
        let toolArgs = SearchStudySourcesArguments(
            query: "InlineArray",
            toolVersion: "swift-6.2",
            topK: 3
        )
        let toolHits = try await offlinePipeline.search(toolArgs)
        #expect(toolHits.first?.documentID == cachedDoc.id)
    }

    @Test("Filtered search still retrieves FTS5-only unembedded chunks and MLXTextEmbedder unloads safely headlessly")
    func ftsOnlyFallbackAndMLXEmbedderHeadlessSafety() async throws {
        let store = try Self.makeStore()
        let unembeddedDoc = StudyDocument(
            title: "Swift Concurrency Notes",
            fileHash: DocumentChunker.sha256Hex(of: "fts-only-doc"),
            toolVersion: "Swift 6.2"
        )
        let unembeddedChunk = DocumentChunk(
            documentID: unembeddedDoc.id,
            headingPath: "Actors > Reentrancy",
            content: "Actor reentrancy requires re-checking invariants across every suspension point."
        )
        try store.saveStudyDocument(unembeddedDoc, chunks: [unembeddedChunk])

        let spy = SpyEmbedder()
        let pipeline = RAGPipeline(store: store, embedder: spy)

        let hits = try await pipeline.search(
            query: "actor reentrancy suspension",
            domain: "Concurrency",
            toolVersion: "6.2",
            topK: 3
        )
        #expect(hits.count == 1)
        #expect(hits[0].chunkID == unembeddedChunk.id)
        #expect(hits[0].bm25Rank == 1)
        #expect(hits[0].vectorRank == nil)
        // No vectors exist in the index, so the embedder is never needlessly loaded.
        #expect(spy.embedCallCount == 0)

        // MLXTextEmbedder starts unloaded and supports safe headless unload without touching Metal.
        let mlxDefault = MLXTextEmbedder()
        #expect(mlxDefault.dimension == 384)
        #expect(await mlxDefault.isLoaded == false)
        await mlxDefault.unload()
        #expect(await mlxDefault.isLoaded == false)

        let mlxNomic = MLXTextEmbedder.nomicV15()
        #expect(mlxNomic.dimension == 768)
        #expect(mlxNomic.applyLayerNorm == true)
    }
}
