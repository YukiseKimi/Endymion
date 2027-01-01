import EndymionMemory
import EndymionTools
import Foundation

// MARK: - Search Result Model

/// A single cited hybrid-search match produced by Reciprocal Rank Fusion (BM25 + Int8 vector cosine).
public struct RAGSearchHit: Sendable, Codable, Equatable, Identifiable {
    public var id: String { chunkID }

    public let chunkID: String
    public let documentID: String
    public let documentTitle: String
    public let headingPath: String
    public let pageNumber: Int?
    public let toolVersion: String?
    public let sourceURL: String?
    public let content: String
    public let rrfScore: Double
    public let bm25Rank: Int?
    public let vectorRank: Int?

    public init(
        chunkID: String,
        documentID: String,
        documentTitle: String,
        headingPath: String,
        pageNumber: Int?,
        toolVersion: String?,
        sourceURL: String?,
        content: String,
        rrfScore: Double,
        bm25Rank: Int?,
        vectorRank: Int?
    ) {
        self.chunkID = chunkID
        self.documentID = documentID
        self.documentTitle = documentTitle
        self.headingPath = headingPath
        self.pageNumber = pageNumber
        self.toolVersion = toolVersion
        self.sourceURL = sourceURL
        self.content = content
        self.rrfScore = rrfScore
        self.bm25Rank = bm25Rank
        self.vectorRank = vectorRank
    }

    /// Compact citation header suitable for injecting into tutor prompts or UI source badges.
    public var citationHeader: String {
        var parts: [String] = [documentTitle]
        if !headingPath.isEmpty && headingPath != documentTitle {
            parts.append(headingPath)
        }
        var header = parts.joined(separator: " — ")
        if let pageNumber {
            header += " (p. \(pageNumber))"
        }
        if let toolVersion, !toolVersion.isEmpty {
            header += " [\(toolVersion)]"
        }
        return header
    }
}

// MARK: - Hybrid RAG Pipeline (SQLite FTS5 + Accelerate Int8 AMX + RRF)

/// Coordinates structure-aware document ingestion, Int8 quantization, SQLite persistence,
/// on-demand embedder unloading, opt-in web-doc caching, and hybrid BM25 + AMX RRF retrieval.
public actor RAGPipeline {
    public static let defaultTopK = 5
    public static let defaultRRFK = 60.0
    public static let supportedFileExtensions: Set<String> = [
        "md", "markdown", "txt", "docc", "pdf"
    ]

    nonisolated public let store: MemoryStore
    nonisolated public let embedder: any TextEmbeddingProvider
    nonisolated public let chunker: DocumentChunker
    nonisolated public let pdfExtractor: PDFDocumentExtractor
    nonisolated public let autoUnloadEmbedder: Bool

    private struct DocumentFingerprint: Equatable {
        let id: String
        let fileHash: String
        let indexedAt: TimeInterval
        let toolVersion: String?
        let title: String
        let sourceURL: String?
        let licenseTag: String?
    }

    private var cachedVectorIndex: AccelerateVectorIndex = .empty
    private var cachedDocumentsByID: [String: StudyDocument] = [:]
    private var cachedChunksByID: [String: DocumentChunk] = [:]
    private var cachedFingerprints: [DocumentFingerprint] = []
    private var hasLoadedCache = false
    private var activeEmbedderUsers: Int = 0

    public init(
        store: MemoryStore,
        embedder: any TextEmbeddingProvider = DeterministicHashEmbedder(),
        chunker: DocumentChunker = DocumentChunker(),
        pdfExtractor: PDFDocumentExtractor = PDFDocumentExtractor(),
        autoUnloadEmbedder: Bool = true
    ) {
        self.store = store
        self.embedder = embedder
        self.chunker = chunker
        self.pdfExtractor = pdfExtractor
        self.autoUnloadEmbedder = autoUnloadEmbedder
    }

    /// Number of quantized vectors currently loaded in the in-memory `AccelerateVectorIndex` snapshot.
    public var indexedVectorCount: Int {
        cachedVectorIndex.count
    }

    // MARK: - Ingestion

    /// Chunks, embeds, quantizes to Int8, and persists Markdown/DocC/plain text into `MemoryStore`.
    ///
    /// Idempotent by `fileHash`: if a `StudyDocument` with a matching `fileHash` is already indexed,
    /// returns the existing document immediately without duplicating chunks or running the embedder.
    @discardableResult
    public func indexMarkdown(
        content: String,
        title: String,
        fileHash: String? = nil,
        sourceURL: String? = nil,
        toolVersion: String? = nil,
        licenseTag: String? = nil,
        fetchedAt: Date? = nil,
        indexedAt: Date = Date()
    ) async throws -> StudyDocument {
        try await indexMarkdownInternal(
            content: content,
            title: title,
            fileHash: fileHash,
            sourceURL: sourceURL,
            toolVersion: toolVersion,
            licenseTag: licenseTag,
            fetchedAt: fetchedAt,
            indexedAt: indexedAt,
            manageEmbedderLease: true,
            rebuildIndexAfter: true
        ).document
    }

    /// Indexes a single `.md`, `.markdown`, `.txt`, `.docc`, or `.pdf` file into `MemoryStore`.
    ///
    /// Idempotent by SHA-256 `fileHash` of the source file bytes.
    @discardableResult
    public func indexFile(
        at url: URL,
        toolVersion: String? = nil,
        licenseTag: String? = nil,
        indexedAt: Date = Date()
    ) async throws -> StudyDocument {
        try await indexFileInternal(
            at: url,
            toolVersion: toolVersion,
            licenseTag: licenseTag,
            indexedAt: indexedAt,
            manageEmbedderLease: true,
            rebuildIndexAfter: true
        ).document
    }

    /// Recursively indexes all supported study documents inside `url` (such as `sample-library/`).
    ///
    /// Keeps the embedder warm across files in the batch, rebuilds the `AccelerateVectorIndex` once,
    /// and unloads the embedder immediately after the batch completes when `autoUnloadEmbedder` is true.
    @discardableResult
    public func indexDirectory(
        at url: URL,
        toolVersion: String? = nil,
        licenseTag: String? = nil,
        indexedAt: Date = Date()
    ) async throws -> [StudyDocument] {
        var isDirectory: ObjCBool = false
        guard FileManager.default.fileExists(atPath: url.path, isDirectory: &isDirectory),
              isDirectory.boolValue
        else {
            throw DocumentExtractionError.unreadableFile(url)
        }

        let fileURLs = Self.enumerateSupportedFiles(in: url)
        guard !fileURLs.isEmpty else {
            return []
        }

        var indexedDocuments: [StudyDocument] = []
        indexedDocuments.reserveCapacity(fileURLs.count)
        var acquiredBatchLease = false
        var didSaveNewDocument = false

        do {
            for fileURL in fileURLs {
                try Task.checkCancellation()
                let fileHash = try DocumentChunker.sha256Hex(forFileAt: fileURL)
                if let existing = try findExistingDocument(fileHash: fileHash) {
                    indexedDocuments.append(existing)
                    continue
                }
                if !acquiredBatchLease {
                    activeEmbedderUsers += 1
                    acquiredBatchLease = true
                }
                let result = try await indexFileInternal(
                    at: fileURL,
                    precomputedFileHash: fileHash,
                    toolVersion: toolVersion,
                    licenseTag: licenseTag,
                    indexedAt: indexedAt,
                    manageEmbedderLease: false,
                    rebuildIndexAfter: false
                )
                indexedDocuments.append(result.document)
                if result.didInsert {
                    didSaveNewDocument = true
                }
            }

            if didSaveNewDocument {
                try rebuildIndex()
            }
            if acquiredBatchLease {
                await releaseEmbedderLease()
            }
            return indexedDocuments
        } catch {
            if didSaveNewDocument {
                try? rebuildIndex()
            }
            if acquiredBatchLease {
                await releaseEmbedderLease()
            }
            throw error
        }
    }

    /// Fetches official documentation via `WebDocsFetcher` (strictly respecting Offline Mode) and
    /// persists the version-tagged document + quantized chunks so subsequent searches work 100% offline.
    @discardableResult
    public func fetchAndIndexWebDoc(
        url: URL,
        toolName: String,
        toolVersion: String,
        fetcher: WebDocsFetcher,
        licenseTag: String? = "web-cached",
        indexedAt: Date = Date()
    ) async throws -> StudyDocument {
        let payload = try await fetcher.fetch(
            url: url,
            toolName: toolName,
            toolVersion: toolVersion
        )
        return try await indexFetchedPayload(
            payload,
            licenseTag: licenseTag,
            indexedAt: indexedAt
        )
    }

    /// Convenience overload executing a validated `FetchLatestDocsArguments` tool call and caching it locally.
    @discardableResult
    public func fetchAndIndexWebDoc(
        _ arguments: FetchLatestDocsArguments,
        fetcher: WebDocsFetcher,
        licenseTag: String? = "web-cached",
        indexedAt: Date = Date()
    ) async throws -> StudyDocument {
        let payload = try await fetcher.fetch(arguments)
        return try await indexFetchedPayload(
            payload,
            licenseTag: licenseTag,
            indexedAt: indexedAt
        )
    }

    // MARK: - Hybrid Search (FTS5 BM25 + Accelerate Int8 AMX + RRF)

    /// Executes hybrid SQLite FTS5 BM25 search + CPU/AMX `AccelerateVectorIndex` cosine search
    /// and merges results via Reciprocal Rank Fusion (`1.0 / (rrfK + rank)`).
    public func search(
        query: String,
        domain: String? = nil,
        toolVersion: String? = nil,
        topK: Int = RAGPipeline.defaultTopK,
        rrfK: Double = RAGPipeline.defaultRRFK
    ) async throws -> [RAGSearchHit] {
        let trimmedQuery = query.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmedQuery.isEmpty, topK > 0 else {
            return []
        }

        let effectiveRRFK = max(1.0, rrfK)
        let normalizedDomain = domain?.trimmingCharacters(in: .whitespacesAndNewlines)
        let effectiveDomain = (normalizedDomain?.isEmpty == false) ? normalizedDomain : nil
        let normalizedToolVersion = toolVersion?.trimmingCharacters(in: .whitespacesAndNewlines)
        let effectiveToolVersion = (normalizedToolVersion?.isEmpty == false) ? normalizedToolVersion : nil
        let isFiltered = effectiveDomain != nil || effectiveToolVersion != nil

        try ensureIndexUpToDate()

        if let effectiveToolVersion {
            let hasMatchingVersion = cachedDocumentsByID.values.contains { doc in
                guard let docVersion = doc.toolVersion else { return false }
                return Self.matchesToolVersion(docVersion, filter: effectiveToolVersion)
            }
            if !hasMatchingVersion {
                return []
            }
        }

        let initialAllowedVectorIDs = computeAllowedChunkIDs(
            domain: effectiveDomain,
            toolVersion: effectiveToolVersion
        )
        let shouldRunVectorSearchInitially = !cachedVectorIndex.isEmpty
            && (initialAllowedVectorIDs == nil || !(initialAllowedVectorIDs?.isEmpty ?? true))

        // Embed the query only when there are candidate indexed vectors to search.
        let queryVector: [Float]?
        if shouldRunVectorSearchInitially {
            queryVector = try await withEmbedderLease {
                let vectors = try await embedder.embed(texts: [trimmedQuery])
                guard let first = vectors.first else {
                    throw EmbeddingError.emptyResult
                }
                return first
            }
        } else {
            queryVector = nil
        }

        // Re-check cache consistency after suspension so concurrent indexing is immediately visible.
        try ensureIndexUpToDate()

        let documentsByID = cachedDocumentsByID
        let chunksByID = cachedChunksByID
        let vectorIndex = cachedVectorIndex
        let allowedVectorChunkIDs = computeAllowedChunkIDs(
            domain: effectiveDomain,
            toolVersion: effectiveToolVersion
        )

        let candidateWindow = max(topK * 4, 40)

        // 1. SQLite FTS5 BM25 retrieval (supports both embedded and FTS-only chunks).
        let ftsFetchLimit = isFiltered
            ? max(candidateWindow * 4, chunksByID.count, 500)
            : candidateWindow
        let rawFTSChunks = try store.searchChunksFTS(query: trimmedQuery, limit: ftsFetchLimit)

        var ftsRanksByChunkID: [String: Int] = [:]
        var ftsFallbackChunksByID: [String: DocumentChunk] = [:]
        var nextBM25Rank = 1
        for chunk in rawFTSChunks {
            guard let doc = documentsByID[chunk.documentID] else { continue }
            guard matchesFilters(
                document: doc,
                chunk: chunk,
                domain: effectiveDomain,
                toolVersion: effectiveToolVersion
            ) else {
                continue
            }
            if ftsRanksByChunkID[chunk.id] == nil {
                ftsRanksByChunkID[chunk.id] = nextBM25Rank
                ftsFallbackChunksByID[chunk.id] = chunk
                nextBM25Rank += 1
                if nextBM25Rank > candidateWindow {
                    break
                }
            }
        }

        // 2. CPU/AMX Int8 cosine retrieval via Accelerate.
        var vectorRanksByChunkID: [String: Int] = [:]
        if let queryVector,
           !vectorIndex.isEmpty,
           (allowedVectorChunkIDs == nil || !(allowedVectorChunkIDs?.isEmpty ?? true))
        {
            let vectorHits = vectorIndex.search(
                queryVector: queryVector,
                topK: candidateWindow,
                allowedChunkIDs: allowedVectorChunkIDs
            )
            var nextVectorRank = 1
            for hit in vectorHits where hit.score > 0.0 {
                vectorRanksByChunkID[hit.chunkID] = nextVectorRank
                nextVectorRank += 1
            }
        }

        // 3. Reciprocal Rank Fusion (RRF): sum 1 / (k + rank) across both rankers.
        var candidateIDs = Set<String>(ftsRanksByChunkID.keys)
        candidateIDs.formUnion(vectorRanksByChunkID.keys)

        guard !candidateIDs.isEmpty else {
            return []
        }

        var hits: [RAGSearchHit] = []
        hits.reserveCapacity(candidateIDs.count)

        for chunkID in candidateIDs {
            guard let chunk = chunksByID[chunkID] ?? ftsFallbackChunksByID[chunkID],
                  let document = documentsByID[chunk.documentID]
            else {
                continue
            }

            let bm25Rank = ftsRanksByChunkID[chunkID]
            let vectorRank = vectorRanksByChunkID[chunkID]

            var rrfScore = 0.0
            if let bm25Rank {
                rrfScore += 1.0 / (effectiveRRFK + Double(bm25Rank))
            }
            if let vectorRank {
                rrfScore += 1.0 / (effectiveRRFK + Double(vectorRank))
            }

            hits.append(
                RAGSearchHit(
                    chunkID: chunk.id,
                    documentID: document.id,
                    documentTitle: document.title,
                    headingPath: chunk.headingPath,
                    pageNumber: chunk.pageNumber,
                    toolVersion: document.toolVersion,
                    sourceURL: document.sourceURL,
                    content: chunk.content,
                    rrfScore: rrfScore,
                    bm25Rank: bm25Rank,
                    vectorRank: vectorRank
                )
            )
        }

        hits.sort { lhs, rhs in
            if lhs.rrfScore != rhs.rrfScore {
                return lhs.rrfScore > rhs.rrfScore
            }
            let lhsBM25 = lhs.bm25Rank ?? Int.max
            let rhsBM25 = rhs.bm25Rank ?? Int.max
            if lhsBM25 != rhsBM25 {
                return lhsBM25 < rhsBM25
            }
            let lhsVec = lhs.vectorRank ?? Int.max
            let rhsVec = rhs.vectorRank ?? Int.max
            if lhsVec != rhsVec {
                return lhsVec < rhsVec
            }
            return lhs.chunkID < rhs.chunkID
        }

        return Array(hits.prefix(topK))
    }

    /// Convenience overload executing a validated `SearchStudySourcesArguments` tool call.
    public func search(
        _ arguments: SearchStudySourcesArguments,
        rrfK: Double = RAGPipeline.defaultRRFK
    ) async throws -> [RAGSearchHit] {
        try arguments.validate()
        return try await search(
            query: arguments.query,
            domain: arguments.domain,
            toolVersion: arguments.toolVersion,
            topK: arguments.topK,
            rrfK: rrfK
        )
    }

    /// Explicitly reloads all embedded chunks from `MemoryStore` and rebuilds the in-memory AMX index.
    public func refreshIndex() throws {
        try rebuildIndex()
    }

    /// Invalidates the cached in-memory index so the next search reloads from SQLite.
    public func invalidateIndexCache() {
        hasLoadedCache = false
        cachedFingerprints = []
    }

    // MARK: - Internal Indexing Helpers

    private func withEmbedderLease<T>(_ operation: () async throws -> T) async throws -> T {
        activeEmbedderUsers += 1
        do {
            let result = try await operation()
            await releaseEmbedderLease()
            return result
        } catch {
            await releaseEmbedderLease()
            throw error
        }
    }

    private func releaseEmbedderLease() async {
        activeEmbedderUsers = max(0, activeEmbedderUsers - 1)
        if autoUnloadEmbedder && activeEmbedderUsers == 0 {
            await embedder.unload()
        }
    }

    /// Indexes an already-fetched web documentation payload into SQLite + `AccelerateVectorIndex`
    /// with consistent title resolution and normalized `toolName toolVersion` tagging.
    @discardableResult
    public func indexFetchedPayload(
        _ payload: FetchedDocPayload,
        licenseTag: String? = "web-cached",
        indexedAt: Date = Date()
    ) async throws -> StudyDocument {
        let resolvedTitle = payload.title?.trimmingCharacters(in: .whitespacesAndNewlines)
        let title: String
        if let resolvedTitle, !resolvedTitle.isEmpty {
            title = resolvedTitle
        } else if let extracted = chunker.extractTitle(fromMarkdown: payload.content), !extracted.isEmpty {
            title = extracted
        } else {
            let combined = "\(payload.toolName) \(payload.toolVersion)".trimmingCharacters(in: .whitespacesAndNewlines)
            title = combined.isEmpty ? payload.finalURL.lastPathComponent : combined
        }

        let effectiveToolVersion = Self.composeToolVersion(
            toolName: payload.toolName,
            toolVersion: payload.toolVersion
        )

        return try await indexMarkdownInternal(
            content: payload.content,
            title: title,
            fileHash: payload.contentSHA256,
            sourceURL: payload.finalURL.absoluteString,
            toolVersion: effectiveToolVersion,
            licenseTag: licenseTag,
            fetchedAt: payload.fetchedAt,
            indexedAt: indexedAt,
            manageEmbedderLease: true,
            rebuildIndexAfter: true
        ).document
    }

    private func indexFileInternal(
        at url: URL,
        precomputedFileHash: String? = nil,
        toolVersion: String?,
        licenseTag: String?,
        indexedAt: Date,
        manageEmbedderLease: Bool,
        rebuildIndexAfter: Bool
    ) async throws -> (document: StudyDocument, didInsert: Bool) {
        var isDirectory: ObjCBool = false
        guard FileManager.default.fileExists(atPath: url.path, isDirectory: &isDirectory),
              !isDirectory.boolValue
        else {
            throw DocumentExtractionError.unreadableFile(url)
        }

        let ext = url.pathExtension.lowercased()
        guard Self.supportedFileExtensions.contains(ext) else {
            throw DocumentExtractionError.unsupportedFileType(ext)
        }

        let fileHash = try precomputedFileHash ?? DocumentChunker.sha256Hex(forFileAt: url)
        if let existing = try findExistingDocument(fileHash: fileHash) {
            return (existing, false)
        }

        let fallbackTitle = url.deletingPathExtension().lastPathComponent

        if ext == "pdf" {
            let (title, drafts) = try pdfExtractor.extractAndChunk(from: url, using: chunker)
            return try await persistChunkDrafts(
                drafts,
                title: title,
                fileHash: fileHash,
                sourceURL: url.absoluteString,
                toolVersion: toolVersion,
                licenseTag: licenseTag,
                fetchedAt: nil,
                indexedAt: indexedAt,
                manageEmbedderLease: manageEmbedderLease,
                rebuildIndexAfter: rebuildIndexAfter
            )
        }

        let rawText: String
        do {
            rawText = try String(contentsOf: url, encoding: .utf8)
        } catch {
            throw DocumentExtractionError.unreadableFile(url)
        }

        let title = chunker.extractTitle(fromMarkdown: rawText, fallback: fallbackTitle) ?? fallbackTitle
        return try await indexMarkdownInternal(
            content: rawText,
            title: title,
            fileHash: fileHash,
            sourceURL: url.absoluteString,
            toolVersion: toolVersion,
            licenseTag: licenseTag,
            fetchedAt: nil,
            indexedAt: indexedAt,
            manageEmbedderLease: manageEmbedderLease,
            rebuildIndexAfter: rebuildIndexAfter
        )
    }

    private func indexMarkdownInternal(
        content: String,
        title: String,
        fileHash: String?,
        sourceURL: String?,
        toolVersion: String?,
        licenseTag: String?,
        fetchedAt: Date?,
        indexedAt: Date,
        manageEmbedderLease: Bool,
        rebuildIndexAfter: Bool
    ) async throws -> (document: StudyDocument, didInsert: Bool) {
        let resolvedHash = fileHash ?? DocumentChunker.sha256Hex(of: content)
        if let existing = try findExistingDocument(fileHash: resolvedHash) {
            return (existing, false)
        }

        let cleanTitle = title.trimmingCharacters(in: .whitespacesAndNewlines)
        let effectiveTitle = cleanTitle.isEmpty
            ? (chunker.extractTitle(fromMarkdown: content) ?? "Untitled Study Note")
            : cleanTitle

        let drafts = chunker.chunkMarkdown(content, defaultTitle: effectiveTitle)
        guard !drafts.isEmpty else {
            throw DocumentExtractionError.emptyDocument(effectiveTitle)
        }

        return try await persistChunkDrafts(
            drafts,
            title: effectiveTitle,
            fileHash: resolvedHash,
            sourceURL: sourceURL,
            toolVersion: toolVersion,
            licenseTag: licenseTag,
            fetchedAt: fetchedAt,
            indexedAt: indexedAt,
            manageEmbedderLease: manageEmbedderLease,
            rebuildIndexAfter: rebuildIndexAfter
        )
    }

    private func persistChunkDrafts(
        _ drafts: [ChunkDraft],
        title: String,
        fileHash: String,
        sourceURL: String?,
        toolVersion: String?,
        licenseTag: String?,
        fetchedAt: Date?,
        indexedAt: Date,
        manageEmbedderLease: Bool,
        rebuildIndexAfter: Bool
    ) async throws -> (document: StudyDocument, didInsert: Bool) {
        guard !drafts.isEmpty else {
            throw DocumentExtractionError.emptyDocument(title)
        }

        let textsToEmbed = drafts.map(\.embeddingInputText)
        let rawVectors: [[Float]]
        if manageEmbedderLease {
            rawVectors = try await withEmbedderLease {
                try await embedder.embed(texts: textsToEmbed)
            }
        } else {
            rawVectors = try await embedder.embed(texts: textsToEmbed)
        }

        guard rawVectors.count == drafts.count else {
            throw EmbeddingError.outputCountMismatch(expected: drafts.count, actual: rawVectors.count)
        }

        let expectedDimension = embedder.dimension
        for vector in rawVectors where vector.count != expectedDimension {
            throw EmbeddingError.dimensionMismatch(expected: expectedDimension, actual: vector.count)
        }

        // Re-check idempotency after awaiting the embedder to stay race-free under actor reentrancy.
        if let existing = try findExistingDocument(fileHash: fileHash) {
            return (existing, false)
        }

        let document = StudyDocument(
            title: title,
            fileHash: fileHash,
            sourceURL: sourceURL,
            toolVersion: toolVersion,
            licenseTag: licenseTag,
            fetchedAt: fetchedAt,
            indexedAt: indexedAt
        )

        let chunks: [DocumentChunk] = zip(drafts, rawVectors).map { draft, vector in
            let quantized = AccelerateVectorIndex.quantize(vector)
            return draft.toDocumentChunk(documentID: document.id, embedding: quantized)
        }

        try store.saveStudyDocument(document, chunks: chunks)

        if rebuildIndexAfter {
            try rebuildIndex()
        } else {
            hasLoadedCache = false
        }

        return (document, true)
    }

    // MARK: - Cache & Filtering Helpers

    private func findExistingDocument(fileHash: String) throws -> StudyDocument? {
        try store.listStudyDocuments().first(where: { $0.fileHash == fileHash })
    }

    private static func makeFingerprints(from documents: [StudyDocument]) -> [DocumentFingerprint] {
        documents.map { doc in
            DocumentFingerprint(
                id: doc.id,
                fileHash: doc.fileHash,
                indexedAt: doc.indexedAt.timeIntervalSinceReferenceDate,
                toolVersion: doc.toolVersion,
                title: doc.title,
                sourceURL: doc.sourceURL,
                licenseTag: doc.licenseTag
            )
        }
    }

    private func ensureIndexUpToDate() throws {
        let documents = try store.listStudyDocuments()
        let fingerprints = Self.makeFingerprints(from: documents)
        if hasLoadedCache && fingerprints == cachedFingerprints {
            return
        }
        try rebuildIndex(using: documents, fingerprints: fingerprints)
    }

    private func rebuildIndex() throws {
        let documents = try store.listStudyDocuments()
        let fingerprints = Self.makeFingerprints(from: documents)
        try rebuildIndex(using: documents, fingerprints: fingerprints)
    }

    private func rebuildIndex(
        using documents: [StudyDocument],
        fingerprints: [DocumentFingerprint]
    ) throws {
        let embeddedChunks = try store.fetchAllEmbeddedChunks()
        let vectorIndex = try AccelerateVectorIndex.build(from: embeddedChunks)

        cachedDocumentsByID = Dictionary(uniqueKeysWithValues: documents.map { ($0.id, $0) })
        cachedChunksByID = Dictionary(uniqueKeysWithValues: embeddedChunks.map { ($0.id, $0) })
        cachedVectorIndex = vectorIndex
        cachedFingerprints = fingerprints
        hasLoadedCache = true
    }

    private func computeAllowedChunkIDs(
        domain: String?,
        toolVersion: String?
    ) -> Set<String>? {
        guard domain != nil || toolVersion != nil else {
            return nil
        }

        var allowed = Set<String>()
        for (chunkID, chunk) in cachedChunksByID {
            guard let document = cachedDocumentsByID[chunk.documentID] else { continue }
            if matchesFilters(
                document: document,
                chunk: chunk,
                domain: domain,
                toolVersion: toolVersion
            ) {
                allowed.insert(chunkID)
            }
        }
        return allowed
    }

    private func matchesFilters(
        document: StudyDocument,
        chunk: DocumentChunk,
        domain: String?,
        toolVersion: String?
    ) -> Bool {
        if let toolVersion {
            guard let docVersion = document.toolVersion,
                  Self.matchesToolVersion(docVersion, filter: toolVersion)
            else {
                return false
            }
        }

        if let domain {
            let filterTokens = Self.normalizedSearchTokens(domain)
            guard !filterTokens.isEmpty else { return true }

            var metadataParts: [String] = [
                document.title,
                document.licenseTag ?? "",
                chunk.headingPath
            ]
            if let sourceURL = document.sourceURL {
                metadataParts.append(Self.domainMetadataFragment(fromSourceURL: sourceURL))
            }

            let metadataTokens = Set(
                Self.normalizedSearchTokens(metadataParts.joined(separator: " "))
            )
            for token in filterTokens where !metadataTokens.contains(token) {
                return false
            }
        }

        return true
    }

    private static let toolVersionDelimiters = CharacterSet.whitespacesAndNewlines
        .union(CharacterSet(charactersIn: "/,:;()[]-_"))

    private static func toolVersionTokens(_ raw: String) -> [String] {
        raw.trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
            .components(separatedBy: toolVersionDelimiters)
            .filter { !$0.isEmpty }
    }

    private static func composeToolVersion(toolName: String, toolVersion: String) -> String? {
        let cleanName = toolName.trimmingCharacters(in: .whitespacesAndNewlines)
        let cleanVersion = toolVersion.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !cleanVersion.isEmpty else {
            return cleanName.isEmpty ? nil : cleanName
        }
        guard !cleanName.isEmpty else {
            return cleanVersion
        }
        let versionTokens = Set(toolVersionTokens(cleanVersion))
        let nameTokens = toolVersionTokens(cleanName)
        if !nameTokens.isEmpty && nameTokens.allSatisfy({ versionTokens.contains($0) }) {
            return cleanVersion
        }
        return "\(cleanName) \(cleanVersion)"
    }

    /// Matches exact case-insensitive version strings or token-delimited versions
    /// (e.g. `"Swift 6.2"` matches `"6.2"`, `"Swift 6.2"`, and `"swift-6.2"`, while rejecting
    /// `"Python 6.2"` and `"6.20"`).
    private static func matchesToolVersion(_ docVersion: String, filter: String) -> Bool {
        let normalizedDoc = docVersion.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let normalizedFilter = filter.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard !normalizedDoc.isEmpty, !normalizedFilter.isEmpty else { return false }

        if normalizedDoc == normalizedFilter {
            return true
        }

        let docTokens = Set(toolVersionTokens(normalizedDoc))
        let filterTokens = toolVersionTokens(normalizedFilter)
        guard !filterTokens.isEmpty else { return false }

        return filterTokens.allSatisfy { token in
            docTokens.contains(token)
        }
    }

    private static func domainMetadataFragment(fromSourceURL rawURL: String) -> String {
        guard let url = URL(string: rawURL) else {
            return rawURL
        }
        if url.isFileURL {
            // Only inspect the filename stem so parent directory names never pollute domain filters.
            return url.deletingPathExtension().lastPathComponent
        }
        let host = url.host ?? ""
        let path = url.path
        return "\(host) \(path)"
    }

    private static func normalizedSearchTokens(_ text: String) -> [String] {
        text.lowercased()
            .split(whereSeparator: { !$0.isLetter && !$0.isNumber })
            .map(String.init)
            .filter { !$0.isEmpty }
    }

    private static func enumerateSupportedFiles(in directoryURL: URL) -> [URL] {
        guard let enumerator = FileManager.default.enumerator(
            at: directoryURL,
            includingPropertiesForKeys: [.isRegularFileKey],
            options: [.skipsHiddenFiles]
        ) else {
            return []
        }

        var files: [URL] = []
        for case let fileURL as URL in enumerator {
            guard let values = try? fileURL.resourceValues(forKeys: [.isRegularFileKey]),
                  values.isRegularFile == true
            else {
                continue
            }
            if supportedFileExtensions.contains(fileURL.pathExtension.lowercased()) {
                files.append(fileURL)
            }
        }

        files.sort { $0.path.localizedStandardCompare($1.path) == .orderedAscending }
        return files
    }
}
