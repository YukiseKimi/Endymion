import EndymionCore
import EndymionInference
import EndymionMemory
import EndymionTools
import Foundation
import Testing

// MARK: - Offline Mock Transport & DNS Resolver for WebDocsFetcher Tests

private struct MockHostResolver: HostResolver {
    let addresses: [String]

    func resolveAddresses(host: String) async throws -> [String] {
        addresses
    }
}

private struct MockWebDocsTransport: WebDocsTransport {
    let htmlBody: String
    let statusCode: Int
    let contentType: String

    func fetch(url: URL) async throws -> (Data, HTTPURLResponse) {
        let response = HTTPURLResponse(
            url: url,
            statusCode: statusCode,
            httpVersion: "HTTP/1.1",
            headerFields: ["Content-Type": contentType]
        )!
        return (Data(htmlBody.utf8), response)
    }
}

@Suite("ToolRouter & StudySourceSearching", .timeLimit(.minutes(1)))
struct ToolRouterTests {
    @Test("Sandboxed C verify_code_snippet compiles, executes, and reports compiler diagnostics cleanly")
    func sandboxedCVerificationSuccessAndCompileFailure() async throws {
        let db = try EndymionDatabase.inMemory()
        let store = MemoryStore(database: db)
        let router = ToolRouter(memoryStore: store, codeVerifier: CodeSnippetVerifier())

        // 1. Valid C17 snippet matching expected output
        let validCall = InferenceToolCall(
            id: "c_ok",
            name: "verify_code_snippet",
            argumentsJSON: ##"{"language":"c","code":"#include <stdio.h>\nint main(void) { printf(\"%zu\\n\", sizeof(long long)); return 0; }\n","expected_output":"8"}"##
        )
        let okOutcome = await router.execute(validCall)
        #expect(okOutcome.succeeded == true)
        let okPayload = try #require(
            try JSONSerialization.jsonObject(with: Data(okOutcome.payloadJSON.utf8)) as? [String: Any]
        )
        #expect(okPayload["succeeded"] as? Bool == true)
        #expect(okPayload["expected_output_matched"] as? Bool == true)

        // 2. Broken C snippet: tool executes cleanly and returns compiler diagnostics in stderr
        let brokenCall = InferenceToolCall(
            id: "c_err",
            name: "verify_code_snippet",
            argumentsJSON: #"{"language":"c","code":"int main(void) { return undefined_symbol; }"}"#
        )
        let errOutcome = await router.execute(brokenCall)
        #expect(errOutcome.succeeded == true)
        let errPayload = try #require(
            try JSONSerialization.jsonObject(with: Data(errOutcome.payloadJSON.utf8)) as? [String: Any]
        )
        #expect(errPayload["succeeded"] as? Bool == false)
        #expect((errPayload["stderr"] as? String)?.isEmpty == false)
    }

    @Test("get_concept_state returns DAG prerequisites, unresolved misconceptions, and review card")
    func getConceptStateAggregatesGraphAndMemory() async throws {
        let db = try EndymionDatabase.inMemory()
        let store = MemoryStore(database: db)

        let prereq = ConceptNode(id: "cpu-cache-lines", domain: "systems", title: "CPU Cache Lines", masteryScore: 0.9)
        let target = ConceptNode(id: "false-sharing", domain: "systems", title: "False Sharing", masteryScore: 0.3)
        try store.upsertConcept(prereq)
        try store.upsertConcept(target)
        try store.addEdge(ConceptEdge(fromConceptID: prereq.id, toConceptID: target.id, relationType: .prerequisiteOf))
        try store.recordMisconception(
            MisconceptionLog(
                conceptID: target.id,
                falseBelief: "False sharing requires two threads writing the exact same variable",
                correctiveContrast: "Two distinct variables on the same 64-byte line still contend",
                confidenceAtError: 3
            )
        )
        _ = try store.recordReview(conceptID: target.id, rating: .again, highConfidenceError: true)

        let router = ToolRouter(memoryStore: store)
        let outcome = await router.execute(
            InferenceToolCall(
                id: "state_1",
                name: "get_concept_state",
                argumentsJSON: #"{"concept_query":"False Sharing"}"#
            )
        )

        #expect(outcome.succeeded == true)
        #expect(outcome.payloadJSON.contains("cpu-cache-lines"))
        #expect(outcome.payloadJSON.contains("False sharing requires two threads"))
        #expect(outcome.payloadJSON.contains("review_card"))
    }

    @Test("Opt-in fetch_latest_docs caches fetched docs into SQLite so search_study_sources finds them offline")
    func optInWebDocsCachesForOfflineFTSSearch() async throws {
        let db = try EndymionDatabase.inMemory()
        let store = MemoryStore(database: db)

        let onlinePolicy = DocsPolicy(allowOnlineDocs: true)
        let mockTransport = MockWebDocsTransport(
            htmlBody: """
            <html>
              <head><title>Swift 6.2 Concurrency Guide</title></head>
              <body>
                <h1>Isolated Parameters</h1>
                <p>Swift 6.2 introduces nonisolated(nonsending) async functions that inherit the caller's executor by default.</p>
              </body>
            </html>
            """,
            statusCode: 200,
            contentType: "text/html; charset=utf-8"
        )
        let fetcher = WebDocsFetcher(
            policy: onlinePolicy,
            transport: mockTransport,
            resolver: MockHostResolver(addresses: ["93.184.216.34"])
        )
        let router = ToolRouter(memoryStore: store, webDocsFetcher: fetcher)

        let fetchCall = InferenceToolCall(
            id: "web_1",
            name: "fetch_latest_docs",
            argumentsJSON: #"{"url_or_query":"https://docs.swift.org/concurrency","tool_name":"Swift","tool_version":"6.2"}"#
        )
        let fetchOutcome = await router.execute(fetchCall, includeOnlineTools: true)
        #expect(fetchOutcome.succeeded == true)
        #expect(fetchOutcome.payloadJSON.contains("Swift 6.2 Concurrency Guide"))

        // Now run search_study_sources 100% offline with tool_version filter!
        let searchCall = InferenceToolCall(
            id: "search_1",
            name: "search_study_sources",
            argumentsJSON: #"{"query":"nonsending executor","tool_version":"6.2","top_k":3}"#
        )
        let searchOutcome = await router.execute(searchCall, includeOnlineTools: false)
        #expect(searchOutcome.succeeded == true)
        #expect(searchOutcome.payloadJSON.contains("Swift 6.2 Concurrency Guide"))
        #expect(searchOutcome.payloadJSON.contains("nonisolated(nonsending)"))

        // Wrong version filter excludes the Swift 6.2 doc.
        let wrongVersionOutcome = await router.execute(
            InferenceToolCall(
                id: "search_2",
                name: "search_study_sources",
                argumentsJSON: #"{"query":"nonsending executor","tool_version":"5.9","top_k":3}"#
            ),
            includeOnlineTools: false
        )
        #expect(wrongVersionOutcome.succeeded == true)
        #expect(wrongVersionOutcome.payloadJSON.contains(#""result_count":0"#))
    }

    @Test("StudySourceSearching version filter matches on semantic token boundaries and avoids substring false positives")
    func versionBoundaryMatchingRejectsFalseSubstrings() async throws {
        // Direct boundary unit checks
        #expect(FTSStudySourceSearcher.matchesToolVersion(documentVersion: "6.2", requestedVersion: "6.2") == true)
        #expect(FTSStudySourceSearcher.matchesToolVersion(documentVersion: "6.2.1", requestedVersion: "6.2") == true)
        #expect(FTSStudySourceSearcher.matchesToolVersion(documentVersion: "v6.2.3", requestedVersion: "6.2") == true)
        #expect(FTSStudySourceSearcher.matchesToolVersion(documentVersion: "swift-6.2", requestedVersion: "6.2") == true)
        #expect(FTSStudySourceSearcher.matchesToolVersion(documentVersion: "16.0", requestedVersion: "1") == false)
        #expect(FTSStudySourceSearcher.matchesToolVersion(documentVersion: "6.20", requestedVersion: "6.2") == false)
        #expect(FTSStudySourceSearcher.matchesToolVersion(documentVersion: "16.2", requestedVersion: "6.2") == false)

        // End-to-end FTS search check: requesting version "1" must NOT return a "16.0" document.
        let db = try EndymionDatabase.inMemory()
        let store = MemoryStore(database: db)
        let doc16 = StudyDocument(
            id: "xcode-16",
            title: "Xcode 16 Release Notes",
            fileHash: "hash16",
            toolVersion: "16.0"
        )
        try store.saveStudyDocument(
            doc16,
            chunks: [
                DocumentChunk(
                    id: "xcode-16#0",
                    documentID: doc16.id,
                    headingPath: "Build System",
                    content: "Swift Testing ships built into Xcode 16 toolchains."
                )
            ]
        )

        let searcher = FTSStudySourceSearcher(memoryStore: store)
        let falseMatch = try await searcher.search(query: "Swift Testing", domain: nil, toolVersion: "1", topK: 5)
        #expect(falseMatch.isEmpty)

        let validMatch = try await searcher.search(query: "Swift Testing", domain: nil, toolVersion: "16", topK: 5)
        #expect(validMatch.count == 1)
        #expect(validMatch[0].toolVersion == "16.0")
    }
}
