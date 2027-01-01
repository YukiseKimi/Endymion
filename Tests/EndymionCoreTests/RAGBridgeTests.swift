import EndymionCore
import EndymionInference
import EndymionMemory
import EndymionRAG
import EndymionTools
import Foundation
import Testing

private struct BridgeMockTransport: WebDocsTransport {
    let body: String

    func fetch(url: URL) async throws -> (Data, HTTPURLResponse) {
        let response = HTTPURLResponse(
            url: url,
            statusCode: 200,
            httpVersion: "HTTP/1.1",
            headerFields: ["Content-Type": "text/html; charset=utf-8"]
        )!
        return (Data(body.utf8), response)
    }
}

private struct BridgeMockResolver: HostResolver {
    func resolveAddresses(host: String) async throws -> [String] {
        ["93.184.216.34"]
    }
}

@Suite("EndymionCore <-> EndymionRAG Bridge", .timeLimit(.minutes(1)))
struct RAGBridgeTests {
    @Test("ToolRouter caches fetched web docs into RAGPipeline and searches them offline via hybrid RRF")
    func fetchAndOfflineHybridSearchThroughToolRouter() async throws {
        let db = try EndymionDatabase.inMemory()
        let store = MemoryStore(database: db)
        let pipeline = RAGPipeline(
            store: store,
            embedder: DeterministicHashEmbedder(dimension: 128)
        )
        let searcher = RAGStudySourceSearcher(pipeline: pipeline)

        let html = """
        <html>
        <head><title>Swift 6.2 InlineArray Notes</title></head>
        <body>
        <h1>InlineArray</h1>
        <p>InlineArray stores fixed-size elements inline on the stack without heap allocation.</p>
        </body>
        </html>
        """
        let onlineFetcher = WebDocsFetcher(
            policy: DocsPolicy(allowOnlineDocs: true),
            transport: BridgeMockTransport(body: html),
            resolver: BridgeMockResolver()
        )
        let onlineRouter = ToolRouter(
            memoryStore: store,
            webDocsFetcher: onlineFetcher,
            studySourceSearcher: searcher
        )

        let fetchOutcome = await onlineRouter.execute(
            InferenceToolCall(
                id: "call-fetch-1",
                name: EndymionToolName.fetchLatestDocs.rawValue,
                argumentsJSON: """
                {
                  "url_or_query": "https://swift.org/docs/inline-array",
                  "tool_name": "Swift",
                  "tool_version": "6.2"
                }
                """
            ),
            includeOnlineTools: true
        )
        #expect(fetchOutcome.succeeded)

        // Now verify offline router finds the cached doc using `"swift-6.2"` filter.
        let offlineRouter = ToolRouter(
            memoryStore: store,
            webDocsFetcher: WebDocsFetcher(policy: .offline),
            studySourceSearcher: searcher
        )
        let searchOutcome = await offlineRouter.execute(
            InferenceToolCall(
                id: "call-search-1",
                name: EndymionToolName.searchStudySources.rawValue,
                argumentsJSON: """
                {
                  "query": "InlineArray fixed-size stack heap allocation",
                  "tool_version": "swift-6.2",
                  "top_k": 3
                }
                """
            ),
            includeOnlineTools: false
        )
        #expect(searchOutcome.succeeded)
        #expect(searchOutcome.payloadJSON.contains("Swift 6.2 InlineArray Notes"))
        #expect(searchOutcome.payloadJSON.contains("without heap allocation"))
    }
}
