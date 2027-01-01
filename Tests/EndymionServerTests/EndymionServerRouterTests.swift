import EndymionCore
import EndymionInference
import EndymionMemory
import EndymionRAG
import EndymionServer
import EndymionTools
import Foundation
import Testing

// MARK: - Deterministic Mock Engine for Server Tests

actor ServerMockInferenceEngine: InferenceEngine {
    typealias Handler = @Sendable (Int, InferenceTurnRequest) async throws -> InferenceTurnResponse

    private let handler: Handler
    private var callIndex = 0
    private var requests: [InferenceTurnRequest] = []

    init(responses: [InferenceTurnResponse]) {
        self.handler = { index, _ in
            guard index < responses.count else {
                return InferenceTurnResponse(answerText: "Default tutor reply?")
            }
            return responses[index]
        }
    }

    init(handler: @escaping Handler) {
        self.handler = handler
    }

    func generateTurn(
        _ request: InferenceTurnRequest,
        onChunk: (@Sendable (String) -> Void)?,
        onReasoning: (@Sendable (String) -> Void)?
    ) async throws -> InferenceTurnResponse {
        let index = callIndex
        callIndex += 1
        requests.append(request)

        let response = try await handler(index, request)
        if !response.reasoningText.isEmpty {
            onReasoning?(response.reasoningText)
        }
        if !response.answerText.isEmpty {
            onChunk?(response.answerText)
        }
        return response
    }

    func handleMemoryPressure(_ level: MemoryPressureLevel) async {}

    func recordedRequests() -> [InferenceTurnRequest] {
        requests
    }
}

// MARK: - Router & Parser Unit Tests (Socket-Free)

@Suite("EndymionServer Router & HTTP Parser", .timeLimit(.minutes(1)))
struct EndymionServerRouterTests {
    private func makeFixture(
        bearerToken: String? = nil,
        requireAuthForHealth: Bool = false,
        allowOnlineDocs: Bool = false,
        maxRequestBodyBytes: Int = EndymionServerRouter.defaultMaxRequestBodyBytes,
        responses: [InferenceTurnResponse] = []
    ) throws -> (
        store: MemoryStore,
        rag: RAGPipeline,
        watchdog: MemoryPressureWatchdog,
        engine: ServerMockInferenceEngine,
        router: EndymionServerRouter
    ) {
        let db = try EndymionDatabase.inMemory()
        let store = MemoryStore(database: db)
        let rag = RAGPipeline(store: store, embedder: DeterministicHashEmbedder())
        let watchdog = MemoryPressureWatchdog()
        let hardware = HardwareProfile.detect(physicalMemoryBytes: 16 * (1 << 30))
        let engine = ServerMockInferenceEngine(responses: responses)
        let router = EndymionServerRouter(
            memoryStore: store,
            ragPipeline: rag,
            engine: engine,
            hardwareProfile: hardware,
            watchdog: watchdog,
            modelID: hardware.defaultInteractiveModelID,
            allowOnlineDocs: allowOnlineDocs,
            bearerToken: bearerToken,
            requireAuthForHealth: requireAuthForHealth,
            maxRequestBodyBytes: maxRequestBodyBytes
        )
        return (store, rag, watchdog, engine, router)
    }

    private func jsonBody<T: Encodable>(_ value: T) throws -> Data {
        try EndymionServerJSON.makeEncoder().encode(value)
    }

    private func decodeJSON<T: Decodable>(_ type: T.Type, from response: HTTPResponse) throws -> T {
        try EndymionServerJSON.makeDecoder().decode(type, from: response.body)
    }

    @Test("GET /health reports hardware tier, RAM, model, live pressure level, SQLite health, and offline flag")
    func healthEndpointReportsDiagnostics() async throws {
        let fixture = try makeFixture(allowOnlineDocs: false)
        fixture.watchdog.simulatePressure(.warning)

        let response = await fixture.router.handle(HTTPRequest(method: "GET", target: "/health"))
        #expect(response.status == .ok)

        let health = try decodeJSON(HealthResponse.self, from: response)
        #expect(health.status == "ok")
        #expect(health.hardwareTier == HardwareTier.companion16GB.rawValue)
        #expect(health.physicalMemoryBytes == 16 * (1 << 30))
        #expect(health.modelID == HardwareProfile.smokeModelID)
        #expect(health.memoryPressure == "warning")
        #expect(health.sqliteHealthy == true)
        #expect(health.allowOnlineDocs == false)
    }

    @Test("GET and PATCH /api/profile persist updates and reject invalid values with 400")
    func profileGetAndPatchLifecycle() async throws {
        let fixture = try makeFixture()

        let initialResponse = await fixture.router.handle(HTTPRequest(method: "GET", target: "/api/profile"))
        #expect(initialResponse.status == .ok)
        let initial = try decodeJSON(LearnerProfile.self, from: initialResponse)
        #expect(initial.id == LearnerProfile.defaultID)

        let patchData = Data(#"{"anchor_domains":["Swift/iOS","Git","Swift/iOS"],"abstraction_direction":"top_down","pacing_mode":"guided","depth_target":"cs_rigor_and_proofs","cognitive_budget":"short"}"#.utf8)
        let patchResponse = await fixture.router.handle(
            HTTPRequest(method: "PATCH", target: "/api/profile", body: patchData)
        )
        #expect(patchResponse.status == .ok)
        let updated = try decodeJSON(LearnerProfile.self, from: patchResponse)
        #expect(updated.anchorDomains == ["Swift/iOS", "Git"])
        #expect(updated.abstractionDirection == .topDown)
        #expect(updated.pacingMode == .guided)
        #expect(updated.depthTarget == .csRigorAndProofs)
        #expect(updated.cognitiveBudget == .short)

        // Confirm persistence in SQLite
        let persisted = try fixture.store.fetchOrCreateDefaultProfile()
        #expect(persisted.cognitiveBudget == .short)
        #expect(persisted.anchorDomains == ["Swift/iOS", "Git"])

        // Invalid enum value -> 400
        let invalidPatch = await fixture.router.handle(
            HTTPRequest(
                method: "PATCH",
                target: "/api/profile",
                body: Data(#"{"pacing_mode":"telepathic"}"#.utf8)
            )
        )
        #expect(invalidPatch.status == .badRequest)
        let err = try decodeJSON(HTTPErrorBody.self, from: invalidPatch)
        #expect(err.error == "invalid_pacing_mode")

        // Empty JSON object patch -> 400
        let emptyPatch = await fixture.router.handle(
            HTTPRequest(method: "PATCH", target: "/api/profile", body: Data("{}".utf8))
        )
        #expect(emptyPatch.status == .badRequest)
    }

    @Test("GET /api/concepts returns concepts in topological DAG order and filters by domain")
    func conceptsTopologicalOrderAndDomainFilter() async throws {
        let fixture = try makeFixture()
        let cacheLines = ConceptNode(id: "cache-lines", domain: "systems", title: "Cache Lines", masteryScore: 0.7)
        let falseSharing = ConceptNode(id: "false-sharing", domain: "systems", title: "False Sharing", masteryScore: 0.2)
        let raftLog = ConceptNode(id: "raft-log", domain: "distributed", title: "Raft Log", masteryScore: 0.5)

        try fixture.store.upsertConcept(falseSharing)
        try fixture.store.upsertConcept(cacheLines)
        try fixture.store.upsertConcept(raftLog)
        try fixture.store.addEdge(
            ConceptEdge(fromConceptID: "cache-lines", toConceptID: "false-sharing", relationType: .prerequisiteOf)
        )

        let allResponse = await fixture.router.handle(HTTPRequest(method: "GET", target: "/api/concepts"))
        #expect(allResponse.status == .ok)
        let allPayload = try decodeJSON(ConceptsListResponse.self, from: allResponse)
        let ids = allPayload.concepts.map(\.id)
        let cacheIdx = try #require(ids.firstIndex(of: "cache-lines"))
        let falseSharingIdx = try #require(ids.firstIndex(of: "false-sharing"))
        #expect(cacheIdx < falseSharingIdx)

        let filteredResponse = await fixture.router.handle(
            HTTPRequest(method: "GET", target: "/api/concepts?domain=systems")
        )
        #expect(filteredResponse.status == .ok)
        let filteredPayload = try decodeJSON(ConceptsListResponse.self, from: filteredResponse)
        #expect(filteredPayload.concepts.map(\.id) == ["cache-lines", "false-sharing"])
    }

    @Test("GET /api/reviews/due returns overdue FSRS cards with limit support and validates limit")
    func dueReviewsQueueAndLimitValidation() async throws {
        let fixture = try makeFixture()
        let now = Date(timeIntervalSince1970: 1_750_000_000)

        let c1 = ConceptNode(id: "c1", domain: "os", title: "Page Tables", masteryScore: 0.4)
        let c2 = ConceptNode(id: "c2", domain: "os", title: "TLB Shootdown", masteryScore: 0.6)
        let c3 = ConceptNode(id: "c3", domain: "os", title: "Future Concept", masteryScore: 0.9)
        try fixture.store.upsertConcept(c1)
        try fixture.store.upsertConcept(c2)
        try fixture.store.upsertConcept(c3)

        try fixture.store.upsertReviewCard(
            ReviewCard(conceptID: "c1", fsrsStability: 2.0, fsrsDifficulty: 5.0, reps: 1, dueAt: now.addingTimeInterval(-172_800))
        )
        try fixture.store.upsertReviewCard(
            ReviewCard(conceptID: "c2", fsrsStability: 4.0, fsrsDifficulty: 4.0, reps: 2, dueAt: now.addingTimeInterval(-3_600))
        )
        try fixture.store.upsertReviewCard(
            ReviewCard(conceptID: "c3", fsrsStability: 10.0, fsrsDifficulty: 3.0, reps: 4, dueAt: now.addingTimeInterval(86_400))
        )

        let limitedResponse = await fixture.router.handle(
            HTTPRequest(method: "GET", target: "/api/reviews/due?limit=1"),
            now: now
        )
        #expect(limitedResponse.status == .ok)
        let limited = try decodeJSON(DueReviewsResponse.self, from: limitedResponse)
        #expect(limited.dueReviews.count == 1)
        #expect(limited.dueReviews[0].card.conceptID == "c1")
        #expect(limited.dueReviews[0].conceptTitle == "Page Tables")
        #expect(limited.dueReviews[0].overdueDays >= 1.9)

        let badLimit = await fixture.router.handle(
            HTTPRequest(method: "GET", target: "/api/reviews/due?limit=0"),
            now: now
        )
        #expect(badLimit.status == .badRequest)
    }

    @Test("GET /api/documents and POST /api/documents/search run hybrid RAG search")
    func documentsListAndHybridSearch() async throws {
        let fixture = try makeFixture()
        _ = try await fixture.rag.indexMarkdown(
            content: """
            # CPU Cache Coherence
            ## False Sharing
            Two independent counters placed on the same 64-byte MESI cache line trigger ownership ping-pong between cores.
            """,
            title: "Concurrency Notes",
            toolVersion: "c11"
        )

        let listResponse = await fixture.router.handle(HTTPRequest(method: "GET", target: "/api/documents"))
        #expect(listResponse.status == .ok)
        let docs = try decodeJSON(DocumentsListResponse.self, from: listResponse)
        #expect(docs.documents.count == 1)
        #expect(docs.documents[0].title == "Concurrency Notes")

        let searchReq = SearchDocumentsRequest(query: "MESI cache line false sharing", domain: nil, toolVersion: nil, topK: 3)
        let searchResponse = await fixture.router.handle(
            HTTPRequest(method: "POST", target: "/api/documents/search", body: try jsonBody(searchReq))
        )
        #expect(searchResponse.status == .ok)
        let hits = try decodeJSON(SearchDocumentsResponse.self, from: searchResponse)
        #expect(!hits.results.isEmpty)
        #expect(hits.results[0].documentTitle == "Concurrency Notes")
        #expect(hits.results[0].rrfScore > 0)

        let blankSearch = await fixture.router.handle(
            HTTPRequest(method: "POST", target: "/api/documents/search", body: Data(#"{"query":"   "}"#.utf8))
        )
        #expect(blankSearch.status == .badRequest)
    }

    @Test("Full session lifecycle: create session, execute turn with visual artifact, mark Gold turn, and export NDJSON")
    func sessionTurnGoldAndExportLifecycle() async throws {
        let artifactArgs = #"{"kind":"memory_layout","title":"64-Byte Cache Line","body":"[a: 8B][b: 8B][unused: 48B]"}"#
        let fixture = try makeFixture(responses: [
            InferenceTurnResponse(
                answerText: "",
                toolCalls: [
                    InferenceToolCall(
                        id: "call_vis_1",
                        name: "emit_visual_artifact",
                        argumentsJSON: artifactArgs
                    )
                ],
                telemetry: InferenceTelemetry(
                    promptTokens: 120, cachedPromptTokens: 0, generatedTokens: 20,
                    promptTokensPerSecond: 100, generationTokensPerSecond: 38,
                    peakMemoryBytes: 400_000_000, prefixSnapshotReused: false
                )
            ),
            InferenceTurnResponse(
                answerText: "Both counters sit in one 64-byte cache line. Does this corrupt the counts or only hurt throughput?",
                telemetry: InferenceTelemetry(
                    promptTokens: 40, cachedPromptTokens: 120, generatedTokens: 22,
                    promptTokensPerSecond: 110, generationTokensPerSecond: 40,
                    peakMemoryBytes: 410_000_000, prefixSnapshotReused: true
                )
            )
        ])

        // 1. Create session
        let createReq = CreateSessionRequest(
            topicGoal: "CPU Cache False Sharing",
            conceptID: "cpu-false-sharing",
            profileID: nil
        )
        let createRes = await fixture.router.handle(
            HTTPRequest(method: "POST", target: "/api/sessions", body: try jsonBody(createReq))
        )
        #expect(createRes.status == .created)
        let created = try decodeJSON(CreateSessionResponse.self, from: createRes)
        #expect(created.conceptID == "cpu-false-sharing")

        // 2. Send turn
        let turnReq = SendTurnRequest(content: "Explain false sharing cleanly.", learnerConfidence: 2)
        let turnRes = await fixture.router.handle(
            HTTPRequest(
                method: "POST",
                target: "/api/sessions/\(created.session.id)/turns",
                body: try jsonBody(turnReq)
            )
        )
        #expect(turnRes.status == .ok)
        let turnPayload = try decodeJSON(SendTurnResponse.self, from: turnRes)
        #expect(turnPayload.sessionID == created.session.id)
        #expect(!turnPayload.turnID.isEmpty)
        #expect(turnPayload.reply.contains("64-byte cache line"))
        #expect(turnPayload.phase == "intuition_and_anchor")
        #expect(turnPayload.visualArtifacts.count == 1)
        #expect(turnPayload.visualArtifacts[0].kind == .memoryLayout)
        #expect(turnPayload.executedTools.count == 1)
        #expect(turnPayload.executedTools[0].toolName == "emit_visual_artifact")
        #expect(turnPayload.executedTools[0].succeeded == true)
        #expect(turnPayload.telemetry.generatedTokens == 42)
        #expect(turnPayload.telemetry.prefixSnapshotReused == true)

        // Confirm persisted turns match returned turn_id
        let persistedTurns = try fixture.store.turns(forSession: created.session.id)
        #expect(persistedTurns.count == 2)
        #expect(persistedTurns.last?.id == turnPayload.turnID)

        // 3. Promote and edit Gold turn
        let editedGold = "Two cores updating adjacent 8-byte fields ping-pong one 64-byte cache line. Prediction check: speed hit or wrong sum?"
        let goldRes = await fixture.router.handle(
            HTTPRequest(
                method: "POST",
                target: "/api/turns/\(turnPayload.turnID)/gold",
                body: try jsonBody(MarkGoldTurnRequest(editedContent: editedGold))
            )
        )
        #expect(goldRes.status == .ok)
        let goldPayload = try decodeJSON(MarkGoldTurnResponse.self, from: goldRes)
        #expect(goldPayload.isGoldExample == true)
        #expect(goldPayload.editedGoldContent == editedGold)

        // 4. Export Gold JSONL
        let exportRes = await fixture.router.handle(HTTPRequest(method: "GET", target: "/api/export/gold"))
        #expect(exportRes.status == .ok)
        #expect(exportRes.header("Content-Type")?.contains("application/x-ndjson") == true)
        let ndjson = try #require(String(data: exportRes.body, encoding: .utf8))
        let lines = ndjson.split(separator: "\n")
        #expect(lines.count == 1)
        #expect(lines[0].contains("ping-pong one 64-byte cache line"))
    }

    @Test("Bearer token guard enforces 401 on missing/bad token and keeps unauthenticated /health minimal")
    func bearerTokenAuthenticationGuard() async throws {
        let secret = "endymion-lan-secret-token-2026"
        let fixture = try makeFixture(bearerToken: secret)

        // Missing token on /api/* -> 401 + WWW-Authenticate: Bearer
        let unauthProfile = await fixture.router.handle(HTTPRequest(method: "GET", target: "/api/profile"))
        #expect(unauthProfile.status == .unauthorized)
        #expect(unauthProfile.header("WWW-Authenticate") == "Bearer")

        // Wrong token on /api/* -> 401
        let wrongToken = await fixture.router.handle(
            HTTPRequest(
                method: "GET",
                target: "/api/profile",
                headers: ["Authorization": "Bearer wrong-secret"]
            )
        )
        #expect(wrongToken.status == .unauthorized)

        // Unauthenticated GET /health -> minimal 200 without hardware/RAM/model disclosure
        let minimalHealth = await fixture.router.handle(HTTPRequest(method: "GET", target: "/health"))
        #expect(minimalHealth.status == .ok)
        let rawHealthText = String(data: minimalHealth.body, encoding: .utf8) ?? ""
        #expect(rawHealthText.contains("\"status\":\"ok\""))
        #expect(!rawHealthText.contains("physical_memory_bytes"))
        #expect(!rawHealthText.contains("model_id"))

        // Bad token on GET /health -> 401
        let badHealth = await fixture.router.handle(
            HTTPRequest(
                method: "GET",
                target: "/health",
                headers: ["Authorization": "Bearer bad-token"]
            )
        )
        #expect(badHealth.status == .unauthorized)

        // Valid token on GET /health & /api/profile -> full 200
        let authHeaders = ["Authorization": "Bearer \(secret)"]
        let fullHealth = await fixture.router.handle(
            HTTPRequest(method: "GET", target: "/health", headers: authHeaders)
        )
        #expect(fullHealth.status == .ok)
        let parsedHealth = try decodeJSON(HealthResponse.self, from: fullHealth)
        #expect(parsedHealth.sqliteHealthy == true)

        let authProfile = await fixture.router.handle(
            HTTPRequest(method: "GET", target: "/api/profile", headers: authHeaders)
        )
        #expect(authProfile.status == .ok)
    }

    @Test("Error status contracts: 400, 404, 405 with Allow header, and 413 body size cap")
    func errorStatusContracts() async throws {
        let fixture = try makeFixture(maxRequestBodyBytes: 64)

        // 404 unknown route
        let notFoundRoute = await fixture.router.handle(HTTPRequest(method: "GET", target: "/api/does-not-exist"))
        #expect(notFoundRoute.status == .notFound)

        // 404 unknown session on turn send
        let notFoundSession = await fixture.router.handle(
            HTTPRequest(
                method: "POST",
                target: "/api/sessions/missing-session/turns",
                body: Data(#"{"content":"Hello"}"#.utf8)
            )
        )
        #expect(notFoundSession.status == .notFound)

        // 404 unknown turn on gold mark
        let notFoundTurn = await fixture.router.handle(
            HTTPRequest(method: "POST", target: "/api/turns/missing-turn/gold")
        )
        #expect(notFoundTurn.status == .notFound)

        // 405 wrong method on known route
        let wrongMethod = await fixture.router.handle(HTTPRequest(method: "DELETE", target: "/api/profile"))
        #expect(wrongMethod.status == .methodNotAllowed)
        #expect(wrongMethod.header("Allow") == "GET, PATCH")

        // 400 malformed JSON
        let badJSON = await fixture.router.handle(
            HTTPRequest(method: "POST", target: "/api/sessions", body: Data("{not-json".utf8))
        )
        #expect(badJSON.status == .badRequest)

        // 400 out-of-range learner_confidence
        let badConfidence = await fixture.router.handle(
            HTTPRequest(
                method: "POST",
                target: "/api/sessions/any/turns",
                body: Data(#"{"content":"Hi","learner_confidence":5}"#.utf8)
            )
        )
        #expect(badConfidence.status == .badRequest)

        // 413 oversized payload
        let oversized = Data(repeating: UInt8(ascii: "x"), count: 128)
        let tooLarge = await fixture.router.handle(
            HTTPRequest(method: "POST", target: "/api/sessions", body: oversized)
        )
        #expect(tooLarge.status == .payloadTooLarge)
    }

    @Test("LAN bind mode strictly refuses missing or blank bearer tokens")
    func lanModeRefusesMissingBearerToken() throws {
        let fixture = try makeFixture(bearerToken: nil)

        let lanNoToken = EndymionServerConfiguration(bindMode: .lan, port: 0, bearerToken: nil)
        #expect(throws: EndymionServerError.lanRequiresBearerToken) {
            try lanNoToken.validate()
        }
        #expect(throws: EndymionServerError.lanRequiresBearerToken) {
            _ = try EndymionHTTPServer(configuration: lanNoToken, router: fixture.router)
        }

        let lanWhitespaceToken = EndymionServerConfiguration(bindMode: .lan, port: 0, bearerToken: "   \n\t ")
        #expect(throws: EndymionServerError.lanRequiresBearerToken) {
            _ = try EndymionHTTPServer(configuration: lanWhitespaceToken, router: fixture.router)
        }

        // Loopback without token is explicitly allowed
        let loopbackNoToken = EndymionServerConfiguration(bindMode: .loopback, port: 0, bearerToken: nil)
        let server = try EndymionHTTPServer(configuration: loopbackNoToken, router: fixture.router)
        #expect(server.configuration.bindMode == .loopback)

        // LAN config WITH token still refuses an unauthenticated router (mismatch)
        let lanWithToken = EndymionServerConfiguration(bindMode: .lan, port: 0, bearerToken: "valid-secret")
        #expect(throws: EndymionServerError.bearerTokenMismatch) {
            _ = try EndymionHTTPServer(configuration: lanWithToken, router: fixture.router)
        }

        // Mismatched tokens on loopback also rejected immediately
        let tokenRouter = EndymionServerRouter(
            memoryStore: fixture.store,
            ragPipeline: fixture.rag,
            engine: fixture.engine,
            bearerToken: "router-secret"
        )
        let differentConfig = EndymionServerConfiguration(bindMode: .loopback, port: 0, bearerToken: "other-secret")
        #expect(throws: EndymionServerError.bearerTokenMismatch) {
            _ = try EndymionHTTPServer(configuration: differentConfig, router: tokenRouter)
        }

        // Non-loopback bindHost rejected in loopback mode
        let badLoopbackHost = EndymionServerConfiguration(bindMode: .loopback, bindHost: "192.168.1.10", port: 0)
        #expect(throws: EndymionServerError.invalidHost("192.168.1.10")) {
            try badLoopbackHost.validate()
        }
    }

    @Test("GET /api/profile returns 404 for unknown explicit profile_id without mutating SQLite, and invalid UTF-8 gold body returns 400")
    func profileGetNoMutationAndGoldInvalidUTF8() async throws {
        let fixture = try makeFixture()

        let missingProfileRes = await fixture.router.handle(
            HTTPRequest(method: "GET", target: "/api/profile?profile_id=nonexistent-learner")
        )
        #expect(missingProfileRes.status == .notFound)
        #expect(try fixture.store.fetchProfile(id: "nonexistent-learner") == nil)

        // Invalid UTF-8 bytes on POST /api/turns/:id/gold -> 400 invalid_utf8
        let invalidUTF8 = Data([0xFF, 0xFE, 0x80])
        let goldBadUTF8 = await fixture.router.handle(
            HTTPRequest(method: "POST", target: "/api/turns/some-turn/gold", body: invalidUTF8)
        )
        #expect(goldBadUTF8.status == .badRequest)
        let err = try decodeJSON(HTTPErrorBody.self, from: goldBadUTF8)
        #expect(err.error == "invalid_utf8")
    }

    @Test("Unhandled internal errors return a safe generic 500 message without leaking exception details")
    func unhandledInternalErrorDoesNotLeakDetails() async throws {
        struct SecretInternalFailure: Error, LocalizedError {
            var errorDescription: String? { "SECRET_PATH=/Users/private/db.sqlite" }
        }

        let db = try EndymionDatabase.inMemory()
        let store = MemoryStore(database: db)
        let rag = RAGPipeline(store: store, embedder: DeterministicHashEmbedder())
        let failingEngine = ServerMockInferenceEngine { _, _ in
            throw SecretInternalFailure()
        }
        let router = EndymionServerRouter(memoryStore: store, ragPipeline: rag, engine: failingEngine)

        let createRes = await router.handle(
            HTTPRequest(method: "POST", target: "/api/sessions", body: try jsonBody(CreateSessionRequest(topicGoal: "Crash Test")))
        )
        let created = try decodeJSON(CreateSessionResponse.self, from: createRes)

        let turnRes = await router.handle(
            HTTPRequest(
                method: "POST",
                target: "/api/sessions/\(created.session.id)/turns",
                body: try jsonBody(SendTurnRequest(content: "Trigger error"))
            )
        )
        #expect(turnRes.status == .internalServerError)
        let err = try decodeJSON(HTTPErrorBody.self, from: turnRes)
        #expect(err.message == "Internal server error.")
        #expect(!err.message.contains("SECRET_PATH"))
    }

    @Test("Fresh router instance rehydrates persisted session history and post-turn phase without regression")
    func routerRehydratesPersistedSessionAcrossRestart() async throws {
        let db = try EndymionDatabase.inMemory()
        let store = MemoryStore(database: db)
        let rag = RAGPipeline(store: store, embedder: DeterministicHashEmbedder())

        let routerA = EndymionServerRouter(
            memoryStore: store,
            ragPipeline: rag,
            engine: ServerMockInferenceEngine(responses: [
                InferenceTurnResponse(answerText: "Turn 1 reply from Router A")
            ])
        )
        let createRes = await routerA.handle(
            HTTPRequest(
                method: "POST",
                target: "/api/sessions",
                body: try jsonBody(CreateSessionRequest(topicGoal: "WAL Recovery", conceptID: "db-wal"))
            )
        )
        #expect(createRes.status == .created)
        let created = try decodeJSON(CreateSessionResponse.self, from: createRes)
        #expect(created.phase == "diagnose_prior")

        let turn1Res = await routerA.handle(
            HTTPRequest(
                method: "POST",
                target: "/api/sessions/\(created.session.id)/turns",
                body: try jsonBody(SendTurnRequest(content: "Explain write-ahead logging."))
            )
        )
        #expect(turn1Res.status == .ok)
        let turn1 = try decodeJSON(SendTurnResponse.self, from: turn1Res)
        // Natural progression from diagnose_prior -> intuition_and_anchor
        #expect(turn1.phase == "intuition_and_anchor")
        await routerA.flushAllBookkeeping()

        // Simulate server restart with a brand-new router over the same MemoryStore
        let engineB = ServerMockInferenceEngine(responses: [
            InferenceTurnResponse(answerText: "Turn 2 reply from Router B")
        ])
        let routerB = EndymionServerRouter(
            memoryStore: store,
            ragPipeline: rag,
            engine: engineB
        )

        let listSessionsRes = await routerB.handle(HTTPRequest(method: "GET", target: "/api/sessions"))
        #expect(listSessionsRes.status == .ok)
        let listed = try decodeJSON(SessionsListResponse.self, from: listSessionsRes)
        #expect(listed.sessions.contains(where: { $0.id == created.session.id }))

        let turn2Res = await routerB.handle(
            HTTPRequest(
                method: "POST",
                target: "/api/sessions/\(created.session.id)/turns",
                body: try jsonBody(SendTurnRequest(content: "How does ARIES redo work?"))
            )
        )
        #expect(turn2Res.status == .ok)
        let turn2 = try decodeJSON(SendTurnResponse.self, from: turn2Res)
        #expect(turn2.reply == "Turn 2 reply from Router B")
        // Verify post-restart phase stayed at intuition_and_anchor (no 1-step regression back to diagnose_prior!)
        #expect(turn2.phase == "intuition_and_anchor")

        // Verify Router B replayed Turn 1 conversationHistory into InferenceTurnRequest!
        let requestsB = await engineB.recordedRequests()
        let lastRequestB = try #require(requestsB.last)
        #expect(lastRequestB.conversationHistory.count == 2)
        #expect(lastRequestB.conversationHistory[0] == .user("Explain write-ahead logging."))
        #expect(lastRequestB.conversationHistory[1] == .assistant("Turn 1 reply from Router A"))
        #expect(lastRequestB.userTurnMessage.contains("intuitionAndAnchor"))

        // All 4 turns (2 user + 2 assistant) must be preserved in SQLite!
        let allTurns = try store.turns(forSession: created.session.id)
        #expect(allTurns.count == 4)
        #expect(allTurns[1].content == "Turn 1 reply from Router A")
        #expect(allTurns[3].content == "Turn 2 reply from Router B")
    }

    @Test("HTTPRequestParser rejects smuggling vectors: conflicting/signed CL, space before colon, bare CR/LF, Transfer-Encoding, oversized headers, and HTTP/1.0 100-continue")
    func parserRejectsHTTPSmugglingVectors() {
        // 1. Conflicting duplicate Content-Length -> 400
        var p1 = HTTPRequestParser()
        if case .failed(let res) = p1.append(Data("POST /api/sessions HTTP/1.1\r\nContent-Length: 2\r\nContent-Length: 4\r\n\r\n{}".utf8)) {
            #expect(res.status == .badRequest)
        } else {
            Issue.record("Expected 400 for conflicting duplicate Content-Length")
        }

        // 2. Signed '+5' Content-Length -> 400
        var p2 = HTTPRequestParser()
        if case .failed(let res) = p2.append(Data("POST /api/sessions HTTP/1.1\r\nContent-Length: +5\r\n\r\nhello".utf8)) {
            #expect(res.status == .badRequest)
        } else {
            Issue.record("Expected 400 for signed Content-Length '+5'")
        }

        // 3. Whitespace before ':' in header name -> 400
        var p3 = HTTPRequestParser()
        if case .failed(let res) = p3.append(Data("GET /health HTTP/1.1\r\nHost : 127.0.0.1\r\n\r\n".utf8)) {
            #expect(res.status == .badRequest)
        } else {
            Issue.record("Expected 400 for whitespace before ':' in header name")
        }

        // 4. Bare LF inside headers -> 400
        var p4 = HTTPRequestParser()
        if case .failed(let res) = p4.append(Data("GET /health HTTP/1.1\r\nHost: 127.0.0.1\nX-Smuggle: 1\r\n\r\n".utf8)) {
            #expect(res.status == .badRequest)
        } else {
            Issue.record("Expected 400 for bare LF inside header block")
        }

        // 5. Bare CR inside headers -> 400
        var p5 = HTTPRequestParser()
        if case .failed(let res) = p5.append(Data("GET /health HTTP/1.1\r\nX-Test: a\rb\r\n\r\n".utf8)) {
            #expect(res.status == .badRequest)
        } else {
            Issue.record("Expected 400 for bare CR inside header value")
        }

        // 6. Transfer-Encoding: identity AND Transfer-Encoding: chunked both rejected -> 400
        for teValue in ["identity", "chunked", ""] {
            var pTE = HTTPRequestParser()
            let raw = "POST /api/sessions HTTP/1.1\r\nTransfer-Encoding: \(teValue)\r\nContent-Length: 2\r\n\r\n{}"
            if case .failed(let res) = pTE.append(Data(raw.utf8)) {
                #expect(res.status == .badRequest)
            } else {
                Issue.record("Expected 400 for Transfer-Encoding: '\(teValue)'")
            }
        }

        // 7. Oversized headers -> 413
        var pHugeHeader = HTTPRequestParser(maxHeaderBytes: 1_024, maxBodyBytes: 1_024)
        let hugeHeaderLine = "GET /health HTTP/1.1\r\nX-Pad: " + String(repeating: "a", count: 1_500) + "\r\n\r\n"
        if case .failed(let res) = pHugeHeader.append(Data(hugeHeaderLine.utf8)) {
            #expect(res.status == .payloadTooLarge)
        } else {
            Issue.record("Expected 413 for oversized HTTP header block")
        }

        // 8. HTTP/1.0 with Expect: 100-continue MUST NOT signal shouldSendContinue
        var p10 = HTTPRequestParser()
        let raw10 = Data("POST /api/sessions HTTP/1.0\r\nExpect: 100-continue\r\nContent-Length: 2\r\n\r\n".utf8)
        if case .incomplete(let shouldSendContinue) = p10.append(raw10) {
            #expect(shouldSendContinue == false)
        } else {
            Issue.record("Expected incomplete(shouldSendContinue: false) for HTTP/1.0")
        }
    }

    @Test("Incremental HTTPRequestParser handles fragmented TCP reads, 100-continue, and early 413 rejection")
    func incrementalHTTPParserHandlesFragmentationAndLimits() throws {
        // 1. Fragmented request split byte-by-byte across headers and body
        let rawRequest = "POST /api/sessions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 23\r\n\r\n{\"topic_goal\":\"Paging\"}"
        var parser = HTTPRequestParser(maxHeaderBytes: 4_096, maxBodyBytes: 1_024)
        var parsedRequest: HTTPRequest?

        for byte in rawRequest.utf8 {
            switch parser.append(Data([byte])) {
            case .incomplete:
                continue
            case .complete(let request):
                parsedRequest = request
            case .failed(let err):
                Issue.record("Unexpected parser failure: \(err.status.code)")
            }
        }

        let completed = try #require(parsedRequest)
        #expect(completed.method == "POST")
        #expect(completed.path == "/api/sessions")
        #expect(String(data: completed.body, encoding: .utf8) == #"{"topic_goal":"Paging"}"#)

        // 2. Early 413 rejection immediately upon oversized Content-Length header
        var tightParser = HTTPRequestParser(maxHeaderBytes: 4_096, maxBodyBytes: 16)
        let oversizedHeader = Data("POST /api/sessions HTTP/1.1\r\nContent-Length: 999999\r\n\r\n".utf8)
        if case .failed(let response) = tightParser.append(oversizedHeader) {
            #expect(response.status == .payloadTooLarge)
        } else {
            Issue.record("Expected immediate 413 Payload Too Large for oversized Content-Length")
        }

        // 3. Expect: 100-continue signals continue before body arrives
        var continueParser = HTTPRequestParser(maxHeaderBytes: 4_096, maxBodyBytes: 1_024)
        let expectHeaders = Data("POST /api/sessions HTTP/1.1\r\nExpect: 100-continue\r\nContent-Length: 2\r\n\r\n".utf8)
        if case .incomplete(let shouldSendContinue) = continueParser.append(expectHeaders) {
            #expect(shouldSendContinue == true)
        } else {
            Issue.record("Expected incomplete(shouldSendContinue: true)")
        }
        if case .complete(let request) = continueParser.append(Data("{}".utf8)) {
            #expect(request.body == Data("{}".utf8))
        } else {
            Issue.record("Expected complete request after body bytes")
        }
    }
}
