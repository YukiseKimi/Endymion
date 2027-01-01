import EndymionCore
import EndymionInference
import EndymionMemory
import EndymionRAG
import EndymionServer
import EndymionTools
import Foundation
import Network
import Testing

@Suite("EndymionHTTPServer Loopback Integration", .timeLimit(.minutes(1)))
struct EndymionHTTPServerIntegrationTests {
    private func makeEphemeralURLSession() -> URLSession {
        let config = URLSessionConfiguration.ephemeral
        config.timeoutIntervalForRequest = 10
        config.timeoutIntervalForResource = 15
        config.httpCookieStorage = nil
        config.urlCache = nil
        return URLSession(configuration: config)
    }

    @Test("Real 127.0.0.1:0 loopback HTTP/1.1 server handles full URLSession study & Gold export flow")
    func loopbackEndToEndURLSessionFlow() async throws {
        let db = try EndymionDatabase.inMemory()
        let store = MemoryStore(database: db)
        let rag = RAGPipeline(store: store, embedder: DeterministicHashEmbedder())
        let hardware = HardwareProfile.detect(physicalMemoryBytes: 16 * (1 << 30))

        let artifactArgs = #"{"kind":"code_diff","title":"Cache-Line Padding Fix","body":"- int64_t b;\n+ char pad[56];\n+ int64_t b;"}"#
        let engine = ServerMockInferenceEngine(responses: [
            InferenceTurnResponse(
                answerText: "",
                toolCalls: [
                    InferenceToolCall(
                        id: "call_diff_1",
                        name: "emit_visual_artifact",
                        argumentsJSON: artifactArgs
                    )
                ],
                telemetry: InferenceTelemetry(
                    promptTokens: 80, cachedPromptTokens: 0, generatedTokens: 16,
                    promptTokensPerSecond: 100, generationTokensPerSecond: 40,
                    peakMemoryBytes: 300_000_000, prefixSnapshotReused: false
                )
            ),
            InferenceTurnResponse(
                answerText: "Padding separates counters into distinct 64-byte cache lines. What trade-off does this introduce?",
                telemetry: InferenceTelemetry(
                    promptTokens: 30, cachedPromptTokens: 80, generatedTokens: 18,
                    promptTokensPerSecond: 120, generationTokensPerSecond: 45,
                    peakMemoryBytes: 310_000_000, prefixSnapshotReused: true
                )
            )
        ])

        let router = EndymionServerRouter(
            memoryStore: store,
            ragPipeline: rag,
            engine: engine,
            hardwareProfile: hardware,
            modelID: hardware.defaultInteractiveModelID
        )
        let config = EndymionServerConfiguration(bindMode: .loopback, port: 0)
        let server = try EndymionHTTPServer(configuration: config, router: router)
        let port = try await server.start()
        defer {
            Task {
                await server.stop()
            }
        }

        #expect(port > 0)
        #expect(await server.actualPort == port)
        #expect(await server.isRunning == true)

        let urlSession = makeEphemeralURLSession()
        defer { urlSession.finishTasksAndInvalidate() }

        let baseURL = URL(string: "http://127.0.0.1:\(port)")!
        let decoder = EndymionServerJSON.makeDecoder()
        let encoder = EndymionServerJSON.makeEncoder()

        // 1. GET /health
        let (healthData, healthRawResponse) = try await urlSession.data(
            from: baseURL.appendingPathComponent("health")
        )
        let healthHTTP = try #require(healthRawResponse as? HTTPURLResponse)
        #expect(healthHTTP.statusCode == 200)
        let health = try decoder.decode(HealthResponse.self, from: healthData)
        #expect(health.sqliteHealthy == true)
        #expect(health.hardwareTier == HardwareTier.companion16GB.rawValue)

        // 2. POST /api/sessions
        var createURLRequest = URLRequest(url: baseURL.appendingPathComponent("api/sessions"))
        createURLRequest.httpMethod = "POST"
        createURLRequest.setValue("application/json", forHTTPHeaderField: "Content-Type")
        createURLRequest.httpBody = try encoder.encode(
            CreateSessionRequest(topicGoal: "False Sharing Padding", conceptID: "false-sharing-pad", profileID: nil)
        )
        let (createData, createRawResponse) = try await urlSession.data(for: createURLRequest)
        let createHTTP = try #require(createRawResponse as? HTTPURLResponse)
        #expect(createHTTP.statusCode == 201)
        let created = try decoder.decode(CreateSessionResponse.self, from: createData)

        // 3. POST /api/sessions/:id/turns
        var turnURLRequest = URLRequest(
            url: baseURL.appendingPathComponent("api/sessions/\(created.session.id)/turns")
        )
        turnURLRequest.httpMethod = "POST"
        turnURLRequest.setValue("application/json", forHTTPHeaderField: "Content-Type")
        turnURLRequest.httpBody = try encoder.encode(
            SendTurnRequest(content: "Show me how padding fixes false sharing.", learnerConfidence: 2)
        )
        let (turnData, turnRawResponse) = try await urlSession.data(for: turnURLRequest)
        let turnHTTP = try #require(turnRawResponse as? HTTPURLResponse)
        #expect(turnHTTP.statusCode == 200)
        let turn = try decoder.decode(SendTurnResponse.self, from: turnData)
        #expect(!turn.turnID.isEmpty)
        #expect(turn.reply.contains("64-byte cache lines"))
        #expect(turn.visualArtifacts.count == 1)
        #expect(turn.visualArtifacts[0].kind == .codeDiff)
        #expect(turn.executedTools.count == 1)
        #expect(turn.telemetry.generatedTokens == 34)

        // 4. POST /api/turns/:id/gold
        let editedGold = "Padding moves each hot counter onto its own 64-byte cache line at the cost of extra RAM footprint. When is that trade-off worth it?"
        var goldURLRequest = URLRequest(
            url: baseURL.appendingPathComponent("api/turns/\(turn.turnID)/gold")
        )
        goldURLRequest.httpMethod = "POST"
        goldURLRequest.setValue("application/json", forHTTPHeaderField: "Content-Type")
        goldURLRequest.httpBody = try encoder.encode(MarkGoldTurnRequest(editedContent: editedGold))
        let (goldData, goldRawResponse) = try await urlSession.data(for: goldURLRequest)
        let goldHTTP = try #require(goldRawResponse as? HTTPURLResponse)
        #expect(goldHTTP.statusCode == 200)
        let gold = try decoder.decode(MarkGoldTurnResponse.self, from: goldData)
        #expect(gold.isGoldExample == true)
        #expect(gold.editedGoldContent == editedGold)

        // 5. GET /api/export/gold
        let (exportData, exportRawResponse) = try await urlSession.data(
            from: baseURL.appendingPathComponent("api/export/gold")
        )
        let exportHTTP = try #require(exportRawResponse as? HTTPURLResponse)
        #expect(exportHTTP.statusCode == 200)
        #expect(exportHTTP.value(forHTTPHeaderField: "Content-Type")?.contains("application/x-ndjson") == true)
        let exported = try #require(String(data: exportData, encoding: .utf8))
        #expect(exported.contains("extra RAM footprint"))

        // Verify valid JSON line
        let firstLine = try #require(exported.split(separator: "\n").first)
        let parsedObject = try JSONSerialization.jsonObject(with: Data(firstLine.utf8)) as? [String: Any]
        let messages = try #require(parsedObject?["messages"] as? [[String: Any]])
        #expect(messages.count == 2)

        await server.stop()
        #expect(await server.isRunning == false)
    }

    @Test("Authenticated loopback server enforces 401 and 413 over real HTTP/1.1 sockets")
    func authenticatedLoopbackEnforces401And413() async throws {
        let db = try EndymionDatabase.inMemory()
        let store = MemoryStore(database: db)
        let rag = RAGPipeline(store: store, embedder: DeterministicHashEmbedder())
        let token = "loopback-test-bearer-token"

        let router = EndymionServerRouter(
            memoryStore: store,
            ragPipeline: rag,
            engine: ServerMockInferenceEngine(responses: []),
            bearerToken: token,
            maxRequestBodyBytes: 128
        )
        let config = EndymionServerConfiguration(
            bindMode: .loopback,
            port: 0,
            bearerToken: token,
            maxRequestBodyBytes: 128
        )
        let server = try EndymionHTTPServer(configuration: config, router: router)
        let port = try await server.start()
        defer {
            Task {
                await server.stop()
            }
        }

        let urlSession = makeEphemeralURLSession()
        defer { urlSession.finishTasksAndInvalidate() }
        let baseURL = URL(string: "http://127.0.0.1:\(port)")!

        // Missing token -> 401
        let (_, unauthResp) = try await urlSession.data(from: baseURL.appendingPathComponent("api/profile"))
        #expect((unauthResp as? HTTPURLResponse)?.statusCode == 401)

        // Valid token -> 200
        var authReq = URLRequest(url: baseURL.appendingPathComponent("api/profile"))
        authReq.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
        let (_, authResp) = try await urlSession.data(for: authReq)
        #expect((authResp as? HTTPURLResponse)?.statusCode == 200)

        // Oversized POST -> 413
        var hugeReq = URLRequest(url: baseURL.appendingPathComponent("api/sessions"))
        hugeReq.httpMethod = "POST"
        hugeReq.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
        hugeReq.httpBody = Data(repeating: UInt8(ascii: "A"), count: 512)
        let (_, hugeResp) = try await urlSession.data(for: hugeReq)
        #expect((hugeResp as? HTTPURLResponse)?.statusCode == 413)

        await server.stop()
    }

    @Test("Loopback server with Bonjour (_endymion._tcp) enabled starts and stops cleanly")
    func bonjourLoopbackStartsAndStopsCleanly() async throws {
        let db = try EndymionDatabase.inMemory()
        let store = MemoryStore(database: db)
        let rag = RAGPipeline(store: store, embedder: DeterministicHashEmbedder())
        let router = EndymionServerRouter(
            memoryStore: store,
            ragPipeline: rag,
            engine: ServerMockInferenceEngine(responses: [])
        )
        let config = EndymionServerConfiguration(
            bindMode: .loopback,
            port: 0,
            enableBonjour: true,
            bonjourServiceName: "Endymion Test Companion"
        )
        let server = try EndymionHTTPServer(configuration: config, router: router)
        let port = try await server.start()
        defer {
            Task {
                await server.stop()
            }
        }
        #expect(port > 0)

        let urlSession = makeEphemeralURLSession()
        defer { urlSession.finishTasksAndInvalidate() }
        let (_, response) = try await urlSession.data(from: URL(string: "http://127.0.0.1:\(port)/health")!)
        #expect((response as? HTTPURLResponse)?.statusCode == 200)

        await server.stop()
        #expect(await server.isRunning == false)
    }

    @Test("Port-in-use conflict fails promptly instead of hanging, and duplicate start() throws alreadyRunning")
    func portInUseFailsPromptlyAndDuplicateStartThrows() async throws {
        let db = try EndymionDatabase.inMemory()
        let store = MemoryStore(database: db)
        let rag = RAGPipeline(store: store, embedder: DeterministicHashEmbedder())
        let router = EndymionServerRouter(
            memoryStore: store,
            ragPipeline: rag,
            engine: ServerMockInferenceEngine(responses: [])
        )

        let serverA = try EndymionHTTPServer(
            configuration: EndymionServerConfiguration(bindMode: .loopback, port: 0),
            router: router
        )
        let boundPort = try await serverA.start()
        defer {
            Task { await serverA.stop() }
        }

        // Duplicate start() on running server must throw alreadyRunning
        await #expect(throws: EndymionServerError.alreadyRunning) {
            _ = try await serverA.start()
        }

        // Second server binding the exact same port must fail promptly (never hang in .waiting!)
        let serverB = try EndymionHTTPServer(
            configuration: EndymionServerConfiguration(bindMode: .loopback, port: boundPort),
            router: router
        )
        do {
            _ = try await serverB.start()
            await serverB.stop()
            Issue.record("Expected port-in-use listenerFailed error")
        } catch let error as EndymionServerError {
            if case .listenerFailed = error {
                // Expected!
            } else {
                Issue.record("Unexpected EndymionServerError: \(error)")
            }
        }
        #expect(await serverB.isRunning == false)

        await serverA.stop()
    }

    @Test("Slow LLM turn exceeding request-read timeout succeeds cleanly, while mid-request EOF returns 400")
    func slowHandlerExceedingReadTimeoutSucceedsAndMidRequestEOFReturns400() async throws {
        let db = try EndymionDatabase.inMemory()
        let store = MemoryStore(database: db)
        let rag = RAGPipeline(store: store, embedder: DeterministicHashEmbedder())

        let slowEngine = ServerMockInferenceEngine { _, _ in
            // Sleep longer than connectionTimeoutSeconds (0.2s) to prove read timeout is cancelled after parse!
            try await Task.sleep(for: .milliseconds(450))
            return InferenceTurnResponse(answerText: "Completed slow generation safely!")
        }
        let router = EndymionServerRouter(
            memoryStore: store,
            ragPipeline: rag,
            engine: slowEngine
        )
        let config = EndymionServerConfiguration(
            bindMode: .loopback,
            port: 0,
            connectionTimeoutSeconds: 0.2
        )
        let server = try EndymionHTTPServer(configuration: config, router: router)
        let port = try await server.start()
        defer {
            Task { await server.stop() }
        }

        let urlSession = makeEphemeralURLSession()
        defer { urlSession.finishTasksAndInvalidate() }
        let baseURL = URL(string: "http://127.0.0.1:\(port)")!
        let encoder = EndymionServerJSON.makeEncoder()
        let decoder = EndymionServerJSON.makeDecoder()

        // 1. Create session + send slow turn (> 2x read timeout!)
        var createReq = URLRequest(url: baseURL.appendingPathComponent("api/sessions"))
        createReq.httpMethod = "POST"
        createReq.httpBody = try encoder.encode(CreateSessionRequest(topicGoal: "Slow Generation"))
        let (createData, _) = try await urlSession.data(for: createReq)
        let created = try decoder.decode(CreateSessionResponse.self, from: createData)

        var turnReq = URLRequest(url: baseURL.appendingPathComponent("api/sessions/\(created.session.id)/turns"))
        turnReq.httpMethod = "POST"
        turnReq.httpBody = try encoder.encode(SendTurnRequest(content: "Take your time."))
        let (turnData, turnRawResp) = try await urlSession.data(for: turnReq)
        #expect((turnRawResp as? HTTPURLResponse)?.statusCode == 200)
        let turn = try decoder.decode(SendTurnResponse.self, from: turnData)
        #expect(turn.reply == "Completed slow generation safely!")

        // 2. Raw TCP client sending truncated body + FIN must receive 400 incomplete_request
        let rawResponse = try await sendRawTCPAndReadResponse(
            port: port,
            payload: Data("POST /api/sessions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 50\r\n\r\n{\"topic_goal\":".utf8)
        )
        #expect(rawResponse.contains("HTTP/1.1 400 Bad Request"))
        #expect(rawResponse.contains("incomplete_request"))

        await server.stop()
    }

    @Test("stop() cleanly cancels and awaits in-flight client requests without hanging")
    func stopDuringInFlightRequestDrainsCleanly() async throws {
        let db = try EndymionDatabase.inMemory()
        let store = MemoryStore(database: db)
        let rag = RAGPipeline(store: store, embedder: DeterministicHashEmbedder())

        let (startedStream, startedCont) = AsyncStream<Void>.makeStream()
        let blockingEngine = ServerMockInferenceEngine { _, _ in
            startedCont.yield()
            try await Task.sleep(for: .seconds(10))
            return InferenceTurnResponse(answerText: "Should be cancelled")
        }
        let router = EndymionServerRouter(memoryStore: store, ragPipeline: rag, engine: blockingEngine)
        let server = try EndymionHTTPServer(
            configuration: EndymionServerConfiguration(bindMode: .loopback, port: 0),
            router: router
        )
        let port = try await server.start()

        let urlSession = makeEphemeralURLSession()
        defer { urlSession.finishTasksAndInvalidate() }
        let baseURL = URL(string: "http://127.0.0.1:\(port)")!
        let encoder = EndymionServerJSON.makeEncoder()
        let decoder = EndymionServerJSON.makeDecoder()

        var createReq = URLRequest(url: baseURL.appendingPathComponent("api/sessions"))
        createReq.httpMethod = "POST"
        createReq.httpBody = try encoder.encode(CreateSessionRequest(topicGoal: "Stop Drain Test"))
        let (createData, _) = try await urlSession.data(for: createReq)
        let created = try decoder.decode(CreateSessionResponse.self, from: createData)

        let inFlightClient = Task {
            var turnReq = URLRequest(url: baseURL.appendingPathComponent("api/sessions/\(created.session.id)/turns"))
            turnReq.httpMethod = "POST"
            turnReq.httpBody = try encoder.encode(SendTurnRequest(content: "Hang until stop"))
            _ = try? await urlSession.data(for: turnReq)
        }

        // Wait until the request is actively inside blockingEngine
        for await _ in startedStream {
            break
        }

        // Stopping must abort the in-flight connection and return quickly (well under the 10s sleep)
        await server.stop()
        #expect(await server.isRunning == false)
        _ = try? await inFlightClient.value
    }

    private func sendRawTCPAndReadResponse(port: UInt16, payload: Data) async throws -> String {
        let queue = DispatchQueue(label: "dev.endymion.test.raw-tcp")
        let nwPort = try #require(NWEndpoint.Port(rawValue: port))
        let connection = NWConnection(host: .ipv4(.loopback), port: nwPort, using: .tcp)
        defer { connection.cancel() }

        try await withCheckedThrowingContinuation { (cont: CheckedContinuation<Void, Error>) in
            connection.stateUpdateHandler = { state in
                switch state {
                case .ready:
                    connection.stateUpdateHandler = nil
                    cont.resume()
                case .failed(let error):
                    connection.stateUpdateHandler = nil
                    cont.resume(throwing: error)
                default:
                    break
                }
            }
            connection.start(queue: queue)
        }

        // Send partial request with .finalMessage (TCP FIN) so server sees EOF mid-body.
        try await withCheckedThrowingContinuation { (cont: CheckedContinuation<Void, Error>) in
            connection.send(
                content: payload,
                contentContext: .finalMessage,
                isComplete: true,
                completion: .contentProcessed { error in
                    if let error {
                        cont.resume(throwing: error)
                    } else {
                        cont.resume()
                    }
                }
            )
        }

        let responseData: Data = await withCheckedContinuation { cont in
            connection.receive(minimumIncompleteLength: 1, maximumLength: 16_384) { data, _, _, _ in
                cont.resume(returning: data ?? Data())
            }
        }
        return String(data: responseData, encoding: .utf8) ?? ""
    }
}
