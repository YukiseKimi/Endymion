import EndymionCore
import EndymionInference
import EndymionMemory
import EndymionPedagogy
import EndymionTools
import Foundation
import Testing

// MARK: - Deterministic Headless Mock Inference Engine

private actor MockInferenceEngine: InferenceEngine {
    typealias Handler = @Sendable (Int, InferenceTurnRequest) async throws -> InferenceTurnResponse

    private let handler: Handler
    private var callIndex = 0
    private var requests: [InferenceTurnRequest] = []
    private var pressureLevels: [MemoryPressureLevel] = []

    init(responses: [InferenceTurnResponse]) {
        self.handler = { index, _ in
            guard index < responses.count else {
                return InferenceTurnResponse(answerText: "Fallback reply?")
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
        let currentIndex = callIndex
        callIndex += 1
        requests.append(request)

        let response = try await handler(currentIndex, request)
        if !response.reasoningText.isEmpty {
            onReasoning?(response.reasoningText)
        }
        if !response.answerText.isEmpty {
            onChunk?(response.answerText)
        }
        return response
    }

    func handleMemoryPressure(_ level: MemoryPressureLevel) async {
        pressureLevels.append(level)
    }

    func recordedRequests() -> [InferenceTurnRequest] {
        requests
    }

    func recordedPressureLevels() -> [MemoryPressureLevel] {
        pressureLevels
    }
}

// MARK: - Orchestrator Integration Tests (100% Headless, Zero Metal GPU)

@Suite("TutorOrchestrator Headless End-to-End", .timeLimit(.minutes(1)))
struct TutorOrchestratorTests {
    @Test("Full 3-turn tutoring loop exercises real sandboxed code verification, artifacts, FSRS, and async bookkeeping")
    func fullThreeTurnToolLoopAndBookkeeping() async throws {
        let db = try EndymionDatabase.inMemory()
        let store = MemoryStore(database: db)

        let profile = LearnerProfile(
            id: LearnerProfile.defaultID,
            anchorDomains: ["Swift/iOS", "Git"],
            abstractionDirection: .bottomUp,
            pacingMode: .socratic,
            depthTarget: .engineeringImplementation,
            cognitiveBudget: .deepFocus
        )
        try store.saveProfile(profile)

        let router = ToolRouter(
            memoryStore: store,
            codeVerifier: CodeSnippetVerifier(),
            webDocsFetcher: WebDocsFetcher(policy: .offline)
        )

        let engine = MockInferenceEngine(responses: [
            // Turn 1 Round 1: read learner profile
            InferenceTurnResponse(
                answerText: "",
                toolCalls: [
                    InferenceToolCall(
                        id: "call_profile",
                        name: "read_learner_profile",
                        argumentsJSON: "{}"
                    )
                ],
                telemetry: InferenceTelemetry(
                    promptTokens: 200, cachedPromptTokens: 0, generatedTokens: 15,
                    promptTokensPerSecond: 100, generationTokensPerSecond: 40,
                    peakMemoryBytes: 512_000_000, prefixSnapshotReused: false
                )
            ),
            // Turn 1 Round 2: answer after reading profile
            InferenceTurnResponse(
                answerText: "Just like two Swift tasks fighting over one lock, two CPU cores updating adjacent integers share one 64-byte cache line. Before we trace it, do you think false sharing corrupts the final values or only slows them down?",
                telemetry: InferenceTelemetry(
                    promptTokens: 60, cachedPromptTokens: 180, generatedTokens: 45,
                    promptTokensPerSecond: 120, generationTokensPerSecond: 42,
                    peakMemoryBytes: 520_000_000, prefixSnapshotReused: true
                )
            ),
            // Turn 2 Round 1: real sandboxed Python verify_code_snippet + emit_visual_artifact
            InferenceTurnResponse(
                answerText: "",
                toolCalls: [
                    InferenceToolCall(
                        id: "call_verify",
                        name: "verify_code_snippet",
                        argumentsJSON: #"{"language":"python","code":"line_bytes = 64\nint64_bytes = 8\nprint(line_bytes // int64_bytes)","expected_output":"8"}"#
                    ),
                    InferenceToolCall(
                        id: "call_visual",
                        name: "emit_visual_artifact",
                        argumentsJSON: #"{"kind":"memory_layout","title":"64-Byte Cache Line Layout","body":"[ counterA (8B) | counterB (8B) | ... 48B remaining ... ]"}"#
                    )
                ]
            ),
            // Turn 2 Round 2: reply after sandbox verification & artifact emission
            InferenceTurnResponse(
                answerText: "Our verified snippet confirms 8 64-bit counters fit inside one 64-byte cache line. Look at the memory layout diagram: if Core 0 writes counterA while Core 1 writes counterB, what happens to Core 1's cached copy of that line?",
                telemetry: InferenceTelemetry(
                    promptTokens: 90, cachedPromptTokens: 180, generatedTokens: 48,
                    promptTokensPerSecond: 125, generationTokensPerSecond: 41,
                    peakMemoryBytes: 525_000_000, prefixSnapshotReused: true
                )
            ),
            // Turn 3 Round 1: record high-confidence misconception learning event
            InferenceTurnResponse(
                answerText: "",
                toolCalls: [
                    InferenceToolCall(
                        id: "call_record",
                        name: "record_learning_event",
                        argumentsJSON: #"{"concept_id":"cpu-cache-false-sharing","phase":"active_check","outcome":"misconception","learner_confidence":3,"misconception":"Believed false sharing silently overwrites adjacent counter values","analogy_that_clicked":"Two engineers passing one physical whiteboard back and forth"}"#
                    )
                ]
            ),
            // Turn 3 Round 2: hypercorrection contrast reply
            InferenceTurnResponse(
                answerText: "Great prediction to test! Hardware coherence (MESI) keeps both counter values 100% accurate—it only invalidates the shared cache line and forces expensive ownership bounces. How many bytes of padding separate counterA and counterB onto distinct cache lines?",
                telemetry: InferenceTelemetry(
                    promptTokens: 85, cachedPromptTokens: 180, generatedTokens: 44,
                    promptTokensPerSecond: 130, generationTokensPerSecond: 45,
                    peakMemoryBytes: 530_000_000, prefixSnapshotReused: true
                )
            )
        ])

        let session = TutorSession(
            topicGoal: "CPU Cache False Sharing",
            modelID: "mock/qwen35-test"
        )
        let orchestrator = try TutorOrchestrator(
            session: session,
            initialConceptID: "cpu-cache-false-sharing",
            memoryStore: store,
            toolRouter: router,
            engine: engine,
            configuration: TutorOrchestratorConfiguration(
                hardwareProfile: HardwareProfile.detect(physicalMemoryBytes: 16 * 1024 * 1024 * 1024)
            )
        )

        let t0 = Date(timeIntervalSince1970: 1_760_000_000)

        // Turn 1
        let turn1 = try await orchestrator.handleUserMessage(
            "Explain CPU cache false sharing.",
            now: t0
        )
        #expect(turn1.executedToolCalls.count == 1)
        #expect(turn1.executedToolCalls[0].call.name == "read_learner_profile")
        #expect(turn1.executedToolCalls[0].outcome.succeeded == true)
        #expect(turn1.executedToolCalls[0].outcome.payloadJSON.contains("Swift/iOS"))
        #expect(turn1.pedagogicalState.phase == .intuitionAndAnchor)

        // Turn 2 (real Seatbelt Python execution + visual artifact)
        let turn2 = try await orchestrator.handleUserMessage(
            "Show me the concrete cache line math.",
            now: t0.addingTimeInterval(60)
        )
        #expect(turn2.executedToolCalls.count == 2)
        let verifyOutcome = try #require(turn2.executedToolCalls.first { $0.call.name == "verify_code_snippet" }?.outcome)
        #expect(verifyOutcome.succeeded == true)
        let verifyJSON = try #require(
            try JSONSerialization.jsonObject(with: Data(verifyOutcome.payloadJSON.utf8)) as? [String: Any]
        )
        #expect(verifyJSON["succeeded"] as? Bool == true)
        #expect(verifyJSON["expected_output_matched"] as? Bool == true)
        #expect((verifyJSON["stdout"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines) == "8")

        #expect(turn2.visualArtifacts.count == 1)
        #expect(turn2.visualArtifacts[0].kind == .memoryLayout)
        #expect(turn2.visualArtifacts[0].title == "64-Byte Cache Line Layout")
        #expect(turn2.complianceReport.isCompliant == true)

        // Turn 3 (learner answers with high confidence 3 and triggers misconception repair)
        let turn3 = try await orchestrator.handleUserMessage(
            "Core 0 overwrites counterB with stale zeros.",
            learnerConfidence: 3,
            now: t0.addingTimeInterval(120)
        )
        #expect(turn3.executedToolCalls.count == 1)
        #expect(turn3.executedToolCalls[0].call.name == "record_learning_event")
        #expect(turn3.executedToolCalls[0].outcome.succeeded == true)
        #expect(turn3.pedagogicalState.phase == .repairMisconception)

        // Flush async post-turn bookkeeping deterministically.
        await orchestrator.flushBookkeeping()

        // Verify persisted turns in SQLite (3 user + 3 assistant = 6 turns).
        let persistedTurns = try store.turns(forSession: session.id)
        #expect(persistedTurns.count == 6)
        #expect(persistedTurns.filter { $0.role == .user }.count == 3)
        #expect(persistedTurns.filter { $0.role == .assistant }.count == 3)
        #expect(persistedTurns[4].learnerConfidence == 3)
        #expect(persistedTurns[5].toolCallsJSON?.contains("record_learning_event") == true)

        // Verify FSRS review card created for concept.
        let reviewCard = try #require(try store.fetchReviewCard(forConcept: "cpu-cache-false-sharing"))
        #expect(reviewCard.reps == 1)
        #expect(reviewCard.lapses == 1)
        #expect(reviewCard.fsrsStability > 0)

        // Verify misconception log and effective analogy persisted.
        let misconceptions = try store.unresolvedMisconceptions(forConcept: "cpu-cache-false-sharing")
        #expect(misconceptions.count == 1)
        #expect(misconceptions[0].confidenceAtError == 3)

        let updatedProfile = try store.fetchOrCreateDefaultProfile()
        #expect(updatedProfile.effectiveAnalogies.contains { $0.analogy.contains("whiteboard") })

        // Verify async bookkeeping updated calibrationBias (+0.3 overconfident) and currentPhase.
        let concept = try #require(try store.fetchConcept(id: "cpu-cache-false-sharing"))
        #expect(abs(concept.calibrationBias - 0.3) < 0.0001)
        #expect(concept.currentPhase == "repair_misconception")

        // Verify persisted tool_calls_json round-trips cleanly through Gold JSONL export.
        try store.markTurnGold(turnID: turn3.assistantTurn.id)
        let goldJSONL = try store.exportGoldSessionsJSONL()
        #expect(goldJSONL.contains(#""type":"function""#))
        #expect(goldJSONL.contains(#""name":"record_learning_event""#))
    }

    @Test("Malformed tool JSON and unknown keys return retryable errors, leave SQLite unmutated, and succeed on retry")
    func malformedJSONAndUnknownKeysRetryWithoutCorruptingSQLite() async throws {
        let db = try EndymionDatabase.inMemory()
        let store = MemoryStore(database: db)

        let initialProfile = LearnerProfile(
            id: LearnerProfile.defaultID,
            anchorDomains: ["Swift/iOS"],
            pacingMode: .socratic
        )
        try store.saveProfile(initialProfile)

        let router = ToolRouter(memoryStore: store)

        let engine = MockInferenceEngine { callIndex, request in
            switch callIndex {
            case 0:
                // Attempt 1: malformed JSON syntax
                return InferenceTurnResponse(
                    answerText: "",
                    toolCalls: [
                        InferenceToolCall(
                            id: "bad_1",
                            name: "update_learner_preference",
                            argumentsJSON: "{field: pacing_mode"
                        )
                    ]
                )
            case 1:
                // Verify Attempt 1 error was fed back as a tool message and SQLite is STILL untouched!
                let toolFeedback = request.conversationHistory.last
                if toolFeedback?.role != .tool || !(toolFeedback?.content.contains(#""retryable":true"#) ?? false) {
                    return InferenceTurnResponse(answerText: "MISSING_RETRY_FEEDBACK")
                }
                let profileMidRetry = try store.fetchOrCreateDefaultProfile()
                if profileMidRetry.pacingMode != .socratic {
                    return InferenceTurnResponse(answerText: "SQLITE_CORRUPTED_EARLY")
                }
                // Attempt 2: unknown extra key
                return InferenceTurnResponse(
                    answerText: "",
                    toolCalls: [
                        InferenceToolCall(
                            id: "bad_2",
                            name: "update_learner_preference",
                            argumentsJSON: #"{"field":"pacing_mode","value":"guided","reason":"user requested","extra_hallucinated_key":42}"#
                        )
                    ]
                )
            case 2:
                // Verify Attempt 2 error was fed back and SQLite is STILL untouched!
                let profileAfterUnknownKey = try store.fetchOrCreateDefaultProfile()
                if profileAfterUnknownKey.pacingMode != .socratic {
                    return InferenceTurnResponse(answerText: "SQLITE_CORRUPTED_ON_UNKNOWN_KEY")
                }
                // Attempt 3: valid schema-compliant retry
                return InferenceTurnResponse(
                    answerText: "",
                    toolCalls: [
                        InferenceToolCall(
                            id: "good_3",
                            name: "update_learner_preference",
                            argumentsJSON: #"{"field":"pacing_mode","value":"guided","reason":"Learner asked for guided pacing"}"#
                        )
                    ]
                )
            default:
                return InferenceTurnResponse(
                    answerText: "Updated your pacing mode to guided. Ready to walk through the first example?"
                )
            }
        }

        let orchestrator = try TutorOrchestrator(
            session: TutorSession(topicGoal: "Preferences", modelID: "mock/test"),
            initialConceptID: "raft-consensus",
            memoryStore: store,
            toolRouter: router,
            engine: engine,
            configuration: TutorOrchestratorConfiguration(maxToolRounds: 6, maxToolRetries: 2)
        )

        let result = try await orchestrator.handleUserMessage("Switch me to guided pacing please.")
        #expect(result.hitToolRoundLimit == false)
        #expect(result.toolRoundsUsed == 3)
        #expect(result.executedToolCalls.count == 3)
        #expect(result.executedToolCalls[0].outcome.succeeded == false)
        #expect(result.executedToolCalls[0].outcome.retryable == true)
        #expect(result.executedToolCalls[1].outcome.succeeded == false)
        #expect(result.executedToolCalls[1].outcome.retryable == true)
        #expect(result.executedToolCalls[2].outcome.succeeded == true)
        #expect(result.answerText.contains("guided"))

        let finalProfile = try store.fetchOrCreateDefaultProfile()
        #expect(finalProfile.pacingMode == .guided)
    }

    @Test("Infinite tool-call loop terminates cleanly at maxToolRounds without hanging")
    func infiniteToolLoopGuardTerminatesAtCap() async throws {
        let db = try EndymionDatabase.inMemory()
        let store = MemoryStore(database: db)
        let router = ToolRouter(memoryStore: store)

        // Malfunctioning model emits a tool call on every single invocation forever.
        let engine = MockInferenceEngine { index, _ in
            InferenceTurnResponse(
                answerText: "",
                toolCalls: [
                    InferenceToolCall(
                        id: "loop_\(index)",
                        name: "read_learner_profile",
                        argumentsJSON: "{}"
                    )
                ]
            )
        }

        let orchestrator = try TutorOrchestrator(
            session: TutorSession(topicGoal: "Loop Guard", modelID: "mock/test"),
            initialConceptID: "virtual-memory",
            memoryStore: store,
            toolRouter: router,
            engine: engine,
            configuration: TutorOrchestratorConfiguration(maxToolRounds: 3, maxToolRetries: 2)
        )

        let result = try await orchestrator.handleUserMessage("Start lesson.")
        #expect(result.hitToolRoundLimit == true)
        #expect(result.toolRoundsUsed == 3)
        #expect(result.executedToolCalls.count == 3)
        #expect(!result.answerText.isEmpty)

        // 3 executed rounds + 1 final check that triggered the cap = 4 model calls total.
        let requests = await engine.recordedRequests()
        #expect(requests.count == 4)
    }

    @Test("Offline Mode omits fetch_latest_docs from toolSpecs and rejects hallucinated online calls")
    func offlineModeOmitsAndRejectsWebDocsTool() async throws {
        let db = try EndymionDatabase.inMemory()
        let store = MemoryStore(database: db)
        let router = ToolRouter(
            memoryStore: store,
            webDocsFetcher: WebDocsFetcher(policy: .offline)
        )

        let engine = MockInferenceEngine(responses: [
            // Model hallucinates calling fetch_latest_docs while offline.
            InferenceTurnResponse(
                answerText: "",
                toolCalls: [
                    InferenceToolCall(
                        id: "hallucinated_web",
                        name: "fetch_latest_docs",
                        argumentsJSON: #"{"url_or_query":"https://swift.org/documentation","tool_name":"Swift","tool_version":"6.2"}"#
                    )
                ]
            ),
            InferenceTurnResponse(
                answerText: "Online docs are disabled in Offline Mode, so let's work from local principles instead. What do you already know about Swift actors?"
            )
        ])

        let orchestrator = try TutorOrchestrator(
            session: TutorSession(topicGoal: "Offline Guard", modelID: "mock/test"),
            initialConceptID: "swift-actors",
            memoryStore: store,
            toolRouter: router,
            engine: engine,
            configuration: TutorOrchestratorConfiguration(allowOnlineDocs: false)
        )

        let result = try await orchestrator.handleUserMessage("Fetch latest Swift 6.2 docs.")
        let requests = await engine.recordedRequests()
        #expect(requests.count == 2)

        for req in requests {
            #expect(!req.toolNames.contains(EndymionToolName.fetchLatestDocs.rawValue))
            #expect(req.toolSpecs.count == 7)
            #expect(!req.staticPrefix.text.contains("fetch_latest_docs"))
        }

        #expect(result.executedToolCalls.count == 1)
        #expect(result.executedToolCalls[0].call.name == "fetch_latest_docs")
        #expect(result.executedToolCalls[0].outcome.succeeded == false)
        #expect(result.executedToolCalls[0].outcome.retryable == false)
        #expect(result.executedToolCalls[0].outcome.payloadJSON.contains("Offline Mode"))
        #expect(try store.listStudyDocuments().isEmpty)
    }

    @Test("StaticPrefix fingerprint remains byte-identical across 3 turns while TurnSuffix dynamically updates")
    func staticPrefixRemainsImmutableAcrossThreeTurns() async throws {
        let db = try EndymionDatabase.inMemory()
        let store = MemoryStore(database: db)
        try store.saveProfile(
            LearnerProfile(
                id: LearnerProfile.defaultID,
                anchorDomains: ["Relational SQL"],
                pacingMode: .socratic
            )
        )

        let router = ToolRouter(memoryStore: store)
        let engine = MockInferenceEngine(responses: [
            // Turn 1: mutates profile in SQLite — pinned session StaticPrefix MUST NOT change!
            InferenceTurnResponse(
                answerText: "",
                toolCalls: [
                    InferenceToolCall(
                        id: "pref_1",
                        name: "update_learner_preference",
                        argumentsJSON: #"{"field":"pacing_mode","value":"guided","reason":"prefers guided steps"}"#
                    )
                ]
            ),
            InferenceTurnResponse(answerText: "Great—what mental model do you have for WAL logs?"),
            // Turn 2: emits visual artifact -> advances to concreteTrace
            InferenceTurnResponse(
                answerText: "",
                toolCalls: [
                    InferenceToolCall(
                        id: "art_2",
                        name: "emit_visual_artifact",
                        argumentsJSON: #"{"kind":"mermaid","title":"WAL Flow","body":"flowchart LR\nWrite-->WAL-->Disk"}"#
                    )
                ]
            ),
            InferenceTurnResponse(answerText: "Here is the intuition diagram. Ready to trace a crash recovery step?"),
            // Turn 3: final answer in concreteTrace
            InferenceTurnResponse(answerText: "During replay, committed records redo while uncommitted ones undo. What happens if a checkpoint runs mid-transaction?")
        ])

        let orchestrator = try TutorOrchestrator(
            session: TutorSession(topicGoal: "Write-Ahead Logging", modelID: "mock/test"),
            initialConceptID: "write-ahead-logging",
            memoryStore: store,
            toolRouter: router,
            engine: engine
        )

        _ = try await orchestrator.handleUserMessage("Turn 1 message")
        _ = try await orchestrator.handleUserMessage("Turn 2 message")
        _ = try await orchestrator.handleUserMessage("Turn 3 message")
        await orchestrator.flushBookkeeping()

        let requests = await engine.recordedRequests()
        #expect(requests.count == 5)

        let expectedPrefix = requests[0].staticPrefix
        for req in requests {
            #expect(req.staticPrefix.fingerprintHex == expectedPrefix.fingerprintHex)
            #expect(req.staticPrefix.text == expectedPrefix.text)
        }

        // Initial userTurnMessage on Turn 1 (req 0), Turn 2 (req 2), Turn 3 (req 4) must differ
        // and carry the progressing pedagogical phases in `<endymion_turn_context>`.
        let suffix1 = requests[0].userTurnMessage
        let suffix2 = requests[2].userTurnMessage
        let suffix3 = requests[4].userTurnMessage

        #expect(suffix1 != suffix2)
        #expect(suffix2 != suffix3)
        #expect(suffix1.contains("phase: diagnosePrior"))
        #expect(suffix2.contains("phase: intuitionAndAnchor"))
        #expect(suffix3.contains("phase: concreteTrace"))
    }

    @Test("MemoryPressureWatchdog callback compacts orchestrator turn history and notifies InferenceEngine")
    func memoryPressureWatchdogCompactsHistoryAndNotifiesEngine() async throws {
        let db = try EndymionDatabase.inMemory()
        let store = MemoryStore(database: db)
        let router = ToolRouter(memoryStore: store)
        let watchdog = MemoryPressureWatchdog()

        let engine = MockInferenceEngine { index, _ in
            InferenceTurnResponse(answerText: "Reply #\(index + 1)?")
        }

        let orchestrator = try TutorOrchestrator(
            session: TutorSession(topicGoal: "Memory Compaction", modelID: "mock/test"),
            initialConceptID: "b-plus-trees",
            memoryStore: store,
            toolRouter: router,
            engine: engine,
            watchdog: watchdog,
            configuration: TutorOrchestratorConfiguration(
                maxHistoryMessagesOnWarning: 4,
                maxHistoryMessagesOnCritical: 2
            )
        )

        // Generate 5 turns -> 10 in-memory history messages.
        for turn in 1...5 {
            _ = try await orchestrator.handleUserMessage("Learner message \(turn)")
        }
        #expect(await orchestrator.inMemoryHistoryCount == 10)

        // Trigger warning pressure via watchdog and await async observer dispatch.
        watchdog.simulatePressure(.warning)
        try await waitUntil(timeoutMilliseconds: 2_000) {
            await orchestrator.memoryCompactionCount >= 1
        }
        #expect(await orchestrator.inMemoryHistoryCount == 4)

        // Trigger critical pressure via watchdog.
        watchdog.simulatePressure(.critical)
        try await waitUntil(timeoutMilliseconds: 2_000) {
            await orchestrator.memoryCompactionCount >= 2
        }
        #expect(await orchestrator.inMemoryHistoryCount == 2)

        let enginePressure = await engine.recordedPressureLevels()
        #expect(enginePressure == [.warning, .critical])
    }

    @Test("Strict-parser rejectedToolCallErrors trigger retry and fallback cleanly when retries exhaust")
    func rejectedToolCallErrorsRetryAndFallbackGracefully() async throws {
        let db = try EndymionDatabase.inMemory()
        let store = MemoryStore(database: db)
        let router = ToolRouter(memoryStore: store)

        let engine = MockInferenceEngine { index, request in
            switch index {
            case 0:
                return InferenceTurnResponse(
                    answerText: "",
                    rejectedToolCallErrors: ["Rejected tool call 'update_learner_preference' (malformed_syntax): broken XML"]
                )
            case 1:
                // Ensure rejection feedback reached the model before retrying.
                let sawFeedback = request.conversationHistory.contains {
                    $0.content.contains("Tool call rejected:") && $0.content.contains("malformed_syntax")
                }
                return InferenceTurnResponse(
                    answerText: sawFeedback
                        ? "Recovered after schema retry. Shall we check your intuition now?"
                        : "MISSING_REJECTION_FEEDBACK"
                )
            default:
                return InferenceTurnResponse(
                    answerText: "",
                    rejectedToolCallErrors: ["Rejected tool call (incomplete_output): truncated payload"]
                )
            }
        }

        let orchestrator = try TutorOrchestrator(
            session: TutorSession(topicGoal: "Rejection Recovery", modelID: "mock/test"),
            initialConceptID: "lock-free-atomics",
            memoryStore: store,
            toolRouter: router,
            engine: engine,
            configuration: TutorOrchestratorConfiguration(maxToolRounds: 4, maxToolRetries: 1)
        )

        // Turn 1 recovers cleanly on retry #1.
        let turn1 = try await orchestrator.handleUserMessage("Help me understand CAS loops.")
        #expect(turn1.answerText.contains("Recovered after schema retry"))
        #expect(turn1.toolRoundsUsed == 1)

        // Turn 2 exhausts maxToolRetries=1 with blank answerText -> produces safe non-empty fallback.
        let turn2 = try await orchestrator.handleUserMessage("Try again.")
        #expect(!turn2.answerText.isEmpty)
    }

    @Test("Odd memory-pressure retention cap aligns compacted history on a clean user boundary")
    func oddCompactionLimitPreservesUserTurnBoundary() async throws {
        let db = try EndymionDatabase.inMemory()
        let store = MemoryStore(database: db)
        let router = ToolRouter(memoryStore: store)
        let engine = MockInferenceEngine { index, _ in
            InferenceTurnResponse(answerText: "Response \(index)?")
        }

        let orchestrator = try TutorOrchestrator(
            session: TutorSession(topicGoal: "Boundary Alignment", modelID: "mock/test"),
            initialConceptID: "memory-barriers",
            memoryStore: store,
            toolRouter: router,
            engine: engine,
            configuration: TutorOrchestratorConfiguration(
                maxHistoryMessagesOnWarning: 3,
                maxHistoryMessagesOnCritical: 1
            )
        )

        for i in 1...4 {
            _ = try await orchestrator.handleUserMessage("User prompt \(i)")
        }
        #expect(await orchestrator.inMemoryHistoryCount == 8)

        // Suffix of 3 on [U, A, U, A, U, A, U, A] would start with A; dropping leading A yields 2 ([U, A]).
        await orchestrator.handleMemoryPressure(.warning)
        #expect(await orchestrator.inMemoryHistoryCount == 2)

        // Next turn's history must start with `.user`.
        _ = try await orchestrator.handleUserMessage("Post-compaction prompt")
        let lastRequest = try #require(await engine.recordedRequests().last)
        #expect(lastRequest.conversationHistory.first?.role == .user)
    }

    @Test("Background bookkeeping uses column-targeted UPDATE and never clobbers concurrent masteryScore or summary edits")
    func backgroundBookkeepingPreservesConcurrentMasteryAndSummary() async throws {
        let db = try EndymionDatabase.inMemory()
        let store = MemoryStore(database: db)

        // Seed concept with learner's own-words summary and initial mastery.
        try store.upsertConcept(
            ConceptNode(
                id: "raft-quorum",
                domain: "distributed-systems",
                title: "Raft Quorum Intersection",
                masteryScore: 0.4,
                calibrationBias: 0.0,
                currentPhase: "active_check",
                summaryInOwnWords: "Any two majorities must share at least one node."
            )
        )

        let router = ToolRouter(memoryStore: store)
        let engine = MockInferenceEngine(responses: [
            InferenceTurnResponse(
                answerText: "",
                toolCalls: [
                    InferenceToolCall(
                        id: "evt_1",
                        name: "record_learning_event",
                        argumentsJSON: #"{"concept_id":"raft-quorum","phase":"active_check","outcome":"correct","learner_confidence":2}"#
                    )
                ]
            ),
            InferenceTurnResponse(answerText: "Spot on! Ready to formalize the quorum invariant?")
        ])

        let orchestrator = try TutorOrchestrator(
            session: TutorSession(topicGoal: "Raft", modelID: "mock/test"),
            initialConceptID: "raft-quorum",
            initialPhase: .activeCheck,
            memoryStore: store,
            toolRouter: router,
            engine: engine
        )

        _ = try await orchestrator.handleUserMessage("Two majorities always overlap.", learnerConfidence: 2)

        // Simulate a concurrent mastery/summary edit arriving right before or during bookkeeping!
        var concurrentlyEdited = try #require(try store.fetchConcept(id: "raft-quorum"))
        concurrentlyEdited.masteryScore = 0.92
        concurrentlyEdited.summaryInOwnWords = "Updated crisp learner recap."
        try store.upsertConcept(concurrentlyEdited)

        await orchestrator.flushBookkeeping()

        let finalConcept = try #require(try store.fetchConcept(id: "raft-quorum"))
        // Bookkeeping updated calibrationBias (-0.15 for confidence 2 + correct) and currentPhase...
        #expect(abs(finalConcept.calibrationBias - (-0.15)) < 0.0001)
        #expect(finalConcept.currentPhase == "formalize_and_name")
        // ...WITHOUT clobbering concurrent masteryScore or summaryInOwnWords!
        #expect(abs(finalConcept.masteryScore - 0.92) < 0.0001)
        #expect(finalConcept.summaryInOwnWords == "Updated crisp learner recap.")
    }

    @Test("Unevaluated turn with learnerConfidence does not fabricate FSRS review cards or calibrationBias shifts")
    func unevaluatedTurnDoesNotFabricateFSRSOrCalibrationBias() async throws {
        let db = try EndymionDatabase.inMemory()
        let store = MemoryStore(database: db)
        let router = ToolRouter(memoryStore: store)
        let engine = MockInferenceEngine(responses: [
            // Model replies conversationally WITHOUT calling `record_learning_event`.
            InferenceTurnResponse(answerText: "Thanks for sharing! Let's check what happens on a page fault?")
        ])

        let orchestrator = try TutorOrchestrator(
            session: TutorSession(topicGoal: "Page Tables", modelID: "mock/test"),
            initialConceptID: "page-tables",
            initialPhase: .activeCheck,
            memoryStore: store,
            toolRouter: router,
            engine: engine
        )

        _ = try await orchestrator.handleUserMessage(
            "I think the MMU walks the page table on a TLB miss.",
            learnerConfidence: 3
        )
        await orchestrator.flushBookkeeping()

        // Must NOT fabricate a ReviewCard or alter calibrationBias when no evaluation event occurred.
        #expect(try store.fetchReviewCard(forConcept: "page-tables") == nil)
        let concept = try #require(try store.fetchConcept(id: "page-tables"))
        #expect(concept.calibrationBias == 0.0)
    }

    @Test("Mixed turn with valid tool call and rejected tool call executes valid call and forwards rejection feedback")
    func mixedValidAndRejectedToolCallPreservesRejectionFeedback() async throws {
        let db = try EndymionDatabase.inMemory()
        let store = MemoryStore(database: db)
        let router = ToolRouter(memoryStore: store)

        let engine = MockInferenceEngine { index, request in
            switch index {
            case 0:
                // Mixed turn: 1 valid tool call + 1 parser-rejected tool call in the same response.
                return InferenceTurnResponse(
                    answerText: "",
                    toolCalls: [
                        InferenceToolCall(
                            id: "valid_profile",
                            name: "read_learner_profile",
                            argumentsJSON: "{}"
                        )
                    ],
                    rejectedToolCallErrors: [
                        "Rejected tool call 'emit_visual_artifact' (invalid_arguments): missing body"
                    ]
                )
            case 1:
                // Verify BOTH the `.tool` output for read_learner_profile AND the rejection feedback reached the model!
                let sawProfileToolResult = request.conversationHistory.contains {
                    $0.role == .tool && $0.toolName == "read_learner_profile"
                }
                let sawRejectionFeedback = request.conversationHistory.contains {
                    $0.role == .user && $0.content.contains("emit_visual_artifact") && $0.content.contains("rejected")
                }
                guard sawProfileToolResult && sawRejectionFeedback else {
                    return InferenceTurnResponse(answerText: "DROPPED_MIXED_FEEDBACK")
                }
                // Model retries the rejected visual artifact cleanly!
                return InferenceTurnResponse(
                    answerText: "",
                    toolCalls: [
                        InferenceToolCall(
                            id: "retry_visual",
                            name: "emit_visual_artifact",
                            argumentsJSON: #"{"kind":"mermaid","title":"TLB Lookup","body":"flowchart LR\nVA-->TLB-->PA"}"#
                        )
                    ]
                )
            default:
                return InferenceTurnResponse(answerText: "Here is the TLB lookup diagram. What happens on a TLB miss?")
            }
        }

        let orchestrator = try TutorOrchestrator(
            session: TutorSession(topicGoal: "TLB", modelID: "mock/test"),
            initialConceptID: "tlb-caching",
            memoryStore: store,
            toolRouter: router,
            engine: engine
        )

        let result = try await orchestrator.handleUserMessage("Explain TLB lookups.")
        #expect(result.answerText.contains("TLB lookup diagram"))
        #expect(result.visualArtifacts.count == 1)
        #expect(result.visualArtifacts[0].title == "TLB Lookup")
        #expect(result.executedToolCalls.count == 2)
    }

    @Test("Custom non-default profileID routes cleanly end-to-end and failed tool calls stay out of persisted toolCallsJSON")
    func customProfileIDEndToEndAndFailedCallsExcludedFromGoldExport() async throws {
        let db = try EndymionDatabase.inMemory()
        let store = MemoryStore(database: db)

        let customProfileID = "learner-ada"
        try store.saveProfile(
            LearnerProfile(
                id: customProfileID,
                anchorDomains: ["Compilers", "Functional Programming"],
                pacingMode: .socratic
            )
        )
        // Seed default profile too so we can prove it stays untouched!
        try store.saveProfile(
            LearnerProfile(
                id: LearnerProfile.defaultID,
                anchorDomains: ["Default Only"],
                pacingMode: .rapidReview
            )
        )

        // Deliberately construct ToolRouter with default profileID to prove TutorOrchestrator threads session.profileID!
        let router = ToolRouter(memoryStore: store)
        let engine = MockInferenceEngine(responses: [
            // Round 1: malformed call (should NOT be persisted into toolCallsJSON!)
            InferenceTurnResponse(
                answerText: "",
                toolCalls: [
                    InferenceToolCall(
                        id: "failed_pref",
                        name: "update_learner_preference",
                        argumentsJSON: "{malformed"
                    )
                ]
            ),
            // Round 2: read profile + update preference + record analogy on custom profileID
            InferenceTurnResponse(
                answerText: "",
                toolCalls: [
                    InferenceToolCall(
                        id: "read_ada",
                        name: "read_learner_profile",
                        argumentsJSON: "{}"
                    ),
                    InferenceToolCall(
                        id: "upd_ada",
                        name: "update_learner_preference",
                        argumentsJSON: #"{"field":"pacing_mode","value":"guided","reason":"Ada prefers guided steps"}"#
                    ),
                    InferenceToolCall(
                        id: "rec_ada",
                        name: "record_learning_event",
                        argumentsJSON: #"{"concept_id":"ssa-form","phase":"active_check","outcome":"correct","learner_confidence":3,"analogy_that_clicked":"Immutable let-bindings with explicit merge nodes"}"#
                    )
                ]
            ),
            InferenceTurnResponse(answerText: "Locked in SSA phi-node intuition! Ready for a dominance frontier transfer check?")
        ])

        let session = TutorSession(
            profileID: customProfileID,
            topicGoal: "SSA Form",
            modelID: "mock/test"
        )
        let orchestrator = try TutorOrchestrator(
            session: session,
            initialConceptID: "ssa-form",
            memoryStore: store,
            toolRouter: router,
            engine: engine
        )

        let result = try await orchestrator.handleUserMessage("Walk me through SSA form.", learnerConfidence: 3)
        await orchestrator.flushBookkeeping()

        // Verify read_learner_profile returned Ada's profile, NOT default!
        let readOutcome = try #require(result.executedToolCalls.first { $0.call.id == "read_ada" }?.outcome)
        #expect(readOutcome.payloadJSON.contains("Compilers"))
        #expect(!readOutcome.payloadJSON.contains("Default Only"))

        // Verify Ada's profile received pacing update AND analogy, while default stayed untouched!
        let adaProfile = try store.fetchOrCreateProfile(id: customProfileID)
        #expect(adaProfile.pacingMode == .guided)
        #expect(adaProfile.effectiveAnalogies.contains { $0.analogy.contains("Immutable let-bindings") })

        let defaultProfile = try store.fetchOrCreateDefaultProfile()
        #expect(defaultProfile.pacingMode == .rapidReview)
        #expect(defaultProfile.effectiveAnalogies.isEmpty)

        // Verify failed tool call is preserved in result.executedToolCalls for diagnostics
        // but EXCLUDED from persisted assistantTurn.toolCallsJSON and Gold JSONL export!
        #expect(result.executedToolCalls.contains { $0.call.id == "failed_pref" && !$0.outcome.succeeded })
        let persistedToolJSON = try #require(result.assistantTurn.toolCallsJSON)
        #expect(!persistedToolJSON.contains("failed_pref"))
        #expect(persistedToolJSON.contains("read_ada"))
        #expect(persistedToolJSON.contains("upd_ada"))
        #expect(persistedToolJSON.contains("rec_ada"))

        try store.markTurnGold(turnID: result.assistantTurn.id)
        let exported = try store.exportGoldSessionsJSONL()
        #expect(!exported.contains("failed_pref"))
        #expect(exported.contains("rec_ada"))
    }

    @Test("Concurrent handleUserMessage calls serialize FIFO without interleaving conversationHistory")
    func concurrentUserMessagesSerializeFIFO() async throws {
        let db = try EndymionDatabase.inMemory()
        let store = MemoryStore(database: db)
        let router = ToolRouter(memoryStore: store)

        let engine = MockInferenceEngine { index, _ in
            if index == 0 {
                // Force an actor suspension point so a second concurrent call arrives mid-turn!
                try await Task.sleep(for: .milliseconds(40))
                return InferenceTurnResponse(answerText: "Reply 1?")
            }
            return InferenceTurnResponse(answerText: "Reply 2?")
        }

        let orchestrator = try TutorOrchestrator(
            session: TutorSession(topicGoal: "Serialization", modelID: "mock/test"),
            initialConceptID: "actor-reentrancy",
            memoryStore: store,
            toolRouter: router,
            engine: engine
        )

        async let turn1 = orchestrator.handleUserMessage("First prompt")
        // Yield briefly so turn1 enters the turn slot before turn2 queues behind it.
        try await Task.sleep(for: .milliseconds(5))
        async let turn2 = orchestrator.handleUserMessage("Second prompt")

        let (r1, r2) = try await (turn1, turn2)
        #expect(r1.answerText == "Reply 1?")
        #expect(r2.answerText == "Reply 2?")

        let requests = await engine.recordedRequests()
        #expect(requests.count == 2)
        // Turn 2 must observe Turn 1's complete [user, assistant] pair in conversationHistory!
        #expect(requests[0].conversationHistory.isEmpty)
        #expect(requests[1].conversationHistory.map(\.role) == [.user, .assistant])
        #expect(requests[1].conversationHistory[0].content == "First prompt")
        #expect(requests[1].conversationHistory[1].content == "Reply 1?")
    }

    private func waitUntil(
        timeoutMilliseconds: Int,
        condition: () async -> Bool
    ) async throws {
        let deadline = ContinuousClock.now + .milliseconds(timeoutMilliseconds)
        while ContinuousClock.now < deadline {
            if await condition() {
                return
            }
            try await Task.sleep(for: .milliseconds(10))
        }
    }
}
