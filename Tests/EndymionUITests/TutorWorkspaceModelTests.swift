import EndymionCore
import EndymionInference
import EndymionMemory
import EndymionPedagogy
import EndymionRAG
import EndymionTools
import EndymionUI
import Foundation
import Synchronization
import Testing

// MARK: - Headless Mock Inference Engine for UI Model Tests

private actor UIMockInferenceEngine: InferenceEngine {
    typealias Handler = @Sendable (Int, InferenceTurnRequest, (@Sendable (String) -> Void)?) async throws -> InferenceTurnResponse

    let label: String
    private let handler: Handler
    private let onUnload: (@Sendable () async -> Void)?
    private var callIndex = 0
    private var requests: [InferenceTurnRequest] = []
    private var unloadCount = 0

    init(
        label: String = "default",
        responses: [InferenceTurnResponse],
        onUnload: (@Sendable () async -> Void)? = nil
    ) {
        self.label = label
        self.onUnload = onUnload
        self.handler = { index, _, onChunk in
            let response = index < responses.count
                ? responses[index]
                : InferenceTurnResponse(answerText: "[\(label)] Fallback reply?")
            if !response.answerText.isEmpty {
                onChunk?(response.answerText)
            }
            return response
        }
    }

    init(
        label: String = "custom",
        onUnload: (@Sendable () async -> Void)? = nil,
        handler: @escaping Handler
    ) {
        self.label = label
        self.onUnload = onUnload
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

        let response = try await handler(index, request, onChunk)
        if !response.reasoningText.isEmpty {
            onReasoning?(response.reasoningText)
        }
        return response
    }

    func handleMemoryPressure(_ level: MemoryPressureLevel) async {}

    func unload() async {
        unloadCount += 1
        if let onUnload {
            await onUnload()
        }
    }

    func recordedRequests() -> [InferenceTurnRequest] {
        requests
    }

    func recordedUnloadCount() -> Int {
        unloadCount
    }
}

private actor PresetTracker {
    private var presets: [ModelPreset] = []

    func record(_ preset: ModelPreset) {
        presets.append(preset)
    }

    func all() -> [ModelPreset] {
        presets
    }
}

private struct MockModelDownloadService: ModelDownloadService {
    typealias Handler = @Sendable (String, @escaping @Sendable (Double) -> Void) async throws -> URL
    let handler: Handler

    func downloadModel(
        _ modelReference: String,
        onProgress: @escaping @Sendable (Double) -> Void
    ) async throws -> URL {
        try await handler(modelReference, onProgress)
    }
}

private func populateFakeHFCache(
    hubRoot: URL,
    repoID: String,
    revision: String = "rev_main_1",
    weightBytes: Int = 2_048
) throws -> URL {
    let encoded = repoID.replacingOccurrences(of: "/", with: "--")
    let repoDir = hubRoot.appendingPathComponent("models--\(encoded)", isDirectory: true)
    let blobsDir = repoDir.appendingPathComponent("blobs", isDirectory: true)
    let refsDir = repoDir.appendingPathComponent("refs", isDirectory: true)
    let snapDir = repoDir.appendingPathComponent("snapshots/\(revision)", isDirectory: true)
    for dir in [blobsDir, refsDir, snapDir] {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
    }
    try Data(repeating: 0x11, count: 128).write(to: blobsDir.appendingPathComponent("cfg_blob"))
    try Data(repeating: 0x22, count: weightBytes).write(to: blobsDir.appendingPathComponent("w_blob"))
    try Data(revision.utf8).write(to: refsDir.appendingPathComponent("main"))

    let cfgLink = snapDir.appendingPathComponent("config.json")
    let weightLink = snapDir.appendingPathComponent("model.safetensors")
    if !FileManager.default.fileExists(atPath: cfgLink.path) {
        try FileManager.default.createSymbolicLink(atPath: cfgLink.path, withDestinationPath: "../../blobs/cfg_blob")
    }
    if !FileManager.default.fileExists(atPath: weightLink.path) {
        try FileManager.default.createSymbolicLink(atPath: weightLink.path, withDestinationPath: "../../blobs/w_blob")
    }
    return snapDir.standardizedFileURL
}

// MARK: - Headless @MainActor TutorWorkspaceModel Tests (Zero Window Server / Zero Metal GPU)

@Suite("TutorWorkspaceModel Headless UI State", .timeLimit(.minutes(1)))
@MainActor
struct TutorWorkspaceModelTests {
    private static var repositoryRootURL: URL {
        // Tests/EndymionUITests/TutorWorkspaceModelTests.swift -> repo root
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
    }

    @Test("Sending a turn updates messages, advances activePhase, populates Dual-Coding Canvas, and persists to SQLite")
    func sendMessageUpdatesConversationPhaseCanvasAndSQLite() async throws {
        let db = try EndymionDatabase.inMemory()
        let store = MemoryStore(database: db)
        let rag = RAGPipeline(store: store, embedder: DeterministicHashEmbedder())
        let artifactArgs = #"{"kind":"trace_table","title":"MESI Cache-Line Ping-Pong","body":"| Step | Core 0 | Core 1 |\n| --- | --- | --- |\n| 1 | Modified (a) | Invalid |\n| 2 | Invalid | Modified (b) |"}"#

        let engine = UIMockInferenceEngine(responses: [
            InferenceTurnResponse(
                answerText: "",
                toolCalls: [
                    InferenceToolCall(
                        id: "call_artifact",
                        name: "emit_visual_artifact",
                        argumentsJSON: artifactArgs
                    )
                ],
                telemetry: InferenceTelemetry(
                    promptTokens: 150, cachedPromptTokens: 0, generatedTokens: 20,
                    promptTokensPerSecond: 100, generationTokensPerSecond: 38,
                    peakMemoryBytes: 256_000_000, prefixSnapshotReused: false
                )
            ),
            InferenceTurnResponse(
                answerText: "Notice how Core 0 and Core 1 invalidate each other's line on every write. Before we inspect padding, what happens to L1 miss rate?",
                telemetry: InferenceTelemetry(
                    promptTokens: 45, cachedPromptTokens: 150, generatedTokens: 26,
                    promptTokensPerSecond: 120, generationTokensPerSecond: 44,
                    peakMemoryBytes: 260_000_000, prefixSnapshotReused: true
                )
            )
        ])

        let model = TutorWorkspaceModel(
            memoryStore: store,
            ragPipeline: rag,
            engine: engine,
            hardwareProfile: HardwareProfile.detect(physicalMemoryBytes: 16 * (1 << 30))
        )
        try await model.loadInitialState()
        let session = try await model.startNewSession(
            topicGoal: "CPU Cache False Sharing",
            conceptID: "cpu-false-sharing"
        )

        #expect(model.activePhase == .diagnosePrior)

        let turnResult = try await model.sendMessage("Walk me through why adjacent counters slow down.")

        #expect(model.messages.count == 2)
        #expect(model.messages[0].role == .user)
        #expect(model.messages[0].turnID == turnResult.userTurn.id)
        #expect(model.messages[1].role == .assistant)
        #expect(model.messages[1].turnID == turnResult.assistantTurn.id)
        #expect(model.messages[1].visualArtifacts.count == 1)
        #expect(model.messages[1].telemetry?.generatedTokens == 46)

        // Phase advanced from diagnosePrior -> intuitionAndAnchor
        #expect(model.activePhase == .intuitionAndAnchor)

        // Dual-Coding Canvas populated & focused on the newest artifact
        #expect(model.canvasArtifacts.count == 1)
        #expect(model.canvasArtifacts[0].kind == .traceTable)
        #expect(model.canvasArtifacts[0].title == "MESI Cache-Line Ping-Pong")
        #expect(model.canvasEntries.count == 1)
        #expect(model.selectedArtifactID == model.canvasEntries[0].id)

        // Persisted in SQLite
        let persistedTurns = try store.turns(forSession: session.id)
        #expect(persistedTurns.count == 2)
        #expect(persistedTurns[1].id == model.messages[1].turnID)

        // Sidebar mastery tree now tracks the active concept
        #expect(model.concepts.contains(where: { $0.id == "cpu-false-sharing" }))
    }

    @Test("Importing real sample-library files updates studyDocuments idempotently and makes them searchable")
    func importSampleLibraryFilesUpdatesDocumentsAndSearch() async throws {
        let db = try EndymionDatabase.inMemory()
        let store = MemoryStore(database: db)
        let rag = RAGPipeline(store: store, embedder: DeterministicHashEmbedder())
        let engine = UIMockInferenceEngine(responses: [])

        let model = TutorWorkspaceModel(
            memoryStore: store,
            ragPipeline: rag,
            engine: engine
        )
        try await model.loadInitialState()
        #expect(model.studyDocuments.isEmpty)

        let sampleDir = Self.repositoryRootURL.appendingPathComponent("sample-library", isDirectory: true)
        let concurrencyFile = sampleDir.appendingPathComponent("concurrency-memory-models.md")
        let raftFile = sampleDir.appendingPathComponent("distributed-systems-raft.md")
        let vmFile = sampleDir.appendingPathComponent("os-virtual-memory.md")

        #expect(FileManager.default.fileExists(atPath: concurrencyFile.path))
        #expect(FileManager.default.fileExists(atPath: raftFile.path))
        #expect(FileManager.default.fileExists(atPath: vmFile.path))

        let imported = try await model.importStudyFiles(urls: [concurrencyFile, raftFile, vmFile])
        #expect(imported.count == 3)
        #expect(model.studyDocuments.count == 3)

        // Re-importing the exact same files is idempotent (fileHash deduplication)
        _ = try await model.importStudyFiles(urls: [concurrencyFile])
        #expect(model.studyDocuments.count == 3)

        // Imported files are immediately searchable via hybrid RAGPipeline
        let raftHits = try await model.searchStudyLibrary(query: "Raft leader election term split vote", topK: 3)
        #expect(!raftHits.isEmpty)
        #expect(raftHits[0].documentTitle.lowercased().contains("raft"))

        let cacheHits = try await model.searchStudyLibrary(query: "false sharing cache line MESI", topK: 3)
        #expect(!cacheHits.isEmpty)
        #expect(cacheHits[0].content.lowercased().contains("false sharing"))
    }

    @Test("Toggling allowOnlineDocs, cognitiveBudget, and selectedModelPreset updates policy, persistence, and engine routing")
    func togglePolicyBudgetAndModelPreset() async throws {
        let db = try EndymionDatabase.inMemory()
        let store = MemoryStore(database: db)
        let rag = RAGPipeline(store: store, embedder: DeterministicHashEmbedder())
        let hardware = HardwareProfile.detect(physicalMemoryBytes: 16 * (1 << 30))

        let engine4B = UIMockInferenceEngine(
            label: "4B",
            responses: [InferenceTurnResponse(answerText: "Reply from Fast 4B")]
        )
        let engine9B = UIMockInferenceEngine(
            label: "9B",
            responses: [InferenceTurnResponse(answerText: "Reply from Deep 9B")]
        )
        let tracker = PresetTracker()

        let model = TutorWorkspaceModel(
            memoryStore: store,
            ragPipeline: rag,
            engineFactory: { preset, _ in
                Task { await tracker.record(preset) }
                switch preset {
                case .companionFast4B: return engine4B
                case .companionDeep9B, .workstationMoE, .workstationDeep27B: return engine9B
                }
            },
            hardwareProfile: hardware
        )
        try await model.loadInitialState()

        // Default on 16 GB hardware: Offline Mode + Fast 4B + Deep Focus default profile
        #expect(model.allowOnlineDocs == false)
        #expect(model.currentDocsPolicy.allowOnlineDocs == false)
        #expect(model.selectedModelPreset == .companionFast4B)
        #expect(model.cognitiveBudget == .deepFocus)

        // 1. Toggle cognitive budget Short <-> Deep Focus and verify SQLite persistence
        try model.setCognitiveBudget(.short)
        #expect(model.cognitiveBudget == .short)
        #expect(model.learnerProfile.cognitiveBudget == .short)
        #expect(try store.fetchOrCreateDefaultProfile().cognitiveBudget == .short)

        try model.setCognitiveBudget(.deepFocus)
        #expect(model.cognitiveBudget == .deepFocus)
        #expect(try store.fetchOrCreateDefaultProfile().cognitiveBudget == .deepFocus)

        // 2. Start session and send turn in Offline Mode on Fast 4B
        let session = try await model.startNewSession(topicGoal: "Swift Concurrency", conceptID: "swift-actors")
        let offlineTurn = try await model.sendMessage("Explain Swift actor isolation.")
        #expect(offlineTurn.answerText == "Reply from Fast 4B")

        let requests4B = await engine4B.recordedRequests()
        #expect(requests4B.count == 1)
        #expect(!requests4B[0].toolNames.contains("fetch_latest_docs"))

        // 3. Enable Online Docs + switch to Deep 9B and verify tool schema, engine switch, and turn preservation!
        model.toggleOnlineDocs(true)
        #expect(model.allowOnlineDocs == true)
        #expect(model.currentDocsPolicy.allowOnlineDocs == true)

        model.selectModelPreset(.companionDeep9B)
        #expect(model.selectedModelPreset == .companionDeep9B)
        #expect(model.activeModelID == ModelPreset.companionDeep9B.modelID)

        let onlineTurn = try await model.sendMessage("Check latest Swift 6.2 concurrency docs.")
        #expect(onlineTurn.answerText == "Reply from Deep 9B")

        let requests9B = await engine9B.recordedRequests()
        #expect(requests9B.count == 1)
        #expect(requests9B[0].toolNames.contains("fetch_latest_docs"))
        // Rebuilt orchestrator MUST preserve Turn 1 conversation history across policy + model switches!
        #expect(requests9B[0].conversationHistory.count == 2)
        #expect(requests9B[0].conversationHistory[0] == .user("Explain Swift actor isolation."))
        #expect(requests9B[0].conversationHistory[1] == .assistant("Reply from Fast 4B"))

        // Previous 4B engine must have unload() invoked to free unified RAM before loading 9B!
        for _ in 0..<20 {
            if await engine4B.recordedUnloadCount() > 0 { break }
            try await Task.sleep(for: .milliseconds(10))
        }
        #expect(await engine4B.recordedUnloadCount() >= 1)

        // Both Turn 1 (4B) and Turn 2 (9B) remain persisted in SQLite (no cascade wipe on orchestrator rebuild!)
        let persistedTurns = try store.turns(forSession: session.id)
        #expect(persistedTurns.count == 4)
        #expect(model.messages.count == 4)

        let seenPresets = await tracker.all()
        #expect(seenPresets.contains(.companionFast4B))
        #expect(seenPresets.contains(.companionDeep9B))

        // Toggle back to Offline Mode
        model.toggleOnlineDocs(false)
        #expect(model.allowOnlineDocs == false)
        #expect(model.currentDocsPolicy.allowOnlineDocs == false)
    }

    @Test("Updating LearnerProfile from Settings persists anchor domains and preferences cleanly")
    func updateLearnerProfilePersistsChanges() async throws {
        let db = try EndymionDatabase.inMemory()
        let store = MemoryStore(database: db)
        let rag = RAGPipeline(store: store, embedder: DeterministicHashEmbedder())
        let model = TutorWorkspaceModel(
            memoryStore: store,
            ragPipeline: rag,
            engine: UIMockInferenceEngine(responses: [])
        )
        try await model.loadInitialState()

        var edited = model.learnerProfile
        edited.anchorDomains = ["Swift/iOS", "Git", "Audio DSP"]
        edited.abstractionDirection = .topDown
        edited.pacingMode = .guided
        edited.depthTarget = .csRigorAndProofs
        edited.cognitiveBudget = .short

        try model.updateLearnerProfile(edited)

        #expect(model.learnerProfile.anchorDomains == ["Swift/iOS", "Git", "Audio DSP"])
        #expect(model.cognitiveBudget == .short)

        let persisted = try store.fetchOrCreateDefaultProfile()
        #expect(persisted.anchorDomains == ["Swift/iOS", "Git", "Audio DSP"])
        #expect(persisted.abstractionDirection == .topDown)
        #expect(persisted.pacingMode == .guided)
        #expect(persisted.depthTarget == .csRigorAndProofs)
        #expect(persisted.cognitiveBudget == .short)
    }

    @Test("Importing a directory URL indexes all supported files in sample-library")
    func importDirectoryIndexesSampleLibrary() async throws {
        let db = try EndymionDatabase.inMemory()
        let store = MemoryStore(database: db)
        let rag = RAGPipeline(store: store, embedder: DeterministicHashEmbedder())
        let model = TutorWorkspaceModel(
            memoryStore: store,
            ragPipeline: rag,
            engine: UIMockInferenceEngine(responses: [])
        )
        try await model.loadInitialState()

        let sampleDir = Self.repositoryRootURL.appendingPathComponent("sample-library", isDirectory: true)
        let imported = try await model.importStudyFiles(urls: [sampleDir])
        #expect(imported.count >= 3)
        #expect(model.studyDocuments.count >= 3)
    }

    @Test("Marking and editing a Gold Turn persists to SQLite and exports valid Qwen/OpenAI chat JSONL")
    func markAndEditGoldTurnAndExportJSONL() async throws {
        let db = try EndymionDatabase.inMemory()
        let store = MemoryStore(database: db)
        let rag = RAGPipeline(store: store, embedder: DeterministicHashEmbedder())
        let engine = UIMockInferenceEngine(responses: [
            InferenceTurnResponse(answerText: "Original verbose assistant reply.")
        ])

        let model = TutorWorkspaceModel(
            memoryStore: store,
            ragPipeline: rag,
            engine: engine
        )
        try await model.loadInitialState()
        let session = try await model.startNewSession(topicGoal: "Virtual Memory TLB", conceptID: "vm-tlb")
        let result = try await model.sendMessage("Why does a TLB exist?")

        let assistantTurnID = result.assistantTurn.id
        let editedGold = "A TLB caches recent virtual-to-physical page translations right next to the CPU so address lookup skips multi-level page-table walks. What happens on a context switch without ASIDs?"

        try model.markGoldTurn(turnID: assistantTurnID, editedContent: editedGold)

        // In-memory UI message reflects Gold state immediately
        let assistantMsg = try #require(model.messages.first(where: { $0.turnID == assistantTurnID }))
        #expect(assistantMsg.isGoldExample == true)
        #expect(assistantMsg.editedGoldContent == editedGold)
        #expect(assistantMsg.displayedContent == editedGold)

        // Persisted turn in SQLite reflects Gold state
        let persisted = try #require(try store.turns(forSession: session.id).first(where: { $0.id == assistantTurnID }))
        #expect(persisted.isGoldExample == true)
        #expect(persisted.editedGoldContent == editedGold)

        // Exported JSONL is valid and uses edited Gold text
        let jsonl = try model.exportGoldJSONL()
        let lines = jsonl.split(separator: "\n")
        #expect(lines.count == 1)

        let decoded = try JSONSerialization.jsonObject(with: Data(lines[0].utf8)) as? [String: Any]
        let exportedMessages = try #require(decoded?["messages"] as? [[String: Any]])
        #expect(exportedMessages.count == 2)
        #expect(exportedMessages[0]["role"] as? String == "user")
        #expect(exportedMessages[1]["role"] as? String == "assistant")
        #expect(exportedMessages[1]["content"] as? String == editedGold)
    }

    @Test("FSRS due warm-up queue launches warmUpReview with confidence picker and records confidence")
    func dueReviewsWarmUpAndConfidencePicker() async throws {
        let db = try EndymionDatabase.inMemory()
        let store = MemoryStore(database: db)
        let rag = RAGPipeline(store: store, embedder: DeterministicHashEmbedder())
        let now = Date(timeIntervalSince1970: 1_750_000_000)

        try store.upsertConcept(
            ConceptNode(id: "raft-quorum", domain: "distributed", title: "Raft Quorum", masteryScore: 0.5)
        )
        try store.upsertReviewCard(
            ReviewCard(conceptID: "raft-quorum", fsrsStability: 3.0, fsrsDifficulty: 5.0, reps: 2, dueAt: now.addingTimeInterval(-86_400))
        )

        let engine = UIMockInferenceEngine(responses: [
            InferenceTurnResponse(answerText: "Quick recall check logged — great catch on majority overlap!")
        ])

        let model = TutorWorkspaceModel(memoryStore: store, ragPipeline: rag, engine: engine)
        try await model.loadInitialState(now: now)

        #expect(model.dueReviews.count == 1)
        #expect(model.dueReviews[0].conceptTitle == "Raft Quorum")

        let session = try await model.startWarmUpSession(for: model.dueReviews[0], now: now)
        #expect(model.activePhase == .warmUpReview)
        #expect(model.shouldShowConfidencePicker == true)

        model.selectedConfidence = 3
        _ = try await model.sendMessage("A majority of 5 nodes is 3, guaranteeing overlap between quorums.", now: now)
        #expect(model.selectedConfidence == nil)

        let turns = try store.turns(forSession: session.id)
        #expect(turns.first?.learnerConfidence == 3)
    }

    @Test("MarkdownTableParser parses trace/comparison tables cleanly and falls back on plain text")
    func markdownTableParserContract() throws {
        let markdown = """
        | Primitive | Ownership | Blocks Thread? |
        | :--- | :---: | ---: |
        | Mutex | Single owner | Yes |
        | Atomic CAS | Lock-free | No |
        """
        let parsed = try #require(MarkdownTableParser.parse(markdown))
        #expect(parsed.headers == ["Primitive", "Ownership", "Blocks Thread?"])
        #expect(parsed.rows.count == 2)
        #expect(parsed.rows[0] == ["Mutex", "Single owner", "Yes"])
        #expect(parsed.rows[1] == ["Atomic CAS", "Lock-free", "No"])

        #expect(MarkdownTableParser.parse("Just plain monospace text without table separators.") == nil)
    }

    @Test("Turn-1 double-tap sendMessage rejects overlapping sends immediately without corrupting state")
    func turnOneDoubleTapConcurrencyRejectedCleanly() async throws {
        let db = try EndymionDatabase.inMemory()
        let store = MemoryStore(database: db)
        let rag = RAGPipeline(store: store, embedder: DeterministicHashEmbedder())

        let (enteredStream, enteredCont) = AsyncStream<Void>.makeStream()
        let slowEngine = UIMockInferenceEngine(label: "slow") { _, _, onChunk in
            enteredCont.yield()
            try await Task.sleep(for: .milliseconds(120))
            onChunk?("First reply")
            return InferenceTurnResponse(answerText: "First reply")
        }

        let model = TutorWorkspaceModel(memoryStore: store, ragPipeline: rag, engine: slowEngine)
        try await model.loadInitialState()

        // Launch Turn 1 (auto-creating a session!) without awaiting immediately
        let firstTask = Task { @MainActor in
            try await model.sendMessage("First question")
        }
        for await _ in enteredStream {
            break
        }

        #expect(model.isSending == true)

        // Second concurrent send MUST fail with turnAlreadyInFlight
        await #expect(throws: TutorWorkspaceError.turnAlreadyInFlight) {
            _ = try await model.sendMessage("Double-tap question")
        }

        let firstResult = try await firstTask.value
        #expect(firstResult.answerText == "First reply")
        #expect(model.isSending == false)
        #expect(model.messages.count == 2)
    }

    @Test("Mid-stream startNewSession and selectModelPreset cancel active send and block stale mutations")
    func midStreamSessionResetAndModelSwitchCancelActiveSend() async throws {
        let db = try EndymionDatabase.inMemory()
        let store = MemoryStore(database: db)
        let rag = RAGPipeline(store: store, embedder: DeterministicHashEmbedder())

        let (enteredStream, enteredCont) = AsyncStream<Void>.makeStream()
        let slowEngine = UIMockInferenceEngine(label: "slow") { _, _, onChunk in
            onChunk?("Stale chunk...")
            enteredCont.yield()
            try await Task.sleep(for: .seconds(5))
            return InferenceTurnResponse(answerText: "Stale final reply")
        }

        let model = TutorWorkspaceModel(memoryStore: store, ragPipeline: rag, engine: slowEngine)
        try await model.loadInitialState()
        _ = try await model.startNewSession(topicGoal: "Old Topic", conceptID: "old-topic")

        let sendTask = Task { @MainActor in
            try await model.sendMessage("Start slow turn")
        }
        for await _ in enteredStream {
            break
        }

        // Start a brand-new session mid-stream
        let newSession = try await model.startNewSession(topicGoal: "Fresh Topic", conceptID: "fresh-topic")
        #expect(model.activeSession?.id == newSession.id)
        #expect(model.isSending == false)
        #expect(model.streamingAnswerText.isEmpty)
        #expect(model.messages.isEmpty)

        // Cancelled send throws CancellationError and NEVER leaks stale messages into Fresh Topic
        do {
            _ = try await sendTask.value
            Issue.record("Expected CancellationError when session reset mid-stream")
        } catch is CancellationError {
            // Expected!
        }
        #expect(model.messages.isEmpty)
        #expect(model.streamingAnswerText.isEmpty)
    }

    @Test("Send failure surfaces errorMessage cleanly without leaving isSending stuck")
    func sendFailureSurfacesErrorCleanly() async throws {
        struct MockInferenceFailure: Error, LocalizedError {
            var errorDescription: String? { "Synthetic inference failure" }
        }

        let db = try EndymionDatabase.inMemory()
        let store = MemoryStore(database: db)
        let rag = RAGPipeline(store: store, embedder: DeterministicHashEmbedder())
        let failingEngine = UIMockInferenceEngine { _, _, _ in
            throw MockInferenceFailure()
        }

        let model = TutorWorkspaceModel(memoryStore: store, ragPipeline: rag, engine: failingEngine)
        try await model.loadInitialState()

        do {
            _ = try await model.sendMessage("Trigger failure")
            Issue.record("Expected MockInferenceFailure")
        } catch {
            // Expected
        }
        #expect(model.isSending == false)
        #expect(model.errorMessage == "Synthetic inference failure")
        #expect(model.messages.isEmpty)
    }

    @Test("Partial-failure importStudyFiles indexes valid files, refreshes library, and reports failures")
    func partialFailureImportIndexesValidFilesAndReportsErrors() async throws {
        let db = try EndymionDatabase.inMemory()
        let store = MemoryStore(database: db)
        let rag = RAGPipeline(store: store, embedder: DeterministicHashEmbedder())
        let model = TutorWorkspaceModel(
            memoryStore: store,
            ragPipeline: rag,
            engine: UIMockInferenceEngine(responses: [])
        )
        try await model.loadInitialState()

        let sampleDir = Self.repositoryRootURL.appendingPathComponent("sample-library", isDirectory: true)
        let validFile = sampleDir.appendingPathComponent("os-virtual-memory.md")
        let missingFile = sampleDir.appendingPathComponent("does-not-exist.md")

        let tempUnsupported = FileManager.default.temporaryDirectory
            .appendingPathComponent("endymion-unsupported-\(UUID().uuidString).zip")
        try Data("not-a-doc".utf8).write(to: tempUnsupported)
        defer { try? FileManager.default.removeItem(at: tempUnsupported) }

        let imported = try await model.importStudyFiles(urls: [missingFile, validFile, tempUnsupported])
        #expect(imported.count == 1)
        #expect(model.studyDocuments.count == 1)
        #expect(model.errorMessage != nil)
        #expect(model.errorMessage?.contains("2 item(s)") == true)
    }

    @Test("availableModelPresets filters workstation models off 16 GB M4 Mac mini and enables all on 64 GB M1 Max")
    func hardwarePresetFilteringRespectsRAMBudget() throws {
        let db = try EndymionDatabase.inMemory()
        let store = MemoryStore(database: db)
        let rag = RAGPipeline(store: store, embedder: DeterministicHashEmbedder())

        let miniModel = TutorWorkspaceModel(
            memoryStore: store,
            ragPipeline: rag,
            engine: UIMockInferenceEngine(responses: []),
            hardwareProfile: HardwareProfile.detect(physicalMemoryBytes: 16 * (1 << 30))
        )
        #expect(miniModel.availableModelPresets == [.companionFast4B, .companionDeep9B])
        #expect(!miniModel.availableModelPresets.contains(.workstationMoE))
        #expect(!miniModel.availableModelPresets.contains(.workstationDeep27B))

        let workstationModel = TutorWorkspaceModel(
            memoryStore: store,
            ragPipeline: rag,
            engine: UIMockInferenceEngine(responses: []),
            hardwareProfile: HardwareProfile.detect(physicalMemoryBytes: 64 * (1 << 30))
        )
        #expect(workstationModel.availableModelPresets == ModelPreset.allCases)
    }

    @Test("MemoryPressureWatchdog recovery clears workspace memoryPressureLevel back to .normal without extra cache clears")
    func memoryPressureRecoveryResetsWorkspaceLevelToNormal() async throws {
        let db = try EndymionDatabase.inMemory()
        let store = MemoryStore(database: db)
        let rag = RAGPipeline(store: store, embedder: DeterministicHashEmbedder())
        let cacheClears = Mutex(0)
        let watchdog = MemoryPressureWatchdog(cacheClearer: {
            cacheClears.withLock { $0 += 1 }
        })

        let model = TutorWorkspaceModel(
            memoryStore: store,
            ragPipeline: rag,
            engine: UIMockInferenceEngine(responses: []),
            watchdog: watchdog
        )
        #expect(model.memoryPressureLevel == .normal)

        watchdog.simulatePressure(.warning)
        for _ in 0..<20 {
            if model.memoryPressureLevel == .warning { break }
            try await Task.sleep(for: .milliseconds(10))
        }
        #expect(model.memoryPressureLevel == .warning)
        #expect(cacheClears.withLock { $0 } == 1)

        watchdog.simulatePressure(.normal)
        for _ in 0..<20 {
            if model.memoryPressureLevel == .normal { break }
            try await Task.sleep(for: .milliseconds(10))
        }
        #expect(model.memoryPressureLevel == .normal)
        // Normal recovery must NOT invoke cacheClearer a second time
        #expect(cacheClears.withLock { $0 } == 1)

        await model.shutdown()
    }

    @Test("Toggling allowOnlineDocs mid-stream defers orchestrator rebuild until after turn persists, preserving Turn 1 history")
    func midStreamToggleOnlineDocsDefersRebuildAndPreservesTurnHistory() async throws {
        let db = try EndymionDatabase.inMemory()
        let store = MemoryStore(database: db)
        let rag = RAGPipeline(store: store, embedder: DeterministicHashEmbedder())

        let (enteredStream, enteredCont) = AsyncStream<Void>.makeStream()
        let engine = UIMockInferenceEngine(label: "defer-rebuild") { index, _, onChunk in
            if index == 0 {
                enteredCont.yield()
                try await Task.sleep(for: .milliseconds(80))
                onChunk?("Turn 1 answer")
                return InferenceTurnResponse(answerText: "Turn 1 answer")
            }
            onChunk?("Turn 2 answer")
            return InferenceTurnResponse(answerText: "Turn 2 answer")
        }

        let model = TutorWorkspaceModel(memoryStore: store, ragPipeline: rag, engine: engine)
        try await model.loadInitialState()
        _ = try await model.startNewSession(topicGoal: "Deferred Rebuild", conceptID: "deferred-rebuild")

        let turn1Task = Task { @MainActor in
            try await model.sendMessage("First turn before toggle")
        }
        for await _ in enteredStream {
            break
        }

        // Toggle Online Docs while Turn 1 is actively in flight!
        model.toggleOnlineDocs(true)
        #expect(model.allowOnlineDocs == true)

        let turn1Result = try await turn1Task.value
        #expect(turn1Result.answerText == "Turn 1 answer")

        // Turn 2 must have BOTH `fetch_latest_docs` enabled AND Turn 1 in `conversationHistory`!
        let turn2Result = try await model.sendMessage("Second turn after toggle")
        #expect(turn2Result.answerText == "Turn 2 answer")

        let recorded = await engine.recordedRequests()
        #expect(recorded.count == 2)
        #expect(!recorded[0].toolNames.contains("fetch_latest_docs"))
        #expect(recorded[1].toolNames.contains("fetch_latest_docs"))
        #expect(recorded[1].conversationHistory.count == 2)
        #expect(recorded[1].conversationHistory[0] == .user("First turn before toggle"))
        #expect(recorded[1].conversationHistory[1] == .assistant("Turn 1 answer"))
    }

    // MARK: - Milestone 7: Model Cache Status, Downloader & Local Checkpoints

    @Test("refreshModelCacheStatuses inspects isolated Hub cache and drives isActiveModelCached across presets")
    func refreshModelCacheStatusesAndActiveCachedFlag() async throws {
        let hubRoot = FileManager.default.temporaryDirectory
            .appendingPathComponent("endymion-ui-hub-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: hubRoot, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: hubRoot) }

        let snap4B = try populateFakeHFCache(
            hubRoot: hubRoot,
            repoID: ModelPreset.companionFast4B.modelID,
            weightBytes: 2_048
        )

        let db = try EndymionDatabase.inMemory()
        let store = MemoryStore(database: db)
        let rag = RAGPipeline(store: store, embedder: DeterministicHashEmbedder())
        let inspector = ModelCacheInspector(hubCacheDirectory: hubRoot)

        let model = TutorWorkspaceModel(
            memoryStore: store,
            ragPipeline: rag,
            engine: UIMockInferenceEngine(responses: []),
            hardwareProfile: HardwareProfile.detect(physicalMemoryBytes: 16 * (1 << 30)),
            initialModelPreset: .companionFast4B,
            modelCacheInspector: inspector
        )

        #expect(model.modelCacheStatuses[.companionFast4B] == .cached(directory: snap4B, sizeBytes: 2_176))
        #expect(model.modelCacheStatuses[.companionDeep9B] == .notCached)
        #expect(model.isActiveModelCached == true)

        // Switching to uncached 9B flips isActiveModelCached to false
        model.selectModelPreset(.companionDeep9B)
        #expect(model.isActiveModelCached == false)

        // Populating 9B on disk and calling refreshModelCacheStatuses flips it back to true
        let snap9B = try populateFakeHFCache(
            hubRoot: hubRoot,
            repoID: ModelPreset.companionDeep9B.modelID,
            weightBytes: 4_096
        )
        model.refreshModelCacheStatuses()
        #expect(model.modelCacheStatuses[.companionDeep9B] == .cached(directory: snap9B, sizeBytes: 4_224))
        #expect(model.isActiveModelCached == true)
    }

    @Test("downloadModel streams FIFO progress, completes cleanly, and refreshes modelCacheStatuses")
    func downloadModelProgressAndCompletion() async throws {
        let hubRoot = FileManager.default.temporaryDirectory
            .appendingPathComponent("endymion-ui-dl-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: hubRoot, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: hubRoot) }

        let (midReachedStream, midReachedCont) = AsyncStream<Void>.makeStream()
        let (resumeStream, resumeCont) = AsyncStream<Void>.makeStream()

        let mockDownloader = MockModelDownloadService { modelRef, onProgress in
            onProgress(0.25)
            onProgress(0.60)
            midReachedCont.yield()
            for await _ in resumeStream {
                break
            }
            let snapDir = try populateFakeHFCache(hubRoot: hubRoot, repoID: modelRef, weightBytes: 3_072)
            onProgress(1.0)
            return snapDir
        }

        let db = try EndymionDatabase.inMemory()
        let store = MemoryStore(database: db)
        let rag = RAGPipeline(store: store, embedder: DeterministicHashEmbedder())
        let model = TutorWorkspaceModel(
            memoryStore: store,
            ragPipeline: rag,
            engine: UIMockInferenceEngine(responses: []),
            hardwareProfile: HardwareProfile.detect(physicalMemoryBytes: 16 * (1 << 30)),
            initialModelPreset: .companionDeep9B,
            modelCacheInspector: ModelCacheInspector(hubCacheDirectory: hubRoot),
            modelDownloadService: mockDownloader
        )

        #expect(model.isActiveModelCached == false)

        let downloadTask = Task { @MainActor in
            await model.downloadModel(.companionDeep9B)
        }

        for await _ in midReachedStream {
            break
        }
        // Poll briefly until @MainActor FIFO progress consumer drains 0.60
        for _ in 0..<25 {
            if model.downloadProgress >= 0.60 { break }
            try await Task.sleep(for: .milliseconds(10))
        }
        #expect(model.downloadingPreset == .companionDeep9B)
        #expect(abs(model.downloadProgress - 0.60) < 1e-6)

        resumeCont.yield()
        await downloadTask.value

        #expect(model.downloadingPreset == nil)
        #expect(model.downloadProgress == 0.0)
        #expect(model.errorMessage == nil)
        #expect(model.isActiveModelCached == true)
        if case .cached(_, let bytes) = model.modelCacheStatuses[.companionDeep9B] {
            #expect(bytes == 3_200)
        } else {
            Issue.record("Expected companionDeep9B to be cached after download completion")
        }
    }

    @Test("cancelModelDownload stops in-flight download cleanly without setting errorMessage or leaking stale state")
    func downloadModelCancellation() async throws {
        let hubRoot = FileManager.default.temporaryDirectory
            .appendingPathComponent("endymion-ui-cancel-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: hubRoot, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: hubRoot) }

        let (enteredStream, enteredCont) = AsyncStream<Void>.makeStream()
        let wasCancelled = Mutex(false)

        let slowDownloader = MockModelDownloadService { _, onProgress in
            onProgress(0.30)
            enteredCont.yield()
            do {
                try await Task.sleep(for: .seconds(5))
            } catch is CancellationError {
                wasCancelled.withLock { $0 = true }
                throw CancellationError()
            }
            return hubRoot
        }

        let db = try EndymionDatabase.inMemory()
        let store = MemoryStore(database: db)
        let rag = RAGPipeline(store: store, embedder: DeterministicHashEmbedder())
        let model = TutorWorkspaceModel(
            memoryStore: store,
            ragPipeline: rag,
            engine: UIMockInferenceEngine(responses: []),
            modelCacheInspector: ModelCacheInspector(hubCacheDirectory: hubRoot),
            modelDownloadService: slowDownloader
        )

        let downloadTask = Task { @MainActor in
            await model.downloadModel(.companionFast4B)
        }
        for await _ in enteredStream {
            break
        }
        #expect(model.downloadingPreset == .companionFast4B)

        model.cancelModelDownload()
        #expect(model.downloadingPreset == nil)
        #expect(model.downloadProgress == 0.0)
        #expect(model.errorMessage == nil)

        await downloadTask.value
        #expect(wasCancelled.withLock { $0 } == true)
        #expect(model.downloadingPreset == nil)
        #expect(model.errorMessage == nil)
        #expect(model.modelCacheStatuses[.companionFast4B] == .notCached)
    }

    @Test("downloadModel surfaces non-cancellation errors cleanly without sticking downloadingPreset")
    func downloadModelFailureSurfacesError() async throws {
        struct SyntheticDownloadError: Error, LocalizedError {
            var errorDescription: String? { "Offline hub unreachable" }
        }

        let hubRoot = FileManager.default.temporaryDirectory
            .appendingPathComponent("endymion-ui-err-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: hubRoot, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: hubRoot) }

        let failingDownloader = MockModelDownloadService { _, _ in
            throw SyntheticDownloadError()
        }

        let db = try EndymionDatabase.inMemory()
        let store = MemoryStore(database: db)
        let rag = RAGPipeline(store: store, embedder: DeterministicHashEmbedder())
        let model = TutorWorkspaceModel(
            memoryStore: store,
            ragPipeline: rag,
            engine: UIMockInferenceEngine(responses: []),
            modelCacheInspector: ModelCacheInspector(hubCacheDirectory: hubRoot),
            modelDownloadService: failingDownloader
        )

        await model.downloadModel(.companionFast4B)

        #expect(model.downloadingPreset == nil)
        #expect(model.downloadProgress == 0.0)
        #expect(model.errorMessage?.contains("Offline hub unreachable") == true)
        #expect(model.modelCacheStatuses[.companionFast4B] == .notCached)
    }

    @Test("selectCustomLocalModel validates checkpoints, swaps/unloads engines preserving history, and clearCustomLocalModel reverts")
    func selectAndClearCustomLocalModelLifecycle() async throws {
        let tempRoot = FileManager.default.temporaryDirectory
            .appendingPathComponent("endymion-ui-custom-\(UUID().uuidString)", isDirectory: true)
        let hubRoot = tempRoot.appendingPathComponent("hub", isDirectory: true)
        let invalidDir = tempRoot.appendingPathComponent("incomplete-ckpt", isDirectory: true)
        let validDir = tempRoot.appendingPathComponent("endymion-qwen35-9b-fused-4bit", isDirectory: true)
        for dir in [hubRoot, invalidDir, validDir] {
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        }
        defer { try? FileManager.default.removeItem(at: tempRoot) }

        // Incomplete checkpoint: config.json without weights
        try Data("{}".utf8).write(to: invalidDir.appendingPathComponent("config.json"))

        // Valid fused local checkpoint
        try Data("{}".utf8).write(to: validDir.appendingPathComponent("config.json"))
        try Data(repeating: 0xAB, count: 4_096).write(to: validDir.appendingPathComponent("model.safetensors"))

        let presetEngine1 = UIMockInferenceEngine(
            label: "preset-initial",
            responses: [InferenceTurnResponse(answerText: "Turn 1 from preset")]
        )
        let presetEngine2 = UIMockInferenceEngine(
            label: "preset-reverted",
            responses: [InferenceTurnResponse(answerText: "Turn 3 back on preset")]
        )
        let customEngine = UIMockInferenceEngine(
            label: "custom-fused",
            responses: [InferenceTurnResponse(answerText: "Turn 2 from local fused checkpoint")]
        )

        let presetBuildCount = Mutex(0)
        let recordedCustomRefs = Mutex<[String]>([])

        let db = try EndymionDatabase.inMemory()
        let store = MemoryStore(database: db)
        let rag = RAGPipeline(store: store, embedder: DeterministicHashEmbedder())

        let model = TutorWorkspaceModel(
            memoryStore: store,
            ragPipeline: rag,
            engineFactory: { _, _ in
                let count = presetBuildCount.withLock { c -> Int in
                    c += 1
                    return c
                }
                return count == 1 ? presetEngine1 : presetEngine2
            },
            customModelEngineFactory: { ref, _ in
                recordedCustomRefs.withLock { $0.append(ref) }
                return customEngine
            },
            hardwareProfile: HardwareProfile.detect(physicalMemoryBytes: 16 * (1 << 30)),
            initialModelPreset: .companionFast4B,
            modelCacheInspector: ModelCacheInspector(hubCacheDirectory: hubRoot)
        )
        try await model.loadInitialState()

        // 1. Invalid checkpoints (missing dir & missing .safetensors) are rejected cleanly
        let missingURL = tempRoot.appendingPathComponent("missing-dir", isDirectory: true)
        #expect(throws: TutorWorkspaceError.self) {
            try model.selectCustomLocalModel(at: missingURL)
        }
        #expect(throws: TutorWorkspaceError.self) {
            try model.selectCustomLocalModel(at: invalidDir)
        }
        #expect(model.customLocalModelPath == nil)
        #expect(model.activeModelReference == ModelPreset.companionFast4B.modelID)

        // 2. Start session and send Turn 1 on preset engine
        _ = try await model.startNewSession(topicGoal: "B+ Trees", conceptID: "bplus-trees")
        let turn1 = try await model.sendMessage("Why do databases use B+ trees instead of binary trees?")
        #expect(turn1.answerText == "Turn 1 from preset")

        // 3. Select valid custom local checkpoint
        try model.selectCustomLocalModel(at: validDir)
        #expect(model.customLocalModelPath == validDir.standardizedFileURL.path)
        #expect(model.activeModelReference == validDir.standardizedFileURL.path)
        #expect(model.isActiveModelCached == true)
        #expect(model.customLocalModelStatus == .cached(directory: validDir.standardizedFileURL, sizeBytes: 4_098))
        #expect(recordedCustomRefs.withLock { $0 } == [validDir.standardizedFileURL.path])

        // Previous preset engine must unload cleanly
        for _ in 0..<20 {
            if await presetEngine1.recordedUnloadCount() > 0 { break }
            try await Task.sleep(for: .milliseconds(10))
        }
        #expect(await presetEngine1.recordedUnloadCount() == 1)

        // 4. Turn 2 runs on custom fused engine WITH Turn 1 history preserved
        let turn2 = try await model.sendMessage("How does leaf-node linking speed up range scans?")
        #expect(turn2.answerText == "Turn 2 from local fused checkpoint")
        let customRequests = await customEngine.recordedRequests()
        #expect(customRequests.count == 1)
        #expect(customRequests[0].conversationHistory.count == 2)
        #expect(customRequests[0].conversationHistory[0] == .user("Why do databases use B+ trees instead of binary trees?"))
        #expect(customRequests[0].conversationHistory[1] == .assistant("Turn 1 from preset"))

        // 5. clearCustomLocalModel reverts to preset, unloads custom engine, and preserves Turn 1 + Turn 2 history
        await model.clearCustomLocalModel()
        #expect(model.customLocalModelPath == nil)
        #expect(model.customLocalModelStatus == nil)
        #expect(model.activeModelReference == ModelPreset.companionFast4B.modelID)
        #expect(await customEngine.recordedUnloadCount() == 1)

        let turn3 = try await model.sendMessage("Now test me with a node-split scenario.")
        #expect(turn3.answerText == "Turn 3 back on preset")
        let revertedRequests = await presetEngine2.recordedRequests()
        #expect(revertedRequests.count == 1)
        #expect(revertedRequests[0].conversationHistory.count == 4)
    }

    @Test("selectCustomLocalModel mid-stream defers engine swap and rebuild until Turn 1 completes, preserving history")
    func midStreamSelectCustomLocalModelDefersSwapAndPreservesHistory() async throws {
        let tempRoot = FileManager.default.temporaryDirectory
            .appendingPathComponent("endymion-ui-defer-local-\(UUID().uuidString)", isDirectory: true)
        let validDir = tempRoot.appendingPathComponent("fused-ckpt", isDirectory: true)
        try FileManager.default.createDirectory(at: validDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempRoot) }

        try Data("{}".utf8).write(to: validDir.appendingPathComponent("config.json"))
        try Data(repeating: 0x33, count: 1_024).write(to: validDir.appendingPathComponent("model.safetensors"))

        let (enteredStream, enteredCont) = AsyncStream<Void>.makeStream()
        let presetEngine = UIMockInferenceEngine(label: "preset-slow") { _, _, onChunk in
            enteredCont.yield()
            try await Task.sleep(for: .milliseconds(80))
            onChunk?("Turn 1 finished on preset")
            return InferenceTurnResponse(answerText: "Turn 1 finished on preset")
        }
        let customEngine = UIMockInferenceEngine(
            label: "custom-deferred",
            responses: [InferenceTurnResponse(answerText: "Turn 2 on deferred custom checkpoint")]
        )

        let db = try EndymionDatabase.inMemory()
        let store = MemoryStore(database: db)
        let rag = RAGPipeline(store: store, embedder: DeterministicHashEmbedder())
        let model = TutorWorkspaceModel(
            memoryStore: store,
            ragPipeline: rag,
            engineFactory: { _, _ in presetEngine },
            customModelEngineFactory: { _, _ in customEngine },
            modelCacheInspector: ModelCacheInspector(hubCacheDirectory: tempRoot.appendingPathComponent("hub"))
        )
        try await model.loadInitialState()
        _ = try await model.startNewSession(topicGoal: "Deferred Local Checkpoint", conceptID: "defer-local")

        let turn1Task = Task { @MainActor in
            try await model.sendMessage("Turn 1 before local checkpoint switch")
        }
        for await _ in enteredStream {
            break
        }

        // Select valid local checkpoint WHILE Turn 1 is actively streaming
        try model.selectCustomLocalModel(at: validDir)
        #expect(model.customLocalModelPath == validDir.standardizedFileURL.path)

        let turn1 = try await turn1Task.value
        #expect(turn1.answerText == "Turn 1 finished on preset")

        // Preset engine unloads once Turn 1 completes
        for _ in 0..<20 {
            if await presetEngine.recordedUnloadCount() > 0 { break }
            try await Task.sleep(for: .milliseconds(10))
        }
        #expect(await presetEngine.recordedUnloadCount() == 1)

        // Turn 2 executes on the deferred custom local checkpoint with Turn 1 preserved in history
        let turn2 = try await model.sendMessage("Turn 2 after local checkpoint switch")
        #expect(turn2.answerText == "Turn 2 on deferred custom checkpoint")

        let customRequests = await customEngine.recordedRequests()
        #expect(customRequests.count == 1)
        #expect(customRequests[0].conversationHistory.count == 2)
        #expect(customRequests[0].conversationHistory[0] == .user("Turn 1 before local checkpoint switch"))
        #expect(customRequests[0].conversationHistory[1] == .assistant("Turn 1 finished on preset"))
    }

    @Test("shutdown cancels active model download cleanly and unloads resident engine")
    func shutdownCancelsActiveModelDownload() async throws {
        let hubRoot = FileManager.default.temporaryDirectory
            .appendingPathComponent("endymion-ui-shutdown-dl-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: hubRoot, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: hubRoot) }

        let (enteredStream, enteredCont) = AsyncStream<Void>.makeStream()
        let downloadCancelled = Mutex(false)

        let hangingDownloader = MockModelDownloadService { _, onProgress in
            onProgress(0.15)
            enteredCont.yield()
            do {
                try await Task.sleep(for: .seconds(5))
            } catch is CancellationError {
                downloadCancelled.withLock { $0 = true }
                throw CancellationError()
            }
            return hubRoot
        }

        let engine = UIMockInferenceEngine(responses: [])
        let db = try EndymionDatabase.inMemory()
        let store = MemoryStore(database: db)
        let rag = RAGPipeline(store: store, embedder: DeterministicHashEmbedder())
        let model = TutorWorkspaceModel(
            memoryStore: store,
            ragPipeline: rag,
            engine: engine,
            modelCacheInspector: ModelCacheInspector(hubCacheDirectory: hubRoot),
            modelDownloadService: hangingDownloader
        )

        let downloadTask = Task { @MainActor in
            await model.downloadModel(.companionFast4B)
        }
        for await _ in enteredStream {
            break
        }
        #expect(model.downloadingPreset == .companionFast4B)

        await model.shutdown()
        await downloadTask.value

        #expect(model.downloadingPreset == nil)
        #expect(model.downloadProgress == 0.0)
        #expect(model.errorMessage == nil)
        #expect(downloadCancelled.withLock { $0 } == true)
        #expect(await engine.recordedUnloadCount() == 1)
    }

    @Test("Rapid double-tap downloadModel is ignored, preset switch awaits prior cancellation without overlap, and cancel sets statusMessage")
    func downloadModelDoubleTapSwitchAndCancellationStatus() async throws {
        let hubRoot = FileManager.default.temporaryDirectory
            .appendingPathComponent("endymion-ui-doubletap-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: hubRoot, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: hubRoot) }

        actor UncancellableGate {
            private var opened = false
            private var waiters: [CheckedContinuation<Void, Never>] = []

            func wait() async {
                if opened { return }
                await withCheckedContinuation { continuation in
                    waiters.append(continuation)
                }
            }

            func open() {
                opened = true
                let pending = waiters
                waiters.removeAll()
                for waiter in pending {
                    waiter.resume()
                }
            }
        }

        let (firstEnteredStream, firstEnteredCont) = AsyncStream<Void>.makeStream()
        let cleanupGate = UncancellableGate()
        let invocationCount = Mutex(0)
        let activeDownloads = Mutex(0)
        let maxConcurrentDownloads = Mutex(0)
        let events = Mutex<[String]>([])

        let downloader = MockModelDownloadService { modelRef, onProgress in
            let count = invocationCount.withLock { c -> Int in
                c += 1
                return c
            }
            let current = activeDownloads.withLock { c -> Int in
                c += 1
                return c
            }
            maxConcurrentDownloads.withLock { $0 = max($0, current) }
            events.withLock { $0.append("start:\(modelRef)") }
            defer {
                activeDownloads.withLock { $0 -= 1 }
                events.withLock { $0.append("end:\(modelRef)") }
            }

            onProgress(0.2)
            if count == 1 {
                firstEnteredCont.yield()
                // Hold cancellation cleanup until test proves second download waits for task 1 exit
                do {
                    try await Task.sleep(for: .seconds(5))
                } catch is CancellationError {
                    await cleanupGate.wait()
                    throw CancellationError()
                }
            }

            let snapDir = try populateFakeHFCache(hubRoot: hubRoot, repoID: modelRef, weightBytes: 1_024)
            onProgress(1.0)
            return snapDir
        }

        let db = try EndymionDatabase.inMemory()
        let store = MemoryStore(database: db)
        let rag = RAGPipeline(store: store, embedder: DeterministicHashEmbedder())
        let model = TutorWorkspaceModel(
            memoryStore: store,
            ragPipeline: rag,
            engine: UIMockInferenceEngine(responses: []),
            modelCacheInspector: ModelCacheInspector(hubCacheDirectory: hubRoot),
            modelDownloadService: downloader
        )

        // 1. Start downloading 4B
        let firstTask = Task { @MainActor in
            await model.downloadModel(.companionFast4B)
        }
        for await _ in firstEnteredStream {
            break
        }
        #expect(model.downloadingPreset == .companionFast4B)

        // 2. Rapid double-tap on SAME preset must return immediately without cancelling or calling service again
        await model.downloadModel(.companionFast4B)
        #expect(invocationCount.withLock { $0 } == 1)
        #expect(model.downloadingPreset == .companionFast4B)

        // 3. Switching to 9B cancels 4B and WAITS for 4B cleanup before starting 9B (zero concurrent overlap!)
        let secondTask = Task { @MainActor in
            await model.downloadModel(.companionDeep9B)
        }
        try await Task.sleep(for: .milliseconds(40))
        // 9B must still be waiting for 4B to exit before invoking service a second time
        #expect(invocationCount.withLock { $0 } == 1)
        #expect(model.downloadingPreset == .companionDeep9B)

        await cleanupGate.open()
        await firstTask.value
        await secondTask.value

        #expect(invocationCount.withLock { $0 } == 2)
        #expect(maxConcurrentDownloads.withLock { $0 } == 1)
        #expect(events.withLock { $0 } == [
            "start:\(ModelPreset.companionFast4B.modelID)",
            "end:\(ModelPreset.companionFast4B.modelID)",
            "start:\(ModelPreset.companionDeep9B.modelID)",
            "end:\(ModelPreset.companionDeep9B.modelID)"
        ])
        #expect(model.modelCacheStatuses[.companionDeep9B]?.isCached == true)
        #expect(model.downloadingPreset == nil)

        // 4. Explicit cancelModelDownload sets statusMessage feedback immediately
        let (thirdEnteredStream, thirdEnteredCont) = AsyncStream<Void>.makeStream()
        let cancellableDownloader = MockModelDownloadService { _, _ in
            thirdEnteredCont.yield()
            try await Task.sleep(for: .seconds(5))
            return hubRoot
        }
        let cancelModel = TutorWorkspaceModel(
            memoryStore: store,
            ragPipeline: rag,
            engine: UIMockInferenceEngine(responses: []),
            modelCacheInspector: ModelCacheInspector(hubCacheDirectory: hubRoot),
            modelDownloadService: cancellableDownloader
        )
        let thirdTask = Task { @MainActor in
            await cancelModel.downloadModel(.companionFast4B)
        }
        for await _ in thirdEnteredStream {
            break
        }
        cancelModel.cancelModelDownload()
        #expect(cancelModel.statusMessage == "Cancelled download for Fast 4B.")
        await thirdTask.value
    }

    @Test("selectCustomLocalModel mid-stream handles empty-goal startNewSession error and flushes queued swap on valid startNewSession")
    func midStreamSelectCustomLocalModelWithStartNewSessionPaths() async throws {
        let tempRoot = FileManager.default.temporaryDirectory
            .appendingPathComponent("endymion-ui-midstream-newsession-\(UUID().uuidString)", isDirectory: true)
        let validDir = tempRoot.appendingPathComponent("fused-ckpt", isDirectory: true)
        try FileManager.default.createDirectory(at: validDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempRoot) }

        try Data("{}".utf8).write(to: validDir.appendingPathComponent("config.json"))
        try Data(repeating: 0x44, count: 1_024).write(to: validDir.appendingPathComponent("model.safetensors"))

        // Case A: Empty topicGoal throws WITHOUT cancelling Turn 1 or losing queued local checkpoint swap
        do {
            let (enteredStream, enteredCont) = AsyncStream<Void>.makeStream()
            let presetEngine = UIMockInferenceEngine(label: "preset-a") { _, _, onChunk in
                enteredCont.yield()
                try await Task.sleep(for: .milliseconds(80))
                onChunk?("Turn 1 completed")
                return InferenceTurnResponse(answerText: "Turn 1 completed")
            }
            let customEngine = UIMockInferenceEngine(
                label: "custom-a",
                responses: [InferenceTurnResponse(answerText: "Turn 2 on custom after failed newSession")]
            )

            let db = try EndymionDatabase.inMemory()
            let store = MemoryStore(database: db)
            let rag = RAGPipeline(store: store, embedder: DeterministicHashEmbedder())
            let model = TutorWorkspaceModel(
                memoryStore: store,
                ragPipeline: rag,
                engineFactory: { _, _ in presetEngine },
                customModelEngineFactory: { _, _ in customEngine },
                modelCacheInspector: ModelCacheInspector(hubCacheDirectory: tempRoot.appendingPathComponent("hub-a"))
            )
            try await model.loadInitialState()
            _ = try await model.startNewSession(topicGoal: "Initial Topic", conceptID: "init-topic")

            let turn1Task = Task { @MainActor in
                try await model.sendMessage("Turn 1 prompt")
            }
            for await _ in enteredStream {
                break
            }

            try model.selectCustomLocalModel(at: validDir)

            // Empty topicGoal must throw BEFORE cancelling active send!
            await #expect(throws: TutorWorkspaceError.emptyTopicGoal) {
                _ = try await model.startNewSession(topicGoal: "   ")
            }
            #expect(model.isSending == true)

            let turn1 = try await turn1Task.value
            #expect(turn1.answerText == "Turn 1 completed")

            let turn2 = try await model.sendMessage("Turn 2 prompt")
            #expect(turn2.answerText == "Turn 2 on custom after failed newSession")
            #expect(await customEngine.recordedRequests().count == 1)
        }

        // Case B: Valid startNewSession mid-stream cancels Turn 1 AND flushes queued local checkpoint swap immediately
        do {
            let (enteredStream, enteredCont) = AsyncStream<Void>.makeStream()
            let presetEngine = UIMockInferenceEngine(label: "preset-b") { _, _, _ in
                enteredCont.yield()
                try await Task.sleep(for: .seconds(5))
                return InferenceTurnResponse(answerText: "Should be cancelled")
            }
            let customEngine = UIMockInferenceEngine(
                label: "custom-b",
                responses: [InferenceTurnResponse(answerText: "Fresh session on flushed custom checkpoint")]
            )

            let db = try EndymionDatabase.inMemory()
            let store = MemoryStore(database: db)
            let rag = RAGPipeline(store: store, embedder: DeterministicHashEmbedder())
            let model = TutorWorkspaceModel(
                memoryStore: store,
                ragPipeline: rag,
                engineFactory: { _, _ in presetEngine },
                customModelEngineFactory: { _, _ in customEngine },
                modelCacheInspector: ModelCacheInspector(hubCacheDirectory: tempRoot.appendingPathComponent("hub-b"))
            )
            try await model.loadInitialState()
            _ = try await model.startNewSession(topicGoal: "Old Topic", conceptID: "old-topic")

            let turn1Task = Task { @MainActor in
                try await model.sendMessage("Slow turn 1")
            }
            for await _ in enteredStream {
                break
            }

            try model.selectCustomLocalModel(at: validDir)
            let freshSession = try await model.startNewSession(topicGoal: "Fresh Topic", conceptID: "fresh-topic")
            #expect(freshSession.modelID == validDir.standardizedFileURL.path)

            do {
                _ = try await turn1Task.value
                Issue.record("Expected Turn 1 to be cancelled by valid startNewSession")
            } catch is CancellationError {
                // Expected
            }

            for _ in 0..<20 {
                if await presetEngine.recordedUnloadCount() > 0 { break }
                try await Task.sleep(for: .milliseconds(10))
            }
            #expect(await presetEngine.recordedUnloadCount() == 1)

            // New session must route directly to customEngine (not stuck on presetEngine!)
            let freshTurn = try await model.sendMessage("Teach me fresh topic")
            #expect(freshTurn.answerText == "Fresh session on flushed custom checkpoint")
            #expect(await customEngine.recordedRequests().count == 1)
        }
    }

    @Test("clearCustomLocalModel applies state before awaiting unload so concurrent selectModelPreset is never clobbered")
    func clearCustomLocalModelReentrancyPreservesNewerSelection() async throws {
        let tempRoot = FileManager.default.temporaryDirectory
            .appendingPathComponent("endymion-ui-clear-reentrant-\(UUID().uuidString)", isDirectory: true)
        let validDir = tempRoot.appendingPathComponent("fused-reentrant", isDirectory: true)
        try FileManager.default.createDirectory(at: validDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempRoot) }

        try Data("{}".utf8).write(to: validDir.appendingPathComponent("config.json"))
        try Data(repeating: 0x55, count: 1_024).write(to: validDir.appendingPathComponent("model.safetensors"))

        let (unloadEnteredStream, unloadEnteredCont) = AsyncStream<Void>.makeStream()
        let (resumeUnloadStream, resumeUnloadCont) = AsyncStream<Void>.makeStream()

        let engine4B = UIMockInferenceEngine(
            label: "4B",
            responses: [InferenceTurnResponse(answerText: "From 4B")]
        )
        let engine9B = UIMockInferenceEngine(
            label: "9B",
            responses: [InferenceTurnResponse(answerText: "From 9B after concurrent switch")]
        )
        let customEngine = UIMockInferenceEngine(
            label: "custom-slow-unload",
            responses: [],
            onUnload: {
                unloadEnteredCont.yield()
                for await _ in resumeUnloadStream {
                    break
                }
            }
        )

        let db = try EndymionDatabase.inMemory()
        let store = MemoryStore(database: db)
        let rag = RAGPipeline(store: store, embedder: DeterministicHashEmbedder())
        let model = TutorWorkspaceModel(
            memoryStore: store,
            ragPipeline: rag,
            engineFactory: { preset, _ in
                preset == .companionDeep9B ? engine9B : engine4B
            },
            customModelEngineFactory: { _, _ in customEngine },
            hardwareProfile: HardwareProfile.detect(physicalMemoryBytes: 16 * (1 << 30)),
            initialModelPreset: .companionFast4B,
            modelCacheInspector: ModelCacheInspector(hubCacheDirectory: tempRoot.appendingPathComponent("hub"))
        )
        try await model.loadInitialState()
        _ = try await model.startNewSession(topicGoal: "Reentrancy Test", conceptID: "reentrancy-test")

        try model.selectCustomLocalModel(at: validDir)
        #expect(model.customLocalModelPath == validDir.standardizedFileURL.path)

        let clearTask = Task { @MainActor in
            await model.clearCustomLocalModel()
        }
        for await _ in unloadEnteredStream {
            break
        }

        // While clearCustomLocalModel is suspended in `await customEngine.unload()`,
        // user selects Deep 9B!
        model.selectModelPreset(.companionDeep9B)
        #expect(model.selectedModelPreset == .companionDeep9B)
        #expect(model.activeSession?.modelID == ModelPreset.companionDeep9B.modelID)

        // Allow customEngine.unload() to complete; clearCustomLocalModel MUST NOT clobber Deep 9B!
        resumeUnloadCont.yield()
        await clearTask.value

        #expect(model.selectedModelPreset == .companionDeep9B)
        #expect(model.customLocalModelPath == nil)
        #expect(model.activeSession?.modelID == ModelPreset.companionDeep9B.modelID)

        let turn = try await model.sendMessage("Verify active engine is still Deep 9B")
        #expect(turn.answerText == "From 9B after concurrent switch")
        #expect(await engine9B.recordedRequests().count == 1)
    }
}
