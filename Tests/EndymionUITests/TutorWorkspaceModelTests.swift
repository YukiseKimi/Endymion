import EndymionCore
import EndymionInference
import EndymionMemory
import EndymionPedagogy
import EndymionRAG
import EndymionTools
import EndymionUI
import Foundation
import Testing

// MARK: - Headless Mock Inference Engine for UI Model Tests

private actor UIMockInferenceEngine: InferenceEngine {
    let label: String
    private let responses: [InferenceTurnResponse]
    private var callIndex = 0
    private var requests: [InferenceTurnRequest] = []

    init(label: String = "default", responses: [InferenceTurnResponse]) {
        self.label = label
        self.responses = responses
    }

    func generateTurn(
        _ request: InferenceTurnRequest,
        onChunk: (@Sendable (String) -> Void)?,
        onReasoning: (@Sendable (String) -> Void)?
    ) async throws -> InferenceTurnResponse {
        let index = callIndex
        callIndex += 1
        requests.append(request)

        let response = index < responses.count
            ? responses[index]
            : InferenceTurnResponse(answerText: "[\(label)] Fallback reply?")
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

private actor PresetTracker {
    private var presets: [ModelPreset] = []

    func record(_ preset: ModelPreset) {
        presets.append(preset)
    }

    func all() -> [ModelPreset] {
        presets
    }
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
}
