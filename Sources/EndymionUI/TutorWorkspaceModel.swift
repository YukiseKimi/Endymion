import EndymionCore
import EndymionInference
import EndymionMemory
import EndymionPedagogy
import EndymionRAG
import EndymionTools
import Foundation
import Observation
import Synchronization

/// Typed UI workspace errors surfaced by ``TutorWorkspaceModel``.
public enum TutorWorkspaceError: Error, LocalizedError, Sendable, Equatable {
    case emptyMessage
    case emptyTopicGoal
    case turnAlreadyInFlight
    case invalidLocalModelCheckpoint(String)

    public var errorDescription: String? {
        switch self {
        case .emptyMessage:
            return "Message cannot be empty."
        case .emptyTopicGoal:
            return "Topic goal cannot be empty."
        case .turnAlreadyInFlight:
            return "Wait for the current tutor response to finish before sending another message."
        case .invalidLocalModelCheckpoint(let detail):
            return detail
        }
    }
}

/// Single `@MainActor @Observable` source of truth driving Endymion's native macOS 3-column SwiftUI workspace.
///
/// Fully decoupled from SwiftUI views and Metal weights via injectable `InferenceEngine`, `MemoryStore`,
/// and `RAGPipeline` dependencies so headless `swift test` can verify every user workflow deterministically.
@MainActor
@Observable
public final class TutorWorkspaceModel {
    public typealias EngineFactory = @Sendable (ModelPreset, HardwareProfile) -> any InferenceEngine
    public typealias ModelReferenceEngineFactory = @Sendable (String, HardwareProfile) -> any InferenceEngine
    public typealias WebDocsFetcherFactory = @Sendable (Bool) -> WebDocsFetcher

    private enum StreamDelta: Sendable {
        case chunk(String)
        case reasoning(String)
    }

    // MARK: - Dependencies (Non-Observed)

    @ObservationIgnored public let memoryStore: MemoryStore
    @ObservationIgnored public let ragPipeline: RAGPipeline
    @ObservationIgnored public let codeVerifier: CodeSnippetVerifier
    @ObservationIgnored public let hardwareProfile: HardwareProfile
    @ObservationIgnored public let watchdog: MemoryPressureWatchdog?
    @ObservationIgnored public let modelCacheInspector: ModelCacheInspector
    @ObservationIgnored public let modelDownloadService: any ModelDownloadService
    @ObservationIgnored private let engineFactory: EngineFactory
    @ObservationIgnored private let customModelEngineFactory: ModelReferenceEngineFactory
    @ObservationIgnored private let webDocsFetcherFactory: WebDocsFetcherFactory
    @ObservationIgnored private let watchdogObserverID = UUID()

    @ObservationIgnored private var activeEngine: any InferenceEngine
    @ObservationIgnored private var activeWebDocsFetcher: WebDocsFetcher
    @ObservationIgnored private var activeOrchestrator: TutorOrchestrator?
    @ObservationIgnored private var activeConceptID: String = "general-concept"
    @ObservationIgnored private var activeSendTask: Task<TutorTurnResult, Error>?
    @ObservationIgnored private var sendGeneration: UInt64 = 0
    @ObservationIgnored private var pendingOrchestratorRebuild: Bool = false
    @ObservationIgnored private var pendingCustomModelSwapPath: String?
    @ObservationIgnored private var activeDownloadTask: Task<URL, Error>?
    @ObservationIgnored private var downloadGeneration: UInt64 = 0
    @ObservationIgnored private let activeSecurityScopedModelURL = Mutex<URL?>(nil)

    // MARK: - Observable Workspace State

    public private(set) var learnerProfile: LearnerProfile
    public private(set) var concepts: [ConceptNode] = []
    public private(set) var dueReviews: [DueReviewItem] = []
    public private(set) var studyDocuments: [StudyDocument] = []

    /// Offline Mode by default (`false`). Enabling allows `fetch_latest_docs` with SSRF protection.
    public private(set) var allowOnlineDocs: Bool = false

    /// Working-memory chunk budget persisted directly to `LearnerProfile`.
    public private(set) var cognitiveBudget: EndymionMemory.CognitiveBudget

    /// Active Qwen 3.5 model preset (e.g., Fast 4B vs. Deep 9B on M4 Mac mini 16 GB).
    public private(set) var selectedModelPreset: ModelPreset

    /// Offline Hugging Face disk cache status for each preset.
    public private(set) var modelCacheStatuses: [ModelPreset: ModelCacheStatus] = [:]

    /// Optional local fused or quantized MLX checkpoint directory path overriding `selectedModelPreset`.
    public private(set) var customLocalModelPath: String? = nil

    /// Disk validation status for `customLocalModelPath`, if set.
    public private(set) var customLocalModelStatus: ModelCacheStatus? = nil

    /// Preset currently being downloaded via `modelDownloadService`, if any.
    public private(set) var downloadingPreset: ModelPreset? = nil

    /// Download completion fraction in `[0.0, 1.0]` for `downloadingPreset`.
    public private(set) var downloadProgress: Double = 0.0

    public private(set) var activeSession: TutorSession?
    public private(set) var messages: [TutorMessage] = []
    public private(set) var activePhase: PedagogicalPhase = .diagnosePrior

    /// Optional 1–3 learner confidence rating submitted on check-in and review turns.
    public var selectedConfidence: Int? = nil

    /// Dual-coding visual artifacts emitted during the active session.
    public private(set) var canvasArtifacts: [VisualArtifact] = []
    /// Stable-identity entries backing the right-hand Dual-Coding Canvas tabs.
    public private(set) var canvasEntries: [CanvasArtifactEntry] = []
    /// Currently focused artifact entry ID in the Dual-Coding Canvas.
    public var selectedArtifactID: String? = nil

    public private(set) var isSending: Bool = false
    public private(set) var streamingAnswerText: String = ""
    public private(set) var streamingReasoningText: String = ""
    public private(set) var memoryPressureLevel: MemoryPressureLevel = .normal
    public private(set) var persistenceWarning: String? = nil
    public private(set) var statusMessage: String? = nil
    public private(set) var errorMessage: String? = nil

    // MARK: - Direct SwiftUI Bindings (Zero Mirrored @State Loops)

    /// Direct `@Bindable` projection for the Offline / Online Docs sidebar toggle.
    public var onlineDocsBindingValue: Bool {
        get { allowOnlineDocs }
        set { toggleOnlineDocs(newValue) }
    }

    /// Direct `@Bindable` projection for the Short / Deep Focus cognitive load picker.
    public var cognitiveBudgetBindingValue: EndymionMemory.CognitiveBudget {
        get { cognitiveBudget }
        set {
            do {
                try setCognitiveBudget(newValue)
            } catch {
                errorMessage = error.localizedDescription
            }
        }
    }

    /// Direct `@Bindable` projection for the hardware-filtered Model Preset picker.
    public var modelPresetBindingValue: ModelPreset {
        get { selectedModelPreset }
        set { selectModelPreset(newValue) }
    }

    // MARK: - Computed Helpers

    /// Model presets that fit within the current Mac's physical unified memory budget.
    public var availableModelPresets: [ModelPreset] {
        let fitting = ModelPreset.allCases.filter { $0.fitsHardware(hardwareProfile) }
        return fitting.isEmpty ? [.companionFast4B] : fitting
    }

    /// Current effective `DocsPolicy` enforced by the active `WebDocsFetcher`.
    public var currentDocsPolicy: DocsPolicy {
        activeWebDocsFetcher.policy
    }

    /// Active model reference: local checkpoint path when configured, otherwise `selectedModelPreset.modelID`.
    public var activeModelReference: String {
        customLocalModelPath ?? selectedModelPreset.modelID
    }

    /// Model identifier corresponding to the active model (custom local path or selected preset).
    public var activeModelID: String {
        activeModelReference
    }

    /// Whether the currently active model (custom local checkpoint or selected preset) is ready on disk.
    public var isActiveModelCached: Bool {
        activeModelCacheStatus.isCached
    }

    /// Offline disk cache status for the currently active model reference.
    public var activeModelCacheStatus: ModelCacheStatus {
        if customLocalModelPath != nil {
            return customLocalModelStatus ?? .notCached
        }
        return modelCacheStatuses[selectedModelPreset] ?? .notCached
    }

    /// Shows the 1–3 confidence picker whenever the learner is answering a retrieval check,
    /// warm-up recall, hint prompt, misconception repair, or transfer challenge.
    public var shouldShowConfidencePicker: Bool {
        switch activePhase {
        case .warmUpReview, .activeCheck, .hintLadder, .repairMisconception, .transferChallenge:
            return true
        case .diagnosePrior, .intuitionAndAnchor, .concreteTrace, .formalizeAndName, .consolidate:
            return false
        }
    }

    /// Currently selected Dual-Coding Canvas entry, falling back to the most recent emitted artifact.
    public var selectedCanvasEntry: CanvasArtifactEntry? {
        if let selectedArtifactID,
           let matched = canvasEntries.first(where: { $0.id == selectedArtifactID })
        {
            return matched
        }
        return canvasEntries.last
    }

    // MARK: - Initializers

    /// Primary initializer supporting dynamic model-preset switching via `engineFactory`.
    public init(
        memoryStore: MemoryStore,
        ragPipeline: RAGPipeline,
        engineFactory: @escaping EngineFactory,
        customModelEngineFactory: ModelReferenceEngineFactory? = nil,
        codeVerifier: CodeSnippetVerifier = CodeSnippetVerifier(),
        webDocsFetcherFactory: WebDocsFetcherFactory? = nil,
        hardwareProfile: HardwareProfile = .detect(),
        watchdog: MemoryPressureWatchdog? = nil,
        initialModelPreset: ModelPreset? = nil,
        allowOnlineDocs: Bool = false,
        persistenceWarning: String? = nil,
        modelCacheInspector: ModelCacheInspector = .init(),
        modelDownloadService: any ModelDownloadService = MLXModelDownloadService()
    ) {
        let resolvedPreset = initialModelPreset ?? ModelPreset.recommended(for: hardwareProfile)
        let resolvedFetcherFactory: WebDocsFetcherFactory = webDocsFetcherFactory ?? { allowOnline in
            WebDocsFetcher(policy: DocsPolicy(allowOnlineDocs: allowOnline))
        }
        let resolvedCustomFactory: ModelReferenceEngineFactory = customModelEngineFactory ?? { modelRef, profile in
            let engine = Qwen35Engine(
                modelID: modelRef,
                hardwareProfile: profile,
                watchdog: watchdog
            )
            if watchdog != nil {
                Task {
                    await engine.attachMemoryPressureWatchdog()
                }
            }
            return engine
        }
        let initialProfile = (try? memoryStore.fetchOrCreateDefaultProfile()) ?? LearnerProfile()

        self.memoryStore = memoryStore
        self.ragPipeline = ragPipeline
        self.codeVerifier = codeVerifier
        self.hardwareProfile = hardwareProfile
        self.watchdog = watchdog
        self.modelCacheInspector = modelCacheInspector
        self.modelDownloadService = modelDownloadService
        self.engineFactory = engineFactory
        self.customModelEngineFactory = resolvedCustomFactory
        self.webDocsFetcherFactory = resolvedFetcherFactory
        self.selectedModelPreset = resolvedPreset
        self.allowOnlineDocs = allowOnlineDocs
        self.persistenceWarning = persistenceWarning
        self.activeEngine = engineFactory(resolvedPreset, hardwareProfile)
        self.activeWebDocsFetcher = resolvedFetcherFactory(allowOnlineDocs)
        self.learnerProfile = initialProfile
        self.cognitiveBudget = initialProfile.cognitiveBudget

        if let watchdog {
            self.memoryPressureLevel = watchdog.currentLevel
            watchdog.addObserver(id: watchdogObserverID, notifyOnRecovery: true) { [weak self] level in
                Task { @MainActor [weak self] in
                    self?.memoryPressureLevel = level
                }
            }
        }

        refreshModelCacheStatuses()
    }

    /// Convenience initializer injecting a single pre-built `InferenceEngine` (ideal for headless tests).
    public convenience init(
        memoryStore: MemoryStore,
        ragPipeline: RAGPipeline,
        engine: any InferenceEngine,
        codeVerifier: CodeSnippetVerifier = CodeSnippetVerifier(),
        webDocsFetcher: WebDocsFetcher? = nil,
        hardwareProfile: HardwareProfile = .detect(),
        watchdog: MemoryPressureWatchdog? = nil,
        initialModelPreset: ModelPreset? = nil,
        allowOnlineDocs: Bool = false,
        persistenceWarning: String? = nil,
        modelCacheInspector: ModelCacheInspector = .init(),
        modelDownloadService: any ModelDownloadService = MLXModelDownloadService()
    ) {
        let fetcherFactory: WebDocsFetcherFactory
        if let webDocsFetcher {
            fetcherFactory = { allow in
                allow == webDocsFetcher.policy.allowOnlineDocs
                    ? webDocsFetcher
                    : WebDocsFetcher(policy: DocsPolicy(allowOnlineDocs: allow))
            }
        } else {
            fetcherFactory = { allow in
                WebDocsFetcher(policy: DocsPolicy(allowOnlineDocs: allow))
            }
        }
        self.init(
            memoryStore: memoryStore,
            ragPipeline: ragPipeline,
            engineFactory: { _, _ in engine },
            customModelEngineFactory: { _, _ in engine },
            codeVerifier: codeVerifier,
            webDocsFetcherFactory: fetcherFactory,
            hardwareProfile: hardwareProfile,
            watchdog: watchdog,
            initialModelPreset: initialModelPreset,
            allowOnlineDocs: allowOnlineDocs,
            persistenceWarning: persistenceWarning,
            modelCacheInspector: modelCacheInspector,
            modelDownloadService: modelDownloadService
        )
    }

    deinit {
        watchdog?.removeObserver(watchdogObserverID)
        let scopedURL = activeSecurityScopedModelURL.withLock { current -> URL? in
            let old = current
            current = nil
            return old
        }
        scopedURL?.stopAccessingSecurityScopedResource()
    }

    // MARK: - State Loading, Refresh & Clean Shutdown

    /// Loads `learnerProfile`, topological `concepts`, FSRS `dueReviews`, indexed `studyDocuments`,
    /// and offline model cache statuses.
    public func loadInitialState(now: Date = Date()) async throws {
        let profile = try memoryStore.fetchOrCreateDefaultProfile(now: now)
        self.learnerProfile = profile
        self.cognitiveBudget = profile.cognitiveBudget
        refreshModelCacheStatuses()
        try refreshSidebarData(now: now)
    }

    /// Refreshes topological concept tree, due FSRS warm-up queue, and indexed library list.
    public func refreshSidebarData(now: Date = Date()) throws {
        self.concepts = try memoryStore.topologicalOrder()
        self.studyDocuments = try memoryStore.listStudyDocuments()

        let dueCards = try memoryStore.dueReviewCards(asOf: now, limit: 25)
        self.dueReviews = try dueCards.map { card in
            let concept = try memoryStore.fetchConcept(id: card.conceptID)
            let overdueDays = max(0.0, now.timeIntervalSince(card.dueAt) / 86_400.0)
            return DueReviewItem(
                card: card,
                conceptTitle: concept?.title ?? card.conceptID,
                conceptDomain: concept?.domain ?? "general",
                masteryScore: concept?.masteryScore ?? 0.0,
                overdueDays: overdueDays
            )
        }
    }

    /// Cancels any in-flight turn or model download, stops OS memory-pressure observation,
    /// releases security-scoped file access, flushes SQLite bookkeeping, and unloads resident
    /// MLX model/embedder caches cleanly before exit.
    public func shutdown() async {
        pendingOrchestratorRebuild = false
        pendingCustomModelSwapPath = nil
        cancelModelDownload()
        cancelActiveSend(flushPendingUpdates: false)
        replaceSecurityScopedModelURL(with: nil)
        watchdog?.stop()
        if let orchestrator = activeOrchestrator {
            await orchestrator.flushBookkeeping()
        }
        await activeEngine.unload()
        await ragPipeline.embedder.unload()
    }

    // MARK: - Model Cache Inspection, Download & Custom Local Checkpoints

    /// Inspects the local Hugging Face Hub cache and any selected local checkpoint directory
    /// without performing any network requests.
    public func refreshModelCacheStatuses() {
        var updated: [ModelPreset: ModelCacheStatus] = [:]
        for preset in ModelPreset.allCases {
            updated[preset] = modelCacheInspector.status(for: preset.modelID)
        }
        self.modelCacheStatuses = updated

        if let customLocalModelPath {
            self.customLocalModelStatus = modelCacheInspector.status(for: customLocalModelPath)
        } else {
            self.customLocalModelStatus = nil
        }
    }

    /// Downloads `preset` into the local Hugging Face cache via `modelDownloadService`,
    /// ignoring rapid double-taps for the same preset, cleanly awaiting prior download cancellation
    /// before switching presets, reporting FIFO progress on `@MainActor`, and refreshing
    /// `modelCacheStatuses` upon completion.
    public func downloadModel(_ preset: ModelPreset) async {
        if downloadingPreset == preset {
            return
        }

        let priorTask = activeDownloadTask
        if priorTask != nil {
            activeDownloadTask?.cancel()
            activeDownloadTask = nil
        }

        downloadGeneration &+= 1
        let myGeneration = downloadGeneration
        downloadingPreset = preset
        downloadProgress = 0.0
        errorMessage = nil

        defer {
            if self.downloadGeneration == myGeneration {
                self.activeDownloadTask = nil
                self.downloadingPreset = nil
                self.downloadProgress = 0.0
            }
        }

        // Wait for any cancelled prior download to exit before touching the shared Hub cache.
        if let priorTask {
            _ = try? await priorTask.value
            guard self.downloadGeneration == myGeneration, !Task.isCancelled else {
                return
            }
        }

        let (progressStream, progressContinuation) = AsyncStream<Double>.makeStream()
        let progressConsumer = Task { @MainActor [weak self] in
            for await fraction in progressStream {
                guard let self, self.downloadGeneration == myGeneration, !Task.isCancelled else {
                    break
                }
                self.downloadProgress = min(1.0, max(0.0, fraction))
            }
        }

        let downloadService = self.modelDownloadService
        let modelID = preset.modelID
        let downloadTask = Task<URL, Error> {
            try await downloadService.downloadModel(modelID) { fraction in
                progressContinuation.yield(fraction)
            }
        }
        self.activeDownloadTask = downloadTask

        defer {
            progressContinuation.finish()
        }

        do {
            _ = try await withTaskCancellationHandler {
                try await downloadTask.value
            } onCancel: {
                downloadTask.cancel()
            }

            progressContinuation.finish()
            await progressConsumer.value

            guard self.downloadGeneration == myGeneration, !Task.isCancelled else {
                return
            }

            refreshModelCacheStatuses()
            statusMessage = "Downloaded \(preset.shortLabel) to local cache."
        } catch is CancellationError {
            progressContinuation.finish()
            progressConsumer.cancel()
            await progressConsumer.value
            if self.downloadGeneration == myGeneration {
                statusMessage = "Cancelled download for \(preset.shortLabel)."
            }
        } catch {
            progressContinuation.finish()
            await progressConsumer.value
            if self.downloadGeneration == myGeneration {
                errorMessage = "Model download failed for \(preset.shortLabel): \(error.localizedDescription)"
            }
        }
    }

    /// Cancels any active model download immediately, surfaces cancellation status,
    /// and suppresses stale progress/completion writes.
    public func cancelModelDownload() {
        guard activeDownloadTask != nil || downloadingPreset != nil else { return }
        let cancelledPreset = downloadingPreset
        downloadGeneration &+= 1
        activeDownloadTask?.cancel()
        activeDownloadTask = nil
        downloadingPreset = nil
        downloadProgress = 0.0
        if let cancelledPreset {
            statusMessage = "Cancelled download for \(cancelledPreset.shortLabel)."
        }
    }

    /// Validates a local fused or quantized MLX checkpoint directory via `ModelCacheInspector`,
    /// retains any security-scoped resource access until cleared/replaced/shutdown, rejects invalid
    /// checkpoints cleanly, swaps and unloads the previous engine, and rebuilds any active
    /// orchestrator preserving conversation history (or defers cleanly if `isSending`).
    public func selectCustomLocalModel(at url: URL) throws {
        let scoped = url.startAccessingSecurityScopedResource()

        let standardizedPath = url.standardizedFileURL.path
        let status = modelCacheInspector.status(for: standardizedPath)
        guard case .cached(let directory, let sizeBytes) = status else {
            if scoped {
                url.stopAccessingSecurityScopedResource()
            }
            let reason: String
            switch status {
            case .invalidLocalPath(let detail):
                reason = detail
            case .notCached:
                reason = "Directory '\(url.lastPathComponent)' does not contain a valid MLX model checkpoint (config.json and .safetensors)."
            case .cached:
                reason = ""
            }
            throw TutorWorkspaceError.invalidLocalModelCheckpoint(reason)
        }

        let validatedStatus = ModelCacheStatus.cached(directory: directory, sizeBytes: sizeBytes)
        if customLocalModelPath == directory.path && pendingCustomModelSwapPath == nil {
            if scoped {
                let alreadyHoldingScope = activeSecurityScopedModelURL.withLock { current -> Bool in
                    if current == nil {
                        current = url
                        return false
                    }
                    return true
                }
                if alreadyHoldingScope {
                    url.stopAccessingSecurityScopedResource()
                }
            }
            customLocalModelStatus = validatedStatus
            return
        }

        replaceSecurityScopedModelURL(with: scoped ? url : nil)
        customLocalModelPath = directory.path
        customLocalModelStatus = validatedStatus
        errorMessage = nil

        if var session = activeSession {
            session.modelID = directory.path
            activeSession = session
        }

        if isSending {
            pendingCustomModelSwapPath = directory.path
            pendingOrchestratorRebuild = true
            statusMessage = "Queued local checkpoint: \(directory.lastPathComponent) (activates after current response)."
            return
        }

        pendingCustomModelSwapPath = nil
        let previousEngine = activeEngine
        activeEngine = customModelEngineFactory(directory.path, hardwareProfile)
        Task {
            await previousEngine.unload()
        }
        rebuildActiveOrchestratorIfNeeded()
        statusMessage = "Selected local checkpoint: \(directory.lastPathComponent)"
    }

    /// Clears any active custom local checkpoint override and reverts cleanly to `selectedModelPreset`,
    /// applying all workspace/orchestrator state updates BEFORE awaiting `previousEngine.unload()`
    /// so concurrent user actions cannot be clobbered during unload suspension.
    public func clearCustomLocalModel() async {
        guard customLocalModelPath != nil else { return }
        pendingCustomModelSwapPath = nil
        cancelActiveSend(flushPendingUpdates: false)

        let previousEngine = activeEngine
        replaceSecurityScopedModelURL(with: nil)
        customLocalModelPath = nil
        customLocalModelStatus = nil
        activeEngine = engineFactory(selectedModelPreset, hardwareProfile)

        if var session = activeSession {
            session.modelID = selectedModelPreset.modelID
            activeSession = session
        }
        rebuildActiveOrchestratorIfNeeded()
        refreshModelCacheStatuses()
        statusMessage = "Reverted to preset: \(selectedModelPreset.shortLabel)"

        await previousEngine.unload()
    }

    // MARK: - Session Lifecycle & Messaging

    /// Starts a fresh tutoring session for `topicGoal`, validating non-empty input BEFORE
    /// cancelling any in-flight turn or flushing deferred model swaps.
    @discardableResult
    public func startNewSession(
        topicGoal: String,
        conceptID: String? = nil,
        initialPhase: PedagogicalPhase? = nil,
        now: Date = Date()
    ) async throws -> TutorSession {
        let trimmedGoal = topicGoal.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmedGoal.isEmpty else {
            throw TutorWorkspaceError.emptyTopicGoal
        }
        cancelActiveSend(flushPendingUpdates: true)
        return try await createSessionInternal(
            topicGoal: trimmedGoal,
            conceptID: conceptID,
            initialPhase: initialPhase,
            now: now
        )
    }

    /// 1-click warm-up session launcher from the FSRS "Due Today" sidebar queue.
    @discardableResult
    public func startWarmUpSession(
        for reviewItem: DueReviewItem,
        now: Date = Date()
    ) async throws -> TutorSession {
        try await startNewSession(
            topicGoal: "Warm-Up Review: \(reviewItem.conceptTitle)",
            conceptID: reviewItem.card.conceptID,
            initialPhase: .warmUpReview,
            now: now
        )
    }

    /// Sends a learner message through `TutorOrchestrator`, streams output in strict FIFO order,
    /// updates the Dual-Coding Canvas, persists turns to SQLite, and refreshes concept/FSRS state.
    @discardableResult
    public func sendMessage(
        _ text: String,
        now: Date = Date()
    ) async throws -> TutorTurnResult {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            throw TutorWorkspaceError.emptyMessage
        }
        guard !isSending else {
            throw TutorWorkspaceError.turnAlreadyInFlight
        }

        // Lock sending state and bump generation BEFORE any `await` to eliminate Turn-1 double-tap races.
        isSending = true
        sendGeneration &+= 1
        let myGeneration = sendGeneration
        let submittedConfidence = selectedConfidence.map { min(max($0, 1), 3) }
        selectedConfidence = nil
        streamingAnswerText = ""
        streamingReasoningText = ""
        errorMessage = nil

        let (deltaStream, deltaContinuation) = AsyncStream<StreamDelta>.makeStream()
        let streamConsumer = Task { @MainActor [weak self] in
            for await delta in deltaStream {
                guard let self, self.sendGeneration == myGeneration, !Task.isCancelled else {
                    break
                }
                switch delta {
                case .chunk(let chunk):
                    self.streamingAnswerText.append(chunk)
                case .reasoning(let reasoning):
                    self.streamingReasoningText.append(reasoning)
                }
            }
        }

        defer {
            deltaContinuation.finish()
            if self.sendGeneration == myGeneration {
                self.activeSendTask = nil
                self.isSending = false
                self.streamingAnswerText = ""
                self.streamingReasoningText = ""
                self.applyPendingCustomModelSwapIfNeeded()
                if self.pendingOrchestratorRebuild {
                    self.pendingOrchestratorRebuild = false
                    self.rebuildActiveOrchestratorIfNeeded()
                }
            }
        }

        do {
            if activeOrchestrator == nil {
                let autoGoal = String(trimmed.prefix(80))
                _ = try await createSessionInternal(
                    topicGoal: autoGoal,
                    conceptID: nil,
                    initialPhase: nil,
                    now: now
                )
            }

            guard sendGeneration == myGeneration, !Task.isCancelled else {
                throw CancellationError()
            }
            guard let orchestrator = activeOrchestrator else {
                throw TutorWorkspaceError.emptyTopicGoal
            }

            let sendTask = Task<TutorTurnResult, Error> {
                try await orchestrator.handleUserMessage(
                    trimmed,
                    learnerConfidence: submittedConfidence,
                    now: now,
                    onChunk: { chunk in
                        deltaContinuation.yield(.chunk(chunk))
                    },
                    onReasoning: { reasoning in
                        deltaContinuation.yield(.reasoning(reasoning))
                    }
                )
            }
            self.activeSendTask = sendTask

            let result = try await withTaskCancellationHandler {
                try await sendTask.value
            } onCancel: {
                sendTask.cancel()
            }

            // Drain all queued FIFO stream deltas before applying final persisted turn state.
            deltaContinuation.finish()
            await streamConsumer.value

            guard sendGeneration == myGeneration, !Task.isCancelled else {
                throw CancellationError()
            }

            let userPhase = result.userTurn.phase.flatMap(PedagogicalPhase.init(storageRawValue:))
            let assistantPhase = result.assistantTurn.phase.flatMap(PedagogicalPhase.init(storageRawValue:))

            let userMessage = TutorMessage(
                turnID: result.userTurn.id,
                role: .user,
                phase: userPhase,
                content: result.userTurn.content,
                createdAt: result.userTurn.createdAt
            )
            let assistantMessage = TutorMessage(
                turnID: result.assistantTurn.id,
                role: .assistant,
                phase: assistantPhase ?? result.pedagogicalState.phase,
                content: result.answerText,
                reasoningText: result.reasoningText,
                isGoldExample: result.assistantTurn.isGoldExample,
                editedGoldContent: result.assistantTurn.editedGoldContent,
                visualArtifacts: result.visualArtifacts,
                telemetry: result.telemetry,
                createdAt: result.assistantTurn.createdAt
            )

            messages.append(userMessage)
            messages.append(assistantMessage)

            if !result.visualArtifacts.isEmpty {
                canvasArtifacts.append(contentsOf: result.visualArtifacts)
                let newEntries = result.visualArtifacts.enumerated().map { offset, artifact in
                    CanvasArtifactEntry(
                        id: "\(result.assistantTurn.id)#artifact-\(offset)",
                        turnID: result.assistantTurn.id,
                        artifact: artifact,
                        createdAt: result.assistantTurn.createdAt
                    )
                }
                canvasEntries.append(contentsOf: newEntries)
                selectedArtifactID = newEntries.last?.id
            }

            activePhase = result.pedagogicalState.phase
            activeConceptID = result.pedagogicalState.conceptID

            // Ensure non-blocking SQLite bookkeeping lands before refreshing sidebar mastery/phases.
            await orchestrator.flushBookkeeping()
            guard sendGeneration == myGeneration, !Task.isCancelled else {
                throw CancellationError()
            }

            self.learnerProfile = try memoryStore.fetchOrCreateProfile(id: learnerProfile.id, now: now)
            self.cognitiveBudget = learnerProfile.cognitiveBudget
            try refreshSidebarData(now: now)

            return result
        } catch is CancellationError {
            deltaContinuation.finish()
            streamConsumer.cancel()
            await streamConsumer.value
            throw CancellationError()
        } catch {
            deltaContinuation.finish()
            await streamConsumer.value
            if sendGeneration == myGeneration {
                self.errorMessage = error.localizedDescription
            }
            throw error
        }
    }

    // MARK: - Study Library Import & Search

    /// Imports dropped or file-picked PDF, Markdown, DocC, or text files (and directories)
    /// into `RAGPipeline` and refreshes `studyDocuments`.
    ///
    /// Continues indexing remaining valid files even if individual items fail, surfacing
    /// per-file failures in `errorMessage` and always refreshing the sidebar document list.
    @discardableResult
    public func importStudyFiles(urls: [URL]) async throws -> [StudyDocument] {
        var imported: [StudyDocument] = []
        var failureDescriptions: [String] = []
        errorMessage = nil

        for url in urls {
            let scoped = url.startAccessingSecurityScopedResource()
            defer {
                if scoped {
                    url.stopAccessingSecurityScopedResource()
                }
            }

            var isDirectory: ObjCBool = false
            guard FileManager.default.fileExists(atPath: url.path, isDirectory: &isDirectory) else {
                failureDescriptions.append("\(url.lastPathComponent): file not found")
                continue
            }

            do {
                if isDirectory.boolValue {
                    let batch = try await ragPipeline.indexDirectory(at: url)
                    imported.append(contentsOf: batch)
                } else {
                    let document = try await ragPipeline.indexFile(at: url)
                    imported.append(document)
                }
            } catch {
                failureDescriptions.append("\(url.lastPathComponent): \(error.localizedDescription)")
            }
        }

        try refreshSidebarData()

        if !imported.isEmpty {
            statusMessage = "Indexed \(imported.count) study document(s) into local RAG library."
        }
        if !failureDescriptions.isEmpty {
            errorMessage = "Could not import \(failureDescriptions.count) item(s): \(failureDescriptions.joined(separator: "; "))"
        }
        return imported
    }

    /// Runs hybrid BM25 + Accelerate `Int8` cosine search across indexed study documents.
    public func searchStudyLibrary(
        query: String,
        domain: String? = nil,
        toolVersion: String? = nil,
        topK: Int = RAGPipeline.defaultTopK
    ) async throws -> [RAGSearchHit] {
        try await ragPipeline.search(
            query: query,
            domain: domain,
            toolVersion: toolVersion,
            topK: topK
        )
    }

    // MARK: - Gold Turn Capture & Export

    /// Promotes a persisted turn to a Gold training example, optionally storing human-edited text.
    public func markGoldTurn(turnID: String, editedContent: String? = nil) throws {
        let normalizedEdit: String?
        if let raw = editedContent {
            let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            normalizedEdit = trimmed.isEmpty ? nil : trimmed
        } else {
            normalizedEdit = nil
        }

        try memoryStore.markTurnGold(turnID: turnID, editedContent: normalizedEdit)
        if let index = messages.firstIndex(where: { $0.turnID == turnID }) {
            messages[index].isGoldExample = true
            messages[index].editedGoldContent = normalizedEdit
        }
        statusMessage = normalizedEdit == nil
            ? "Marked turn as Gold example."
            : "Saved edited Gold turn for dataset export."
    }

    /// Exports all Gold-tagged tutoring sessions as Qwen/OpenAI chat JSONL for offline `mlx-lm` LoRA training.
    public func exportGoldJSONL() throws -> String {
        try memoryStore.exportGoldSessionsJSONL()
    }

    // MARK: - Policy, Budget, Model & Profile Controls

    /// Toggles Offline Mode (`false`) vs. Opt-In Online Docs (`true`), updating `DocsPolicy`
    /// and rebinding any active session orchestrator cleanly with preserved conversation history.
    public func toggleOnlineDocs(_ enabled: Bool) {
        guard allowOnlineDocs != enabled else { return }
        allowOnlineDocs = enabled
        activeWebDocsFetcher = webDocsFetcherFactory(enabled)
        rebuildActiveOrchestratorIfNeeded()
        statusMessage = enabled
            ? "Online Docs opt-in enabled (HTTPS only)."
            : "Offline Mode enabled (zero outbound network requests)."
    }

    /// Persists a working-memory cognitive budget change (`short` / `deepFocus`) to `LearnerProfile`.
    public func setCognitiveBudget(_ budget: EndymionMemory.CognitiveBudget, now: Date = Date()) throws {
        guard cognitiveBudget != budget || learnerProfile.cognitiveBudget != budget else { return }
        let updated = try memoryStore.updatePreference(
            field: "cognitive_budget",
            value: budget.rawValue,
            profileID: learnerProfile.id,
            now: now
        )
        learnerProfile = updated
        cognitiveBudget = updated.cognitiveBudget
        statusMessage = budget == .short
            ? "Switched to Short cognitive load (~100 words/turn)."
            : "Switched to Deep Focus cognitive load."
    }

    /// Switches the active Qwen 3.5 model preset (e.g., Fast 4B ↔ Deep 9B on M4 Mac mini),
    /// clearing any custom local checkpoint override, cancelling any in-flight generation,
    /// unloading the previous engine cleanly, and preserving full conversation history.
    public func selectModelPreset(_ preset: ModelPreset) {
        guard selectedModelPreset != preset || customLocalModelPath != nil else { return }
        pendingCustomModelSwapPath = nil
        cancelActiveSend(flushPendingUpdates: false)

        let previousEngine = activeEngine
        replaceSecurityScopedModelURL(with: nil)
        customLocalModelPath = nil
        customLocalModelStatus = nil
        selectedModelPreset = preset
        activeEngine = engineFactory(preset, hardwareProfile)
        Task {
            await previousEngine.unload()
        }

        if var session = activeSession {
            session.modelID = preset.modelID
            activeSession = session
        }
        rebuildActiveOrchestratorIfNeeded()
        statusMessage = "Selected model preset: \(preset.shortLabel)"
    }

    /// Saves full `LearnerProfile` changes from macOS Settings and refreshes local state.
    public func updateLearnerProfile(_ updated: LearnerProfile, now: Date = Date()) throws {
        var toSave = updated
        toSave.updatedAt = now
        try memoryStore.saveProfile(toSave)
        learnerProfile = toSave
        cognitiveBudget = toSave.cognitiveBudget
        rebuildActiveOrchestratorIfNeeded()
        statusMessage = "Saved learner profile preferences."
    }

    /// Focuses the first canvas artifact belonging to `turnID`, if any.
    public func focusArtifacts(forTurnID turnID: String) {
        if let first = canvasEntries.first(where: { $0.turnID == turnID }) {
            selectedArtifactID = first.id
        }
    }

    /// Surfaces a view-layer error (such as file importer failures) in the workspace error banner.
    public func reportError(_ message: String) {
        errorMessage = message
    }

    /// Clears transient error message banners.
    public func clearError() {
        errorMessage = nil
    }

    // MARK: - Internal Session & Orchestrator Helpers

    private func replaceSecurityScopedModelURL(with newURL: URL?) {
        let previous = activeSecurityScopedModelURL.withLock { current -> URL? in
            if current == newURL {
                return nil
            }
            let old = current
            current = newURL
            return old
        }
        previous?.stopAccessingSecurityScopedResource()
    }

    private func cancelActiveSend(flushPendingUpdates: Bool = true) {
        sendGeneration &+= 1
        activeSendTask?.cancel()
        activeSendTask = nil
        isSending = false
        streamingAnswerText = ""
        streamingReasoningText = ""
        if flushPendingUpdates {
            applyPendingCustomModelSwapIfNeeded()
            if pendingOrchestratorRebuild {
                pendingOrchestratorRebuild = false
                rebuildActiveOrchestratorIfNeeded()
            }
        }
    }

    private func applyPendingCustomModelSwapIfNeeded() {
        guard let deferredLocalPath = pendingCustomModelSwapPath else { return }
        pendingCustomModelSwapPath = nil
        let previousEngine = activeEngine
        activeEngine = customModelEngineFactory(deferredLocalPath, hardwareProfile)
        Task {
            await previousEngine.unload()
        }
        if var session = activeSession {
            session.modelID = deferredLocalPath
            activeSession = session
        }
    }

    private func createSessionInternal(
        topicGoal: String,
        conceptID: String?,
        initialPhase: PedagogicalPhase?,
        now: Date
    ) async throws -> TutorSession {
        let trimmedGoal = topicGoal.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmedGoal.isEmpty else {
            throw TutorWorkspaceError.emptyTopicGoal
        }

        // Flush any queued local-checkpoint engine swap before constructing the new session's orchestrator.
        applyPendingCustomModelSwapIfNeeded()

        let resolvedConceptID = Self.resolveConceptID(explicit: conceptID, topicGoal: trimmedGoal)
        let session = TutorSession(
            profileID: learnerProfile.id,
            topicGoal: trimmedGoal,
            modelID: activeModelReference,
            startedAt: now
        )

        let orchestrator = try makeOrchestrator(
            session: session,
            initialConceptID: resolvedConceptID,
            initialPhase: initialPhase,
            initialHistory: [],
            now: now
        )

        self.activeSession = session
        self.activeConceptID = resolvedConceptID
        self.activeOrchestrator = orchestrator
        self.pendingOrchestratorRebuild = false
        self.messages = []
        self.canvasArtifacts = []
        self.canvasEntries = []
        self.selectedArtifactID = nil
        self.selectedConfidence = nil
        self.errorMessage = nil
        self.activePhase = await orchestrator.currentPedagogicalState.phase
        self.statusMessage = "Started session: \(trimmedGoal)"
        try refreshSidebarData(now: now)
        return session
    }

    private func makeOrchestrator(
        session: TutorSession,
        initialConceptID: String,
        initialPhase: PedagogicalPhase?,
        initialHistory: [InferenceMessage],
        now: Date
    ) throws -> TutorOrchestrator {
        let toolRouter = ToolRouter(
            memoryStore: memoryStore,
            codeVerifier: codeVerifier,
            webDocsFetcher: activeWebDocsFetcher,
            studySourceSearcher: RAGStudySourceSearcher(pipeline: ragPipeline),
            profileID: learnerProfile.id
        )
        let config = TutorOrchestratorConfiguration(
            allowOnlineDocs: allowOnlineDocs,
            hardwareProfile: hardwareProfile
        )
        return try TutorOrchestrator(
            session: session,
            initialConceptID: initialConceptID,
            initialPhase: initialPhase,
            initialHistory: initialHistory,
            memoryStore: memoryStore,
            toolRouter: toolRouter,
            engine: activeEngine,
            watchdog: watchdog,
            configuration: config,
            now: now
        )
    }

    private func rebuildActiveOrchestratorIfNeeded() {
        guard let session = activeSession else { return }
        if isSending {
            pendingOrchestratorRebuild = true
            return
        }
        pendingOrchestratorRebuild = false
        do {
            let persistedTurns = try memoryStore.turns(forSession: session.id)
            let history: [InferenceMessage] = persistedTurns.compactMap { turn in
                switch turn.role {
                case .user:
                    return .user(turn.content)
                case .assistant:
                    return .assistant(turn.content)
                case .system, .tool:
                    return nil
                }
            }
            activeOrchestrator = try makeOrchestrator(
                session: session,
                initialConceptID: activeConceptID,
                initialPhase: activePhase,
                initialHistory: history,
                now: Date()
            )
        } catch {
            errorMessage = "Failed to update active tutor session: \(error.localizedDescription)"
        }
    }

    private static func resolveConceptID(explicit: String?, topicGoal: String) -> String {
        if let explicit = explicit?.trimmingCharacters(in: .whitespacesAndNewlines),
           !explicit.isEmpty
        {
            return explicit
        }
        let lowered = topicGoal.lowercased()
        var slug = ""
        var previousWasDash = false
        for scalar in lowered.unicodeScalars {
            if CharacterSet.alphanumerics.contains(scalar) {
                slug.unicodeScalars.append(scalar)
                previousWasDash = false
            } else if !previousWasDash && !slug.isEmpty {
                slug.append("-")
                previousWasDash = true
            }
        }
        while slug.hasSuffix("-") {
            slug.removeLast()
        }
        return slug.isEmpty ? "general-concept" : String(slug.prefix(64))
    }
}
