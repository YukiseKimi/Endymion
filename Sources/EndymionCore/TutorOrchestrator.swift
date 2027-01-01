import EndymionInference
import EndymionMemory
import EndymionPedagogy
import EndymionTools
import Foundation

// MARK: - Module Boundary Conversions

extension InferenceStaticPrefix {
    public init(_ prefix: StaticPrefix) {
        self.init(text: prefix.text, fingerprintHex: prefix.fingerprintHex)
    }
}

extension InferenceThinkingDirective {
    public init(_ directive: ThinkingDirective) {
        self.init(
            enabled: directive.enabled,
            maxTokens: directive.maxTokens,
            reason: directive.reason
        )
    }
}

extension HardwareTier {
    public var thinkingCeiling: HardwareThinkingCeiling {
        switch self {
        case .companion16GB: .companion16GB
        case .midMemory: .midMemory
        case .workstation64GB: .workstation64GB
        }
    }
}

extension RecommendedFSRSRating {
    public var fsrsRating: FSRSRating {
        switch self {
        case .again: .again
        case .hard: .hard
        case .good: .good
        case .easy: .easy
        }
    }
}

extension LearnerProfile {
    /// Projects persistent `EndymionMemory.LearnerProfile` into pure `EndymionPedagogy` preferences.
    public var cognitivePreferences: LearnerCognitivePreferences {
        let direction: EndymionPedagogy.AbstractionDirection = switch abstractionDirection {
        case .bottomUp: .bottomUp
        case .topDown: .topDown
        }
        let pacing: EndymionPedagogy.PacingMode = switch pacingMode {
        case .socratic: .socratic
        case .guided: .guided
        case .rapidReview: .rapidReview
        }
        let depth: EndymionPedagogy.DepthTarget = switch depthTarget {
        case .practicalIntuition: .practicalIntuition
        case .engineeringImplementation: .engineeringImplementation
        case .csRigorAndProofs: .csRigorAndProofs
        }
        let budget: EndymionPedagogy.CognitiveBudget = switch cognitiveBudget {
        case .short: .shortTired
        case .deepFocus: .deepFocus
        }
        let analogies = effectiveAnalogies.map { entry -> String in
            if let breakdown = entry.breakdownNote, !breakdown.isEmpty {
                return "\(entry.conceptTitle): \(entry.analogy) (breaks down when: \(breakdown))"
            }
            return "\(entry.conceptTitle): \(entry.analogy)"
        }
        return LearnerCognitivePreferences(
            anchorDomains: anchorDomains.isEmpty ? ["Everyday Systems"] : anchorDomains,
            abstractionDirection: direction,
            pacingMode: pacing,
            depthTarget: depth,
            cognitiveBudget: budget,
            effectiveAnalogies: analogies
        )
    }
}

// MARK: - Orchestrator Configuration & Turn Results

/// Runtime limits and hardware/offline policies for ``TutorOrchestrator``.
public struct TutorOrchestratorConfiguration: Sendable, Equatable {
    public let maxToolRounds: Int
    public let maxToolRetries: Int
    public let allowOnlineDocs: Bool
    public let maxTokensPerTurn: Int
    public let temperature: Float
    public let maxHistoryMessagesOnWarning: Int
    public let maxHistoryMessagesOnCritical: Int
    public let hardwareProfile: HardwareProfile

    public init(
        maxToolRounds: Int = 6,
        maxToolRetries: Int = 2,
        allowOnlineDocs: Bool = false,
        maxTokensPerTurn: Int = 768,
        temperature: Float = 0.4,
        maxHistoryMessagesOnWarning: Int = 8,
        maxHistoryMessagesOnCritical: Int = 2,
        hardwareProfile: HardwareProfile = .detect()
    ) {
        self.maxToolRounds = max(1, maxToolRounds)
        self.maxToolRetries = max(0, maxToolRetries)
        self.allowOnlineDocs = allowOnlineDocs
        self.maxTokensPerTurn = max(32, maxTokensPerTurn)
        self.temperature = temperature
        self.maxHistoryMessagesOnWarning = max(0, maxHistoryMessagesOnWarning)
        self.maxHistoryMessagesOnCritical = max(0, maxHistoryMessagesOnCritical)
        self.hardwareProfile = hardwareProfile
    }
}

/// Pair of an emitted model tool call and its router execution outcome.
public struct ExecutedToolCall: Sendable, Equatable, Codable {
    public let call: InferenceToolCall
    public let outcome: ToolExecutionOutcome

    public init(call: InferenceToolCall, outcome: ToolExecutionOutcome) {
        self.call = call
        self.outcome = outcome
    }
}

/// Complete output of one learner-to-tutor interaction handled by ``TutorOrchestrator``.
public struct TutorTurnResult: Sendable, Equatable {
    public let userTurn: TutorTurn
    public let assistantTurn: TutorTurn
    public let answerText: String
    public let reasoningText: String
    public let pedagogicalState: PedagogicalState
    public let turnBudget: TurnBudget
    public let thinkingDirective: ThinkingDirective
    public let complianceReport: TurnComplianceReport
    public let visualArtifacts: [VisualArtifact]
    public let executedToolCalls: [ExecutedToolCall]
    public let toolRoundsUsed: Int
    public let hitToolRoundLimit: Bool
    public let telemetry: InferenceTelemetry

    public init(
        userTurn: TutorTurn,
        assistantTurn: TutorTurn,
        answerText: String,
        reasoningText: String,
        pedagogicalState: PedagogicalState,
        turnBudget: TurnBudget,
        thinkingDirective: ThinkingDirective,
        complianceReport: TurnComplianceReport,
        visualArtifacts: [VisualArtifact],
        executedToolCalls: [ExecutedToolCall],
        toolRoundsUsed: Int,
        hitToolRoundLimit: Bool,
        telemetry: InferenceTelemetry
    ) {
        self.userTurn = userTurn
        self.assistantTurn = assistantTurn
        self.answerText = answerText
        self.reasoningText = reasoningText
        self.pedagogicalState = pedagogicalState
        self.turnBudget = turnBudget
        self.thinkingDirective = thinkingDirective
        self.complianceReport = complianceReport
        self.visualArtifacts = visualArtifacts
        self.executedToolCalls = executedToolCalls
        self.toolRoundsUsed = toolRoundsUsed
        self.hitToolRoundLimit = hitToolRoundLimit
        self.telemetry = telemetry
    }
}

// MARK: - TutorOrchestrator Actor

/// Central agent orchestrator coordinating learner memory (`MemoryStore`), pedagogical state
/// (`EndymionPedagogy`), strict tool dispatch (`ToolRouter`), inference (`InferenceEngine`),
/// non-blocking async bookkeeping, and unified-memory pressure compaction.
public actor TutorOrchestrator {
    public let session: TutorSession
    public let memoryStore: MemoryStore
    public let toolRouter: ToolRouter
    public let engine: any InferenceEngine
    public let configuration: TutorOrchestratorConfiguration

    private let watchdog: MemoryPressureWatchdog?
    private let watchdogObserverID: UUID

    private var pedagogicalState: PedagogicalState
    private var lastTransitionDirective: TransitionDirective?
    private var sessionStaticPrefix: StaticPrefix?
    private var conversationHistory: [InferenceMessage] = []
    private var lastBookkeepingTask: Task<Void, Never>?
    private var compactionCount: Int = 0

    // FIFO serialization gate preventing overlapping user turns from interleaving state/history.
    private var isHandlingTurn: Bool = false
    private var turnWaiters: [(id: UUID, continuation: CheckedContinuation<Void, Error>)] = []
    private var pendingTurnWaiters: Set<UUID> = []
    private var cancelledTurnWaiters: Set<UUID> = []

    public init(
        session: TutorSession,
        initialConceptID: String,
        initialPhase: PedagogicalPhase? = nil,
        initialHistory: [InferenceMessage] = [],
        memoryStore: MemoryStore,
        toolRouter: ToolRouter,
        engine: any InferenceEngine,
        watchdog: MemoryPressureWatchdog? = nil,
        configuration: TutorOrchestratorConfiguration = .init(),
        now: Date = Date()
    ) throws {
        // Guarantee profile and session rows exist before any turn FK write occurs.
        _ = try memoryStore.fetchOrCreateProfile(id: session.profileID, now: now)
        try memoryStore.createSession(session)

        let resolvedState: PedagogicalState
        if let initialPhase {
            resolvedState = PedagogicalState(phase: initialPhase, conceptID: initialConceptID)
        } else {
            let dueCards = try memoryStore.dueReviewCards(asOf: now, limit: 1)
            resolvedState = PedagogicalState.initial(
                conceptID: initialConceptID,
                hasDueReviews: !dueCards.isEmpty
            )
        }

        self.session = session
        self.memoryStore = memoryStore
        self.toolRouter = toolRouter
        self.engine = engine
        self.configuration = configuration
        self.watchdog = watchdog
        self.watchdogObserverID = UUID()
        self.pedagogicalState = resolvedState
        self.conversationHistory = Self.normalizeInitialHistory(
            initialHistory,
            maxMessages: max(configuration.maxHistoryMessagesOnWarning * 4, 32)
        )

        if let watchdog {
            watchdog.addObserver(id: watchdogObserverID) { [weak self] level in
                Task { [weak self] in
                    await self?.handleMemoryPressure(level)
                }
            }
        }
    }

    deinit {
        watchdog?.removeObserver(watchdogObserverID)
    }

    /// Current pedagogical state tracked by the orchestrator.
    public var currentPedagogicalState: PedagogicalState {
        pedagogicalState
    }

    /// Immutable static prefix pinned for this session (populated on Turn 1).
    public var pinnedStaticPrefix: StaticPrefix? {
        sessionStaticPrefix
    }

    /// Current number of in-memory conversation messages retained for prompt context.
    public var inMemoryHistoryCount: Int {
        conversationHistory.count
    }

    /// Number of times memory-pressure compaction has been applied to in-memory history.
    public var memoryCompactionCount: Int {
        compactionCount
    }

    /// Processes a single learner message end-to-end:
    /// 1. Loads live learner profile, due FSRS cards, active concept, and misconceptions.
    /// 2. Compiles immutable `StaticPrefix` (pinned once per session) + dynamic `TurnSuffix`.
    /// 3. Runs the bounded multi-step tool loop against `InferenceEngine`.
    /// 4. Audits the final reply via `TurnComplianceAuditor`.
    /// 5. Persists user & assistant `TutorTurn` records to SQLite.
    /// 6. Launches non-blocking async post-turn bookkeeping (calibration bias, phase, FSRS).
    public func handleUserMessage(
        _ text: String,
        learnerConfidence: Int? = nil,
        now: Date = Date(),
        onChunk: (@Sendable (String) -> Void)? = nil,
        onReasoning: (@Sendable (String) -> Void)? = nil
    ) async throws -> TutorTurnResult {
        try await acquireTurnSlot()
        defer { releaseTurnSlot() }
        try Task.checkCancellation()

        let clampedConfidence = learnerConfidence.map { min(max($0, 1), 3) }
        let turnStartState = pedagogicalState

        // 1. Fetch live learner memory context for this session's profileID.
        let profile = try memoryStore.fetchOrCreateProfile(id: session.profileID, now: now)
        let preferences = profile.cognitivePreferences
        let dueCards = try memoryStore.dueReviewCards(asOf: now, limit: 5)
        let activeConcept = try ensureConceptExists(
            conceptID: turnStartState.conceptID,
            phase: turnStartState.phase,
            now: now
        )
        let unresolvedMisconceptions = try memoryStore.unresolvedMisconceptions(
            forConcept: activeConcept.id
        )

        // 2. Pin immutable StaticPrefix once per session so Qwen 3.5 Gated DeltaNet
        //    recurrent prefix snapshots remain 100% byte-identical across turns.
        let toolSchemas = EndymionToolCatalog.schemas(
            includeOnlineTools: configuration.allowOnlineDocs
        )
        let toolSpecs = toolSchemas.map { $0.toSendableDictionary() }
        let availableToolNames = toolSchemas.map(\.function.name)

        let staticPrefix: StaticPrefix
        if let pinned = sessionStaticPrefix {
            staticPrefix = pinned
        } else {
            let compiled = PromptCompiler.compileStaticPrefix(
                profile: preferences,
                availableToolNames: availableToolNames
            )
            sessionStaticPrefix = compiled
            staticPrefix = compiled
        }

        let turnBudget = CognitiveLoadBudgeter.budget(
            for: turnStartState,
            preferences: preferences,
            conceptMastery: activeConcept.masteryScore
        )
        let thinkingDirective = ThinkingBudgetController.directive(
            for: turnStartState,
            ceiling: configuration.hardwareProfile.tier.thinkingCeiling,
            depthTarget: preferences.depthTarget
        )

        let dueReviewContexts = try dueCards.map { card -> DueReviewContext in
            let concept = try memoryStore.fetchConcept(id: card.conceptID)
            let overdueDays = max(0.0, now.timeIntervalSince(card.dueAt) / 86_400.0)
            return DueReviewContext(
                conceptID: card.conceptID,
                title: concept?.title ?? card.conceptID,
                overdueDays: overdueDays,
                promptSummary: concept?.summaryInOwnWords
            )
        }
        let misconceptionContexts = unresolvedMisconceptions.map { item in
            MisconceptionContext(
                conceptID: item.conceptID,
                falseBelief: item.falseBelief,
                correctiveContrast: item.correctiveContrast,
                confidenceAtError: item.confidenceAtError
            )
        }

        let compiledTurnSuffix = PromptCompiler.compileTurnSuffix(
            userMessage: text,
            state: turnStartState,
            budget: turnBudget,
            thinking: thinkingDirective,
            dueReviews: dueReviewContexts,
            unresolvedMisconceptions: misconceptionContexts,
            retrievedSources: [],
            directive: lastTransitionDirective
        )

        // 3. Execute bounded multi-step tool loop.
        let artifactCollector = VisualArtifactCollector()
        var workingHistory = conversationHistory
        var currentUserMessage = compiledTurnSuffix
        var toolRoundsUsed = 0
        var retriesUsed = 0
        var hitToolRoundLimit = false
        var executedToolCalls: [ExecutedToolCall] = []
        var recordedLearningEvents: [RecordedLearningEvent] = []
        var finalAnswerText = ""
        var accumulatedReasoning = ""
        var telemetryAccumulator = TelemetryAccumulator()

        while true {
            let request = InferenceTurnRequest(
                staticPrefix: InferenceStaticPrefix(staticPrefix),
                conversationHistory: workingHistory,
                userTurnMessage: currentUserMessage,
                toolSpecs: toolSpecs,
                thinkingDirective: InferenceThinkingDirective(thinkingDirective),
                maxTokens: configuration.maxTokensPerTurn,
                temperature: configuration.temperature
            )

            let response = try await engine.generateTurn(
                request,
                onChunk: onChunk,
                onReasoning: onReasoning
            )
            telemetryAccumulator.record(response.telemetry)
            if !response.reasoningText.isEmpty {
                if !accumulatedReasoning.isEmpty {
                    accumulatedReasoning.append("\n")
                }
                accumulatedReasoning.append(response.reasoningText)
            }

            if !response.toolCalls.isEmpty {
                if toolRoundsUsed >= configuration.maxToolRounds {
                    hitToolRoundLimit = true
                    finalAnswerText = response.answerText
                    break
                }

                toolRoundsUsed += 1
                if !currentUserMessage.isEmpty {
                    workingHistory.append(.user(currentUserMessage))
                    currentUserMessage = ""
                }
                workingHistory.append(.assistant(response.answerText, toolCalls: response.toolCalls))

                var roundHadRetryableFailure = false
                var roundHadSuccess = false

                for call in response.toolCalls {
                    let outcome = await toolRouter.execute(
                        call,
                        includeOnlineTools: configuration.allowOnlineDocs,
                        artifactCollector: artifactCollector,
                        fallbackLearnerConfidence: clampedConfidence,
                        profileID: session.profileID,
                        now: now
                    )
                    executedToolCalls.append(ExecutedToolCall(call: call, outcome: outcome))
                    if let event = outcome.recordedEvent {
                        recordedLearningEvents.append(event)
                    }
                    if outcome.succeeded {
                        roundHadSuccess = true
                    } else if outcome.retryable {
                        roundHadRetryableFailure = true
                    }
                    workingHistory.append(
                        .tool(outcome.payloadJSON, toolCallID: call.id, toolName: call.name)
                    )
                }

                // Preserve partial rejected tool calls on mixed turns so none are silently dropped.
                if !response.rejectedToolCallErrors.isEmpty {
                    let rejectionFeedback = "Additional tool call(s) in your last response were rejected and NOT executed: \(response.rejectedToolCallErrors.joined(separator: "; ")). If needed, retry with valid JSON matching the declared schema."
                    workingHistory.append(.user(rejectionFeedback))
                    retriesUsed += 1
                    if retriesUsed > configuration.maxToolRetries && !roundHadSuccess {
                        finalAnswerText = response.answerText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                            ? "I hit repeated tool call rejections and stopped retrying so we can continue cleanly."
                            : response.answerText
                        break
                    }
                } else if roundHadRetryableFailure && !roundHadSuccess {
                    retriesUsed += 1
                    if retriesUsed > configuration.maxToolRetries {
                        finalAnswerText = response.answerText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                            ? "I hit repeated tool argument validation errors and stopped retrying so we can continue cleanly."
                            : response.answerText
                        break
                    }
                }
                continue
            }

            if !response.rejectedToolCallErrors.isEmpty {
                if retriesUsed >= configuration.maxToolRetries || toolRoundsUsed >= configuration.maxToolRounds {
                    hitToolRoundLimit = toolRoundsUsed >= configuration.maxToolRounds
                    finalAnswerText = response.answerText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                        ? "I hit repeated malformed tool call rejections and stopped retrying so we can continue cleanly."
                        : response.answerText
                    break
                }

                retriesUsed += 1
                toolRoundsUsed += 1
                if !currentUserMessage.isEmpty {
                    workingHistory.append(.user(currentUserMessage))
                    currentUserMessage = ""
                }
                workingHistory.append(.assistant(response.answerText))
                let feedback = "Tool call rejected: \(response.rejectedToolCallErrors.joined(separator: "; ")). Retry with valid JSON matching the declared schema."
                workingHistory.append(.user(feedback))
                continue
            }

            finalAnswerText = response.answerText
            break
        }

        if finalAnswerText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty && hitToolRoundLimit {
            finalAnswerText = "I reached the tool-step limit for this turn. Let's pause and review what we verified so far—what stands out to you?"
        }

        let visualArtifacts = await artifactCollector.all()

        // 4. Deterministic pedagogical compliance audit.
        let complianceReport = TurnComplianceAuditor.audit(
            replyText: finalAnswerText,
            emittedArtifactCount: visualArtifacts.count,
            state: turnStartState,
            budget: turnBudget
        )

        // 5. Persist user & assistant turns in SQLite and update compact in-memory history.
        let effectiveConceptID = recordedLearningEvents.last?.conceptID ?? activeConcept.id
        _ = try ensureConceptExists(
            conceptID: effectiveConceptID,
            phase: turnStartState.phase,
            now: now
        )

        let userTurn = TutorTurn(
            sessionID: session.id,
            conceptID: effectiveConceptID,
            role: .user,
            phase: turnStartState.phase.storageRawValue,
            content: text,
            toolCallsJSON: nil,
            learnerConfidence: clampedConfidence,
            createdAt: now
        )
        let assistantTurn = TutorTurn(
            sessionID: session.id,
            conceptID: effectiveConceptID,
            role: .assistant,
            phase: turnStartState.phase.storageRawValue,
            content: finalAnswerText,
            toolCallsJSON: Self.encodeExecutedToolCalls(executedToolCalls),
            learnerConfidence: nil,
            createdAt: now.addingTimeInterval(0.001)
        )
        try memoryStore.appendTurn(userTurn)
        try memoryStore.appendTurn(assistantTurn)

        conversationHistory.append(.user(text))
        conversationHistory.append(.assistant(finalAnswerText))

        // 6. Advance pedagogical state and enqueue non-blocking async post-turn bookkeeping.
        let transition = Self.advancePedagogicalState(
            from: turnStartState,
            recordedEvents: recordedLearningEvents,
            emittedArtifactCount: visualArtifacts.count,
            learnerConfidence: clampedConfidence
        )
        self.pedagogicalState = transition.nextState
        self.lastTransitionDirective = transition.directive

        enqueueBookkeeping(
            conceptID: transition.nextState.conceptID,
            nextState: transition.nextState,
            recordedEvents: recordedLearningEvents,
            learnerConfidence: clampedConfidence,
            timestamp: now
        )

        return TutorTurnResult(
            userTurn: userTurn,
            assistantTurn: assistantTurn,
            answerText: finalAnswerText,
            reasoningText: accumulatedReasoning,
            pedagogicalState: transition.nextState,
            turnBudget: turnBudget,
            thinkingDirective: thinkingDirective,
            complianceReport: complianceReport,
            visualArtifacts: visualArtifacts,
            executedToolCalls: executedToolCalls,
            toolRoundsUsed: toolRoundsUsed,
            hitToolRoundLimit: hitToolRoundLimit,
            telemetry: telemetryAccumulator.snapshot()
        )
    }

    /// Waits for all in-flight asynchronous post-turn bookkeeping tasks to complete.
    ///
    /// Use in unit tests and clean application shutdown to guarantee SQLite updates have landed.
    public func flushBookkeeping() async {
        while let pending = lastBookkeepingTask {
            await pending.value
            // Stop once no newer task was queued while awaiting `pending`.
            if lastBookkeepingTask == pending {
                lastBookkeepingTask = nil
                break
            }
        }
    }

    /// Compacts in-memory conversation history and forwards pressure notifications to the engine.
    public func handleMemoryPressure(_ level: MemoryPressureLevel) async {
        guard level == .warning || level == .critical else { return }

        let retainedLimit: Int = switch level {
        case .normal:
            conversationHistory.count
        case .warning:
            configuration.maxHistoryMessagesOnWarning
        case .critical:
            configuration.maxHistoryMessagesOnCritical
        }

        if conversationHistory.count > retainedLimit {
            var compacted = Array(conversationHistory.suffix(retainedLimit))
            // Keep compacted history aligned on a clean `.user` turn boundary for chat templates
            // and immutable prefix snapshots.
            while let first = compacted.first, first.role != .user {
                compacted.removeFirst()
            }
            conversationHistory = compacted
        }
        compactionCount += 1

        await engine.handleMemoryPressure(level)
    }

    // MARK: - FIFO Turn Serialization Gate

    private func acquireTurnSlot() async throws {
        try Task.checkCancellation()
        if !isHandlingTurn {
            isHandlingTurn = true
            return
        }

        let waiterID = UUID()
        pendingTurnWaiters.insert(waiterID)
        defer {
            pendingTurnWaiters.remove(waiterID)
            cancelledTurnWaiters.remove(waiterID)
        }

        try await withTaskCancellationHandler {
            try await self.waitForTurnSlot(id: waiterID)
        } onCancel: {
            Task { [weak self] in
                await self?.cancelTurnWaiter(id: waiterID)
            }
        }
    }

    private func waitForTurnSlot(id waiterID: UUID) async throws {
        try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, Error>) in
            if cancelledTurnWaiters.remove(waiterID) != nil || Task.isCancelled {
                pendingTurnWaiters.remove(waiterID)
                continuation.resume(throwing: CancellationError())
                return
            }
            if !isHandlingTurn {
                isHandlingTurn = true
                pendingTurnWaiters.remove(waiterID)
                continuation.resume()
            } else {
                turnWaiters.append((id: waiterID, continuation: continuation))
            }
        }
    }

    private func cancelTurnWaiter(id waiterID: UUID) {
        if let index = turnWaiters.firstIndex(where: { $0.id == waiterID }) {
            let waiter = turnWaiters.remove(at: index)
            pendingTurnWaiters.remove(waiterID)
            waiter.continuation.resume(throwing: CancellationError())
        } else if pendingTurnWaiters.contains(waiterID) {
            cancelledTurnWaiters.insert(waiterID)
        }
    }

    private func releaseTurnSlot() {
        if !turnWaiters.isEmpty {
            let next = turnWaiters.removeFirst()
            pendingTurnWaiters.remove(next.id)
            next.continuation.resume()
            return
        }
        isHandlingTurn = false
    }

    // MARK: - Pedagogical State Transitions

    private static func advancePedagogicalState(
        from state: PedagogicalState,
        recordedEvents: [RecordedLearningEvent],
        emittedArtifactCount: Int,
        learnerConfidence: Int?
    ) -> PedagogicalTransition {
        var current = state
        var lastTransition = PedagogicalTransition(
            previousState: state,
            nextState: state,
            directive: .proceed
        )

        if !recordedEvents.isEmpty {
            for event in recordedEvents {
                if event.conceptID != current.conceptID {
                    lastTransition = PedagogicalStateMachine.transition(
                        current,
                        on: .resetToConcept(conceptID: event.conceptID)
                    )
                    current = lastTransition.nextState
                }

                let eventPhase = event.phase.pedagogicalPhase
                let effectiveConfidence = event.learnerConfidence ?? learnerConfidence
                let isCorrect = event.outcome == .correct
                let hasMisconception = event.outcome == .misconception || event.misconception != nil

                switch eventPhase {
                case .warmUpReview:
                    if current.phase != .warmUpReview {
                        current = PedagogicalState(
                            phase: .warmUpReview,
                            conceptID: current.conceptID,
                            lastConfidence: effectiveConfidence,
                            consecutiveErrors: current.consecutiveErrors
                        )
                    }
                    lastTransition = PedagogicalStateMachine.transition(
                        current,
                        on: .learnerAnswered(
                            correct: isCorrect,
                            confidence: effectiveConfidence,
                            misconceptionDetected: hasMisconception
                        )
                    )
                    current = lastTransition.nextState
                    if isCorrect && !hasMisconception {
                        lastTransition = PedagogicalStateMachine.transition(current, on: .warmUpCompleted)
                        current = lastTransition.nextState
                    }

                case .diagnosePrior:
                    if current.phase == .diagnosePrior {
                        lastTransition = PedagogicalStateMachine.transition(current, on: .priorDiagnosed)
                        current = lastTransition.nextState
                    }

                case .intuitionAndAnchor:
                    if current.phase == .diagnosePrior {
                        lastTransition = PedagogicalStateMachine.transition(current, on: .priorDiagnosed)
                        current = lastTransition.nextState
                    }
                    if current.phase == .intuitionAndAnchor {
                        lastTransition = PedagogicalStateMachine.transition(current, on: .intuitionConfirmed)
                        current = lastTransition.nextState
                    }

                case .concreteTrace:
                    if current.phase == .intuitionAndAnchor {
                        lastTransition = PedagogicalStateMachine.transition(current, on: .intuitionConfirmed)
                        current = lastTransition.nextState
                    }
                    if current.phase == .concreteTrace {
                        lastTransition = PedagogicalStateMachine.transition(current, on: .workedExampleShown)
                        current = lastTransition.nextState
                    }

                case .activeCheck, .hintLadder, .repairMisconception, .transferChallenge:
                    if current.phase != eventPhase {
                        current = PedagogicalState(
                            phase: eventPhase,
                            conceptID: current.conceptID,
                            hintRung: eventPhase == .hintLadder ? max(1, current.hintRung) : 0,
                            hintOrigin: eventPhase == .hintLadder ? (current.hintOrigin ?? .activeCheck) : nil,
                            conceptsExplainedSinceLastCheck: current.conceptsExplainedSinceLastCheck,
                            lastConfidence: effectiveConfidence ?? current.lastConfidence,
                            consecutiveErrors: current.consecutiveErrors
                        )
                    }
                    lastTransition = PedagogicalStateMachine.transition(
                        current,
                        on: .learnerAnswered(
                            correct: isCorrect,
                            confidence: effectiveConfidence,
                            misconceptionDetected: hasMisconception
                        )
                    )
                    current = lastTransition.nextState

                case .formalizeAndName:
                    if current.phase != .formalizeAndName {
                        current = PedagogicalState(
                            phase: .formalizeAndName,
                            conceptID: current.conceptID,
                            lastConfidence: effectiveConfidence ?? current.lastConfidence,
                            consecutiveErrors: current.consecutiveErrors
                        )
                    }
                    lastTransition = PedagogicalStateMachine.transition(current, on: .formalizationLocked)
                    current = lastTransition.nextState

                case .consolidate:
                    let consolidated = PedagogicalState(
                        phase: .consolidate,
                        conceptID: current.conceptID,
                        hintRung: HintLadder.reset(),
                        conceptsExplainedSinceLastCheck: 0,
                        lastConfidence: effectiveConfidence ?? current.lastConfidence,
                        consecutiveErrors: 0
                    )
                    lastTransition = PedagogicalTransition(
                        previousState: current,
                        nextState: consolidated,
                        directive: .consolidateMastery
                    )
                    current = consolidated
                }
            }
            return lastTransition
        }

        // Natural phase progression when the tutor completed an explanatory/diagnostic turn
        // without emitting an explicit `record_learning_event` call.
        switch state.phase {
        case .warmUpReview:
            return PedagogicalStateMachine.transition(state, on: .warmUpCompleted)
        case .diagnosePrior:
            return PedagogicalStateMachine.transition(state, on: .priorDiagnosed)
        case .intuitionAndAnchor where emittedArtifactCount > 0:
            return PedagogicalStateMachine.transition(state, on: .intuitionConfirmed)
        case .concreteTrace:
            return PedagogicalStateMachine.transition(state, on: .workedExampleShown)
        default:
            return lastTransition
        }
    }

    // MARK: - Non-Blocking Async Post-Turn Bookkeeping

    private func enqueueBookkeeping(
        conceptID: String,
        nextState: PedagogicalState,
        recordedEvents: [RecordedLearningEvent],
        learnerConfidence: Int?,
        timestamp: Date
    ) {
        let store = self.memoryStore
        let previousTask = self.lastBookkeepingTask
        let lastRecordedEvent = recordedEvents.last
        let nextPhaseStorageValue = nextState.phase.storageRawValue
        let nextConsecutiveErrors = nextState.consecutiveErrors

        // Detached utility task keeps SQLite I/O off the orchestrator's actor executor
        // while chaining on `previousTask` preserves strict chronological write ordering.
        let task = Task.detached(priority: .utility) { () -> Void in
            if let previousTask {
                await previousTask.value
            }

            do {
                if let lastEvent = lastRecordedEvent {
                    let existing = try store.fetchConcept(id: conceptID)
                    let effectiveConfidence = lastEvent.learnerConfidence ?? learnerConfidence
                    let isCorrect = lastEvent.outcome == .correct
                    let misconceptionDetected = lastEvent.outcome == .misconception
                        || lastEvent.misconception != nil

                    let analysis = BookkeepingAnalyzer.analyze(
                        conceptID: conceptID,
                        phase: lastEvent.phase.pedagogicalPhase,
                        correct: isCorrect,
                        confidence: effectiveConfidence,
                        previousCalibrationBias: existing?.calibrationBias ?? 0.0,
                        consecutiveErrors: nextConsecutiveErrors,
                        misconceptionDetected: misconceptionDetected
                    )

                    // Column-targeted UPDATE so background bookkeeping NEVER overwrites
                    // concurrent `mastery_score` or `summary_in_own_words` updates.
                    try store.updateConceptBookkeeping(
                        conceptID: conceptID,
                        calibrationBias: analysis.updatedCalibrationBias,
                        currentPhase: nextPhaseStorageValue,
                        lastSeenAt: timestamp
                    )

                    // Only schedule FSRS here if `record_learning_event` skipped it.
                    if !lastEvent.fsrsUpdated && lastEvent.outcome != .skipped {
                        let isHighConfidenceRepair: Bool
                        if case .highConfidenceRepair = analysis.hypercorrectionAction {
                            isHighConfidenceRepair = true
                        } else {
                            isHighConfidenceRepair = false
                        }
                        try store.recordReview(
                            conceptID: conceptID,
                            rating: analysis.recommendedFSRSRating.fsrsRating,
                            now: timestamp,
                            highConfidenceError: isHighConfidenceRepair
                        )
                    }
                } else {
                    // Unevaluated turn (no explicit `record_learning_event`): NEVER fabricate
                    // correctness, FSRS reviews, or calibration bias shifts — update phase/timestamp only.
                    try store.updateConceptBookkeeping(
                        conceptID: conceptID,
                        calibrationBias: nil,
                        currentPhase: nextPhaseStorageValue,
                        lastSeenAt: timestamp
                    )
                }
            } catch {
                // Bookkeeping is strictly best-effort and non-blocking; never crash caller turns.
            }
        }

        self.lastBookkeepingTask = task
    }

    // MARK: - Private Helpers

    private func ensureConceptExists(
        conceptID: String,
        phase: PedagogicalPhase,
        now: Date
    ) throws -> ConceptNode {
        if let existing = try memoryStore.fetchConcept(id: conceptID) {
            return existing
        }
        let created = ConceptNode(
            id: conceptID,
            domain: "general",
            title: Self.humanizedConceptTitle(from: conceptID),
            masteryScore: 0.0,
            calibrationBias: 0.0,
            currentPhase: phase.storageRawValue,
            lastSeenAt: now
        )
        try memoryStore.upsertConcept(created)
        return created
    }

    private static func normalizeInitialHistory(
        _ rawHistory: [InferenceMessage],
        maxMessages: Int
    ) -> [InferenceMessage] {
        guard !rawHistory.isEmpty, maxMessages > 0 else { return [] }
        // Only replay clean user/assistant conversation pairs and align on a leading `.user` boundary.
        let conversational = rawHistory.filter { $0.role == .user || $0.role == .assistant }
        var trimmed = conversational.count > maxMessages
            ? Array(conversational.suffix(maxMessages))
            : conversational
        while let first = trimmed.first, first.role != .user {
            trimmed.removeFirst()
        }
        return trimmed
    }

    private static func humanizedConceptTitle(from conceptID: String) -> String {
        let parts = conceptID
            .replacingOccurrences(of: "_", with: " ")
            .replacingOccurrences(of: "-", with: " ")
            .split(whereSeparator: \.isWhitespace)
            .map { $0.prefix(1).uppercased() + $0.dropFirst() }
        return parts.isEmpty ? conceptID : parts.joined(separator: " ")
    }

    /// Persists only succeeded tool calls in OpenAI/Qwen chat-JSONL `tool_calls` format
    /// so failed/malformed attempts never pollute Gold LoRA exports (they remain on
    /// `TutorTurnResult.executedToolCalls` for diagnostics).
    private static func encodeExecutedToolCalls(_ calls: [ExecutedToolCall]) -> String? {
        let succeededCalls = calls.filter(\.outcome.succeeded)
        guard !succeededCalls.isEmpty else { return nil }
        let entries = succeededCalls.map { executed in
            PersistedToolCallEntry(
                id: executed.call.id,
                type: "function",
                function: PersistedToolCallFunction(
                    name: executed.call.name,
                    arguments: executed.call.argumentsJSON
                )
            )
        }
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        guard let data = try? encoder.encode(entries),
              let json = String(data: data, encoding: .utf8)
        else {
            return nil
        }
        return json
    }
}

private struct PersistedToolCallFunction: Encodable {
    let name: String
    let arguments: String
}

private struct PersistedToolCallEntry: Encodable {
    let id: String
    let type: String
    let function: PersistedToolCallFunction
}

// MARK: - Telemetry Aggregation Helper

private struct TelemetryAccumulator {
    var totalPromptTokens = 0
    var maxCachedPromptTokens = 0
    var totalGeneratedTokens = 0
    var promptTPSValues: [Double] = []
    var genTPSValues: [Double] = []
    var peakMemoryBytes = 0
    var prefixSnapshotReused = false

    mutating func record(_ telemetry: InferenceTelemetry) {
        totalPromptTokens += telemetry.promptTokens
        maxCachedPromptTokens = max(maxCachedPromptTokens, telemetry.cachedPromptTokens)
        totalGeneratedTokens += telemetry.generatedTokens
        if telemetry.promptTokensPerSecond > 0 {
            promptTPSValues.append(telemetry.promptTokensPerSecond)
        }
        if telemetry.generationTokensPerSecond > 0 {
            genTPSValues.append(telemetry.generationTokensPerSecond)
        }
        peakMemoryBytes = max(peakMemoryBytes, telemetry.peakMemoryBytes)
        if telemetry.prefixSnapshotReused {
            prefixSnapshotReused = true
        }
    }

    func snapshot() -> InferenceTelemetry {
        let avgPromptTPS = promptTPSValues.isEmpty
            ? 0.0
            : promptTPSValues.reduce(0, +) / Double(promptTPSValues.count)
        let avgGenTPS = genTPSValues.isEmpty
            ? 0.0
            : genTPSValues.reduce(0, +) / Double(genTPSValues.count)

        return InferenceTelemetry(
            promptTokens: totalPromptTokens,
            cachedPromptTokens: maxCachedPromptTokens,
            generatedTokens: totalGeneratedTokens,
            promptTokensPerSecond: avgPromptTPS,
            generationTokensPerSecond: avgGenTPS,
            peakMemoryBytes: peakMemoryBytes,
            prefixSnapshotReused: prefixSnapshotReused
        )
    }
}
