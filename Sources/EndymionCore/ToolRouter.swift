import EndymionInference
import EndymionMemory
import EndymionPedagogy
import EndymionTools
import Foundation

// MARK: - Pedagogical Phase <-> Memory/Tool Bridge

extension LearningEventPhase {
    public var pedagogicalPhase: PedagogicalPhase {
        switch self {
        case .warmUpReview: .warmUpReview
        case .diagnosePrior: .diagnosePrior
        case .intuitionAndAnchor: .intuitionAndAnchor
        case .concreteTrace: .concreteTrace
        case .activeCheck: .activeCheck
        case .hintLadder: .hintLadder
        case .repairMisconception: .repairMisconception
        case .formalizeAndName: .formalizeAndName
        case .transferChallenge: .transferChallenge
        case .consolidate: .consolidate
        }
    }
}

extension PedagogicalPhase {
    public var learningEventPhase: LearningEventPhase {
        switch self {
        case .warmUpReview: .warmUpReview
        case .diagnosePrior: .diagnosePrior
        case .intuitionAndAnchor: .intuitionAndAnchor
        case .concreteTrace: .concreteTrace
        case .activeCheck: .activeCheck
        case .hintLadder: .hintLadder
        case .repairMisconception: .repairMisconception
        case .formalizeAndName: .formalizeAndName
        case .transferChallenge: .transferChallenge
        case .consolidate: .consolidate
        }
    }

    /// Snake-case representation matching `concept_node.current_phase` and `LearningEventPhase`.
    public var storageRawValue: String {
        learningEventPhase.rawValue
    }

    public init?(storageRawValue: String) {
        if let eventPhase = LearningEventPhase(rawValue: storageRawValue) {
            self = eventPhase.pedagogicalPhase
        } else if let direct = PedagogicalPhase(rawValue: storageRawValue) {
            self = direct
        } else {
            return nil
        }
    }
}

// MARK: - Tool Execution Outcome & Side Effects

/// Side effect captured when `record_learning_event` succeeds so ``TutorOrchestrator``
/// can advance its pedagogical state machine and coordinate async bookkeeping without
/// double-scheduling FSRS reviews.
public struct RecordedLearningEvent: Sendable, Equatable, Codable {
    public let conceptID: String
    public let phase: LearningEventPhase
    public let outcome: LearningEventOutcome
    public let learnerConfidence: Int?
    public let misconception: String?
    public let analogyThatClicked: String?
    public let fsrsUpdated: Bool

    public init(
        conceptID: String,
        phase: LearningEventPhase,
        outcome: LearningEventOutcome,
        learnerConfidence: Int?,
        misconception: String?,
        analogyThatClicked: String?,
        fsrsUpdated: Bool
    ) {
        self.conceptID = conceptID
        self.phase = phase
        self.outcome = outcome
        self.learnerConfidence = learnerConfidence
        self.misconception = misconception
        self.analogyThatClicked = analogyThatClicked
        self.fsrsUpdated = fsrsUpdated
    }
}

/// Structured outcome returned to the orchestrator and serialized back to the LLM
/// on every tool invocation.
public struct ToolExecutionOutcome: Sendable, Equatable, Codable {
    public let toolName: String
    public let toolCallID: String
    public let succeeded: Bool
    public let retryable: Bool
    public let payloadJSON: String
    public let emittedArtifact: VisualArtifact?
    public let recordedEvent: RecordedLearningEvent?

    public init(
        toolName: String,
        toolCallID: String,
        succeeded: Bool,
        retryable: Bool,
        payloadJSON: String,
        emittedArtifact: VisualArtifact? = nil,
        recordedEvent: RecordedLearningEvent? = nil
    ) {
        self.toolName = toolName
        self.toolCallID = toolCallID
        self.succeeded = succeeded
        self.retryable = retryable
        self.payloadJSON = payloadJSON
        self.emittedArtifact = emittedArtifact
        self.recordedEvent = recordedEvent
    }
}

/// Thread-safe per-turn collector for dual-coding visual artifacts emitted via `emit_visual_artifact`.
public actor VisualArtifactCollector {
    private var items: [VisualArtifact] = []

    public init() {}

    public func append(_ artifact: VisualArtifact) {
        items.append(artifact)
    }

    public func all() -> [VisualArtifact] {
        items
    }
}

// MARK: - ToolRouter

/// Strictly decodes and dispatches all 8 Endymion tutor tools against SQLite (`MemoryStore`),
/// the Seatbelt code verifier (`CodeSnippetVerifier`), opt-in `WebDocsFetcher`,
/// `StudySourceSearching`, and a per-turn ``VisualArtifactCollector``.
///
/// Malformed JSON, unknown keys, offline-mode violations, and validation errors never touch
/// SQLite or throw out of the agent loop; they return structured ``ToolExecutionOutcome``
/// payloads so the LLM can self-correct cleanly.
public struct ToolRouter: Sendable {
    public let memoryStore: MemoryStore
    public let codeVerifier: CodeSnippetVerifier
    public let webDocsFetcher: WebDocsFetcher
    public let studySourceSearcher: any StudySourceSearching
    public let decoder: ToolArgumentDecoder
    public let profileID: String

    public init(
        memoryStore: MemoryStore,
        codeVerifier: CodeSnippetVerifier = CodeSnippetVerifier(),
        webDocsFetcher: WebDocsFetcher = WebDocsFetcher(policy: .offline),
        studySourceSearcher: (any StudySourceSearching)? = nil,
        decoder: ToolArgumentDecoder = ToolArgumentDecoder(),
        profileID: String = LearnerProfile.defaultID
    ) {
        self.memoryStore = memoryStore
        self.codeVerifier = codeVerifier
        self.webDocsFetcher = webDocsFetcher
        self.studySourceSearcher = studySourceSearcher ?? FTSStudySourceSearcher(memoryStore: memoryStore)
        self.decoder = decoder
        self.profileID = profileID
    }

    /// Executes a single ``InferenceToolCall`` under strict schema validation and offline gating.
    public func execute(
        _ call: InferenceToolCall,
        includeOnlineTools: Bool = false,
        artifactCollector: VisualArtifactCollector? = nil,
        fallbackLearnerConfidence: Int? = nil,
        now: Date = Date()
    ) async -> ToolExecutionOutcome {
        let decodedCall: DecodedToolCall
        do {
            decodedCall = try decoder.decodeCall(
                name: call.name,
                argumentsJSON: call.argumentsJSON,
                includeOnlineTools: includeOnlineTools
            )
        } catch let error as ToolArgumentError {
            let isRetryable: Bool
            switch error {
            case .toolDisabledOffline:
                isRetryable = false
            case .unknownTool, .malformedJSON, .notJSONObject, .unknownKeys,
                 .missingRequiredKeys, .invalidEnumValue, .decodingFailed, .validationFailed:
                isRetryable = true
            }
            return failureOutcome(
                call: call,
                retryable: isRetryable,
                code: "invalid_tool_arguments",
                message: error.retryPromptMessage
            )
        } catch {
            return failureOutcome(
                call: call,
                retryable: true,
                code: "tool_decode_error",
                message: error.localizedDescription
            )
        }

        do {
            switch decodedCall {
            case .readLearnerProfile:
                return try executeReadLearnerProfile(call: call, now: now)

            case .updateLearnerPreference(let args):
                return try executeUpdateLearnerPreference(args, call: call, now: now)

            case .getConceptState(let args):
                return try executeGetConceptState(args, call: call, now: now)

            case .recordLearningEvent(let args):
                return try executeRecordLearningEvent(
                    args,
                    call: call,
                    fallbackLearnerConfidence: fallbackLearnerConfidence,
                    now: now
                )

            case .searchStudySources(let args):
                return try await executeSearchStudySources(args, call: call)

            case .emitVisualArtifact(let args):
                return await executeEmitVisualArtifact(
                    args,
                    call: call,
                    artifactCollector: artifactCollector
                )

            case .verifyCodeSnippet(let args):
                return try await executeVerifyCodeSnippet(args, call: call)

            case .fetchLatestDocs(let args):
                return try await executeFetchLatestDocs(
                    args,
                    call: call,
                    includeOnlineTools: includeOnlineTools,
                    now: now
                )
            }
        } catch let error as WebDocsError {
            let retryable: Bool = switch error {
            case .offlineModeEnabled, .disallowedHost, .disallowedScheme:
                false
            case .invalidURL, .dnsResolutionFailed, .tooManyRedirects, .nonHTTPResponse,
                 .httpStatusError, .responseTooLarge, .unsupportedContentType, .emptyContent:
                true
            }
            return failureOutcome(
                call: call,
                retryable: retryable,
                code: "web_docs_error",
                message: error.localizedDescription
            )
        } catch let error as MemoryStoreError {
            let retryable: Bool = switch error {
            case .invalidPreferenceField, .invalidPreferenceValue:
                true
            default:
                false
            }
            return failureOutcome(
                call: call,
                retryable: retryable,
                code: "memory_store_error",
                message: error.localizedDescription
            )
        } catch {
            return failureOutcome(
                call: call,
                retryable: false,
                code: "tool_execution_error",
                message: error.localizedDescription
            )
        }
    }

    // MARK: - Individual Tool Handlers

    private func executeReadLearnerProfile(
        call: InferenceToolCall,
        now: Date
    ) throws -> ToolExecutionOutcome {
        let profile = try memoryStore.fetchOrCreateDefaultProfile(now: now)
        let payload = LearnerProfilePayload(profile: profile)
        return successOutcome(call: call, payload: payload)
    }

    private func executeUpdateLearnerPreference(
        _ args: UpdateLearnerPreferenceArguments,
        call: InferenceToolCall,
        now: Date
    ) throws -> ToolExecutionOutcome {
        let updatedProfile: LearnerProfile

        switch args.field {
        case .effectiveAnalogies:
            var profile = try memoryStore.fetchOrCreateDefaultProfile(now: now)
            let cleanedValue = args.value.trimmingCharacters(in: .whitespacesAndNewlines)
            let cleanedReason = args.reason.trimmingCharacters(in: .whitespacesAndNewlines)
            if !profile.effectiveAnalogies.contains(where: { $0.analogy == cleanedValue }) {
                profile.effectiveAnalogies.append(
                    EffectiveAnalogy(
                        conceptTitle: cleanedReason,
                        anchorDomain: profile.anchorDomains.first ?? "General",
                        analogy: cleanedValue,
                        recordedAt: now
                    )
                )
            }
            profile.updatedAt = now
            try memoryStore.saveProfile(profile)
            updatedProfile = profile

        case .anchorDomains, .abstractionDirection, .pacingMode, .depthTarget, .cognitiveBudget:
            updatedProfile = try memoryStore.updatePreference(
                field: args.field.rawValue,
                value: args.value,
                profileID: profileID,
                now: now
            )
        }

        let payload = UpdatePreferencePayload(
            updated: true,
            field: args.field.rawValue,
            value: args.value,
            reason: args.reason,
            profile: LearnerProfilePayload(profile: updatedProfile)
        )
        return successOutcome(call: call, payload: payload)
    }

    private func executeGetConceptState(
        _ args: GetConceptStateArguments,
        call: InferenceToolCall,
        now: Date
    ) throws -> ToolExecutionOutcome {
        let query = args.conceptQuery.trimmingCharacters(in: .whitespacesAndNewlines)
        var matches: [ConceptNode] = []
        if let exact = try memoryStore.fetchConcept(id: query) {
            matches = [exact]
        } else {
            matches = Array((try memoryStore.searchConcepts(query: query)).prefix(5))
        }

        let dueCards = try memoryStore.dueReviewCards(asOf: now, limit: 5)
        let summaries = try matches.map { concept -> ConceptStateEntry in
            let prereqs = try memoryStore.prerequisites(of: concept.id)
            let dependents = try memoryStore.dependents(of: concept.id)
            let misconceptions = try memoryStore.unresolvedMisconceptions(forConcept: concept.id)
            let reviewCard = try memoryStore.fetchReviewCard(forConcept: concept.id)
            return ConceptStateEntry(
                id: concept.id,
                domain: concept.domain,
                title: concept.title,
                masteryScore: concept.masteryScore,
                calibrationBias: concept.calibrationBias,
                currentPhase: concept.currentPhase,
                summaryInOwnWords: concept.summaryInOwnWords,
                prerequisites: prereqs.map { ConceptRef(id: $0.id, title: $0.title, masteryScore: $0.masteryScore) },
                dependents: dependents.map { ConceptRef(id: $0.id, title: $0.title, masteryScore: $0.masteryScore) },
                unresolvedMisconceptions: misconceptions.map {
                    MisconceptionEntry(
                        id: $0.id,
                        falseBelief: $0.falseBelief,
                        correctiveContrast: $0.correctiveContrast,
                        confidenceAtError: $0.confidenceAtError
                    )
                },
                reviewCard: reviewCard.map(ReviewCardPayload.init)
            )
        }

        let payload = ConceptStatePayload(
            query: query,
            found: !summaries.isEmpty,
            concepts: summaries,
            dueReviewConceptIDs: dueCards.map(\.conceptID)
        )
        return successOutcome(call: call, payload: payload)
    }

    private func executeRecordLearningEvent(
        _ args: RecordLearningEventArguments,
        call: InferenceToolCall,
        fallbackLearnerConfidence: Int?,
        now: Date
    ) throws -> ToolExecutionOutcome {
        let effectiveConfidence = (args.learnerConfidence ?? fallbackLearnerConfidence)
            .map { min(max($0, 1), 3) }
        let conceptID = args.conceptID.trimmingCharacters(in: .whitespacesAndNewlines)
        var concept = try memoryStore.fetchConcept(id: conceptID) ?? ConceptNode(
            id: conceptID,
            domain: "general",
            title: Self.humanizedConceptTitle(from: conceptID),
            masteryScore: 0.0,
            calibrationBias: 0.0,
            currentPhase: args.phase.rawValue,
            lastSeenAt: now
        )

        let delta: Double = switch args.outcome {
        case .correct:
            (args.phase == .transferChallenge || args.phase == .consolidate) ? 0.20 : 0.15
        case .partial:
            0.05
        case .incorrect:
            -0.10
        case .misconception:
            -0.15
        case .skipped:
            0.0
        }
        concept.masteryScore = min(max(concept.masteryScore + delta, 0.0), 1.0)
        concept.currentPhase = args.phase.rawValue
        concept.lastSeenAt = now
        try memoryStore.upsertConcept(concept)

        var misconceptionLogged = false
        if args.outcome == .misconception || args.misconception != nil {
            let belief = args.misconception?.trimmingCharacters(in: .whitespacesAndNewlines)
                ?? "Misconception detected during \(args.phase.rawValue)"
            let log = MisconceptionLog(
                conceptID: concept.id,
                falseBelief: belief,
                correctiveContrast: "Contrast case scheduled for repair",
                confidenceAtError: effectiveConfidence ?? 2,
                resolved: false,
                recordedAt: now
            )
            try memoryStore.recordMisconception(log)
            misconceptionLogged = true
        }

        var analogyRecorded = false
        if let rawAnalogy = args.analogyThatClicked?.trimmingCharacters(in: .whitespacesAndNewlines),
           !rawAnalogy.isEmpty
        {
            var profile = try memoryStore.fetchOrCreateDefaultProfile(now: now)
            if !profile.effectiveAnalogies.contains(where: { $0.analogy == rawAnalogy && $0.conceptTitle == concept.title }) {
                profile.effectiveAnalogies.append(
                    EffectiveAnalogy(
                        conceptTitle: concept.title,
                        anchorDomain: profile.anchorDomains.first ?? "General",
                        analogy: rawAnalogy,
                        recordedAt: now
                    )
                )
                profile.updatedAt = now
                try memoryStore.saveProfile(profile)
            }
            analogyRecorded = true
        }

        var scheduleResult: FSRSScheduleResult? = nil
        if args.outcome != .skipped {
            let rating: FSRSRating = Self.fsrsRating(
                for: args.outcome,
                phase: args.phase,
                confidence: effectiveConfidence
            )
            let isHighConfidenceError = (args.outcome == .incorrect || args.outcome == .misconception)
                && effectiveConfidence == 3
            scheduleResult = try memoryStore.recordReview(
                conceptID: concept.id,
                rating: rating,
                now: now,
                highConfidenceError: isHighConfidenceError
            )
        }

        let payload = RecordLearningEventPayload(
            recorded: true,
            conceptID: concept.id,
            phase: args.phase.rawValue,
            outcome: args.outcome.rawValue,
            masteryScore: concept.masteryScore,
            misconceptionLogged: misconceptionLogged,
            analogyRecorded: analogyRecorded,
            reviewCard: scheduleResult.map { ReviewCardPayload($0.card) },
            nextIntervalDays: scheduleResult?.intervalDays
        )

        let sideEffect = RecordedLearningEvent(
            conceptID: concept.id,
            phase: args.phase,
            outcome: args.outcome,
            learnerConfidence: effectiveConfidence,
            misconception: args.misconception,
            analogyThatClicked: args.analogyThatClicked,
            fsrsUpdated: scheduleResult != nil
        )

        return successOutcome(call: call, payload: payload, recordedEvent: sideEffect)
    }

    private func executeSearchStudySources(
        _ args: SearchStudySourcesArguments,
        call: InferenceToolCall
    ) async throws -> ToolExecutionOutcome {
        let citations = try await studySourceSearcher.search(
            query: args.query,
            domain: args.domain,
            toolVersion: args.toolVersion,
            topK: args.topK
        )
        let payload = SearchStudySourcesPayload(
            query: args.query,
            resultCount: citations.count,
            citations: citations
        )
        return successOutcome(call: call, payload: payload)
    }

    private func executeEmitVisualArtifact(
        _ args: EmitVisualArtifactArguments,
        call: InferenceToolCall,
        artifactCollector: VisualArtifactCollector?
    ) async -> ToolExecutionOutcome {
        let artifact = args.artifact
        if let artifactCollector {
            await artifactCollector.append(artifact)
        }
        let payload = EmitVisualArtifactPayload(
            emitted: true,
            kind: artifact.kind.rawValue,
            title: artifact.title
        )
        return successOutcome(call: call, payload: payload, emittedArtifact: artifact)
    }

    private func executeVerifyCodeSnippet(
        _ args: VerifyCodeSnippetArguments,
        call: InferenceToolCall
    ) async throws -> ToolExecutionOutcome {
        let result = try await codeVerifier.verify(args)
        let payload = VerifyCodeSnippetPayload(result: result)
        return successOutcome(call: call, payload: payload)
    }

    private func executeFetchLatestDocs(
        _ args: FetchLatestDocsArguments,
        call: InferenceToolCall,
        includeOnlineTools: Bool,
        now: Date
    ) async throws -> ToolExecutionOutcome {
        guard includeOnlineTools, webDocsFetcher.policy.allowOnlineDocs else {
            throw WebDocsError.offlineModeEnabled
        }
        let fetched = try await webDocsFetcher.fetch(args, now: now)
        let documentID = try await studySourceSearcher.indexFetchedDoc(fetched)
        let excerpt = String(fetched.content.prefix(1_200))
        let payload = FetchLatestDocsPayload(
            cached: true,
            documentID: documentID,
            title: fetched.title ?? "\(fetched.toolName) \(fetched.toolVersion)",
            finalURL: fetched.finalURL.absoluteString,
            toolName: fetched.toolName,
            toolVersion: fetched.toolVersion,
            contentSHA256: fetched.contentSHA256,
            excerpt: excerpt
        )
        return successOutcome(call: call, payload: payload)
    }

    // MARK: - Helpers

    private static func fsrsRating(
        for outcome: LearningEventOutcome,
        phase: LearningEventPhase,
        confidence: Int?
    ) -> FSRSRating {
        switch outcome {
        case .incorrect, .misconception:
            return .again
        case .partial:
            return .hard
        case .skipped:
            return .hard
        case .correct:
            if phase == .hintLadder || phase == .repairMisconception {
                return .hard
            }
            if confidence == 1 {
                return .hard
            }
            if confidence == 3 {
                return .easy
            }
            return .good
        }
    }

    private static func humanizedConceptTitle(from conceptID: String) -> String {
        let parts = conceptID
            .replacingOccurrences(of: "_", with: " ")
            .replacingOccurrences(of: "-", with: " ")
            .split(whereSeparator: \.isWhitespace)
            .map { word in
                word.prefix(1).uppercased() + word.dropFirst()
            }
        return parts.isEmpty ? conceptID : parts.joined(separator: " ")
    }

    private func successOutcome<T: Encodable>(
        call: InferenceToolCall,
        payload: T,
        emittedArtifact: VisualArtifact? = nil,
        recordedEvent: RecordedLearningEvent? = nil
    ) -> ToolExecutionOutcome {
        ToolExecutionOutcome(
            toolName: call.name,
            toolCallID: call.id,
            succeeded: true,
            retryable: false,
            payloadJSON: Self.encodeJSON(payload),
            emittedArtifact: emittedArtifact,
            recordedEvent: recordedEvent
        )
    }

    private func failureOutcome(
        call: InferenceToolCall,
        retryable: Bool,
        code: String,
        message: String
    ) -> ToolExecutionOutcome {
        let payload = ToolErrorPayload(
            error: true,
            code: code,
            retryable: retryable,
            message: message
        )
        return ToolExecutionOutcome(
            toolName: call.name,
            toolCallID: call.id,
            succeeded: false,
            retryable: retryable,
            payloadJSON: Self.encodeJSON(payload)
        )
    }

    private static func encodeJSON<T: Encodable>(_ value: T) -> String {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        encoder.dateEncodingStrategy = .custom { date, encoder in
            var container = encoder.singleValueContainer()
            try container.encode(
                date.formatted(Date.ISO8601FormatStyle(includingFractionalSeconds: true))
            )
        }
        guard let data = try? encoder.encode(value),
              let string = String(data: data, encoding: .utf8)
        else {
            return #"{"error":true,"message":"Failed to encode tool output."}"#
        }
        return string
    }
}

// MARK: - Structured JSON Payloads

private struct ToolErrorPayload: Encodable {
    let error: Bool
    let code: String
    let retryable: Bool
    let message: String
}

private struct LearnerProfilePayload: Encodable {
    let id: String
    let anchorDomains: [String]
    let abstractionDirection: String
    let pacingMode: String
    let depthTarget: String
    let cognitiveBudget: String
    let effectiveAnalogies: [EffectiveAnalogy]

    enum CodingKeys: String, CodingKey {
        case id
        case anchorDomains = "anchor_domains"
        case abstractionDirection = "abstraction_direction"
        case pacingMode = "pacing_mode"
        case depthTarget = "depth_target"
        case cognitiveBudget = "cognitive_budget"
        case effectiveAnalogies = "effective_analogies"
    }

    init(profile: LearnerProfile) {
        self.id = profile.id
        self.anchorDomains = profile.anchorDomains
        self.abstractionDirection = profile.abstractionDirection.rawValue
        self.pacingMode = profile.pacingMode.rawValue
        self.depthTarget = profile.depthTarget.rawValue
        self.cognitiveBudget = profile.cognitiveBudget.rawValue
        self.effectiveAnalogies = profile.effectiveAnalogies
    }
}

private struct UpdatePreferencePayload: Encodable {
    let updated: Bool
    let field: String
    let value: String
    let reason: String
    let profile: LearnerProfilePayload
}

private struct ConceptRef: Encodable {
    let id: String
    let title: String
    let masteryScore: Double

    enum CodingKeys: String, CodingKey {
        case id
        case title
        case masteryScore = "mastery_score"
    }
}

private struct MisconceptionEntry: Encodable {
    let id: String
    let falseBelief: String
    let correctiveContrast: String
    let confidenceAtError: Int

    enum CodingKeys: String, CodingKey {
        case id
        case falseBelief = "false_belief"
        case correctiveContrast = "corrective_contrast"
        case confidenceAtError = "confidence_at_error"
    }
}

private struct ReviewCardPayload: Encodable {
    let id: String
    let conceptID: String
    let stability: Double
    let difficulty: Double
    let reps: Int
    let lapses: Int
    let dueAt: Date

    enum CodingKeys: String, CodingKey {
        case id
        case conceptID = "concept_id"
        case stability
        case difficulty
        case reps
        case lapses
        case dueAt = "due_at"
    }

    init(_ card: ReviewCard) {
        self.id = card.id
        self.conceptID = card.conceptID
        self.stability = card.fsrsStability
        self.difficulty = card.fsrsDifficulty
        self.reps = card.reps
        self.lapses = card.lapses
        self.dueAt = card.dueAt
    }
}

private struct ConceptStateEntry: Encodable {
    let id: String
    let domain: String
    let title: String
    let masteryScore: Double
    let calibrationBias: Double
    let currentPhase: String
    let summaryInOwnWords: String?
    let prerequisites: [ConceptRef]
    let dependents: [ConceptRef]
    let unresolvedMisconceptions: [MisconceptionEntry]
    let reviewCard: ReviewCardPayload?

    enum CodingKeys: String, CodingKey {
        case id
        case domain
        case title
        case masteryScore = "mastery_score"
        case calibrationBias = "calibration_bias"
        case currentPhase = "current_phase"
        case summaryInOwnWords = "summary_in_own_words"
        case prerequisites
        case dependents
        case unresolvedMisconceptions = "unresolved_misconceptions"
        case reviewCard = "review_card"
    }
}

private struct ConceptStatePayload: Encodable {
    let query: String
    let found: Bool
    let concepts: [ConceptStateEntry]
    let dueReviewConceptIDs: [String]

    enum CodingKeys: String, CodingKey {
        case query
        case found
        case concepts
        case dueReviewConceptIDs = "due_review_concept_ids"
    }
}

private struct RecordLearningEventPayload: Encodable {
    let recorded: Bool
    let conceptID: String
    let phase: String
    let outcome: String
    let masteryScore: Double
    let misconceptionLogged: Bool
    let analogyRecorded: Bool
    let reviewCard: ReviewCardPayload?
    let nextIntervalDays: Double?

    enum CodingKeys: String, CodingKey {
        case recorded
        case conceptID = "concept_id"
        case phase
        case outcome
        case masteryScore = "mastery_score"
        case misconceptionLogged = "misconception_logged"
        case analogyRecorded = "analogy_recorded"
        case reviewCard = "review_card"
        case nextIntervalDays = "next_interval_days"
    }
}

private struct SearchStudySourcesPayload: Encodable {
    let query: String
    let resultCount: Int
    let citations: [StudySourceCitation]

    enum CodingKeys: String, CodingKey {
        case query
        case resultCount = "result_count"
        case citations
    }
}

private struct EmitVisualArtifactPayload: Encodable {
    let emitted: Bool
    let kind: String
    let title: String
}

private struct VerifyCodeSnippetPayload: Encodable {
    let language: String
    let succeeded: Bool
    let timedOut: Bool
    let compileExitCode: Int32?
    let runExitCode: Int32?
    let stdout: String
    let stderr: String
    let expectedOutputMatched: Bool?
    let durationSeconds: Double

    enum CodingKeys: String, CodingKey {
        case language
        case succeeded
        case timedOut = "timed_out"
        case compileExitCode = "compile_exit_code"
        case runExitCode = "run_exit_code"
        case stdout
        case stderr
        case expectedOutputMatched = "expected_output_matched"
        case durationSeconds = "duration_seconds"
    }

    init(result: CodeVerificationResult) {
        self.language = result.language.rawValue
        self.succeeded = result.succeeded
        self.timedOut = result.timedOut
        self.compileExitCode = result.compileExitCode
        self.runExitCode = result.runExitCode
        self.stdout = result.stdout
        self.stderr = result.stderr
        self.expectedOutputMatched = result.expectedOutputMatched
        self.durationSeconds = result.durationSeconds
    }
}

private struct FetchLatestDocsPayload: Encodable {
    let cached: Bool
    let documentID: String
    let title: String
    let finalURL: String
    let toolName: String
    let toolVersion: String
    let contentSHA256: String
    let excerpt: String

    enum CodingKeys: String, CodingKey {
        case cached
        case documentID = "document_id"
        case title
        case finalURL = "final_url"
        case toolName = "tool_name"
        case toolVersion = "tool_version"
        case contentSHA256 = "content_sha256"
        case excerpt
    }
}
