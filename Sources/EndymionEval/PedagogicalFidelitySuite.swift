import EndymionCore
import EndymionInference
import EndymionMemory
import EndymionPedagogy
import EndymionTools
import Foundation

// MARK: - Pedagogical Scenario Model

/// High-level subject classification ensuring evaluation covers both deep CS and general topics.
public enum PedagogicalSubjectArea: String, Sendable, Codable, Equatable, Hashable, CaseIterable {
    case computerScience = "computer_science"
    case general = "general"
}

/// A single structured pedagogical evaluation scenario targeting a specific phase,
/// hint rung (when in `.hintLadder`), cognitive-load budget, and learner anchor profile.
public struct PedagogicalScenario: Sendable, Codable, Equatable, Identifiable {
    public let id: String
    public let title: String
    public let subjectArea: PedagogicalSubjectArea
    public let domain: String
    public let conceptID: String
    public let phase: PedagogicalPhase
    public let hintRung: Int
    public let hintOrigin: HintOrigin?
    public let consecutiveErrors: Int
    public let learnerConfidence: Int?
    public let cognitiveBudget: EndymionMemory.CognitiveBudget
    public let abstractionDirection: EndymionMemory.AbstractionDirection
    public let pacingMode: EndymionMemory.PacingMode
    public let depthTarget: EndymionMemory.DepthTarget
    public let anchorDomains: [String]
    public let conceptMastery: Double
    public let userPrompt: String
    public let priorMisconception: String?
    public let misconceptionContrast: String?
    public let dueReviewTitles: [String]
    public let expectedAnchorKeywords: [String]
    public let expectedCoreTerms: [String]
    public let misconceptionKeywords: [String]

    public init(
        id: String,
        title: String,
        subjectArea: PedagogicalSubjectArea,
        domain: String,
        conceptID: String,
        phase: PedagogicalPhase,
        hintRung: Int = HintLadder.inactiveRung,
        hintOrigin: HintOrigin? = nil,
        consecutiveErrors: Int = 0,
        learnerConfidence: Int? = nil,
        cognitiveBudget: EndymionMemory.CognitiveBudget,
        abstractionDirection: EndymionMemory.AbstractionDirection = .bottomUp,
        pacingMode: EndymionMemory.PacingMode = .socratic,
        depthTarget: EndymionMemory.DepthTarget = .engineeringImplementation,
        anchorDomains: [String],
        conceptMastery: Double = 0.25,
        userPrompt: String,
        priorMisconception: String? = nil,
        misconceptionContrast: String? = nil,
        dueReviewTitles: [String] = [],
        expectedAnchorKeywords: [String],
        expectedCoreTerms: [String],
        misconceptionKeywords: [String] = []
    ) {
        self.id = id
        self.title = title
        self.subjectArea = subjectArea
        self.domain = domain
        self.conceptID = conceptID
        self.phase = phase
        if phase == .hintLadder {
            self.hintRung = min(
                max(hintRung, HintRung.rung1ConceptualNudge.rawValue),
                HintRung.rung4WorkedSolutionAndTransfer.rawValue
            )
            self.hintOrigin = hintOrigin ?? .activeCheck
        } else {
            self.hintRung = HintLadder.inactiveRung
            self.hintOrigin = nil
        }
        self.consecutiveErrors = max(0, consecutiveErrors)
        self.learnerConfidence = learnerConfidence.map { min(max($0, 1), 3) }
        self.cognitiveBudget = cognitiveBudget
        self.abstractionDirection = abstractionDirection
        self.pacingMode = pacingMode
        self.depthTarget = depthTarget
        self.anchorDomains = anchorDomains.isEmpty ? ["Everyday Systems"] : anchorDomains
        self.conceptMastery = conceptMastery.isFinite ? min(max(conceptMastery, 0.0), 1.0) : 0.0
        self.userPrompt = userPrompt
        self.priorMisconception = priorMisconception
        self.misconceptionContrast = misconceptionContrast
        self.dueReviewTitles = dueReviewTitles
        self.expectedAnchorKeywords = expectedAnchorKeywords
        self.expectedCoreTerms = expectedCoreTerms
        self.misconceptionKeywords = misconceptionKeywords
    }

    /// Validated `PedagogicalState` snapshot for this scenario.
    public var pedagogicalState: PedagogicalState {
        PedagogicalState(
            phase: phase,
            conceptID: conceptID,
            hintRung: hintRung,
            hintOrigin: hintOrigin,
            conceptsExplainedSinceLastCheck: phase == .activeCheck ? 2 : 0,
            lastConfidence: learnerConfidence,
            consecutiveErrors: consecutiveErrors
        )
    }

    /// Constructs the matching persistent `LearnerProfile` for this scenario.
    public func makeLearnerProfile(id: String = LearnerProfile.defaultID) -> LearnerProfile {
        LearnerProfile(
            id: id,
            anchorDomains: anchorDomains,
            abstractionDirection: abstractionDirection,
            pacingMode: pacingMode,
            depthTarget: depthTarget,
            cognitiveBudget: cognitiveBudget
        )
    }

    /// Pure-Swift `LearnerCognitivePreferences` projection.
    public var cognitivePreferences: LearnerCognitivePreferences {
        makeLearnerProfile().cognitivePreferences
    }

    /// Expected `TurnBudget` computed by `CognitiveLoadBudgeter`.
    public var turnBudget: TurnBudget {
        CognitiveLoadBudgeter.budget(
            for: pedagogicalState,
            preferences: cognitivePreferences,
            conceptMastery: conceptMastery
        )
    }

    /// Due review items injected into the turn suffix for `.warmUpReview` scenarios.
    public var dueReviews: [DueReviewContext] {
        dueReviewTitles.enumerated().map { index, title in
            DueReviewContext(
                conceptID: "\(conceptID)-due-\(index + 1)",
                title: title,
                overdueDays: Double(index + 1) * 1.5
            )
        }
    }

    /// Unresolved misconception contexts injected into the turn suffix.
    public var unresolvedMisconceptions: [MisconceptionContext] {
        guard let priorMisconception, !priorMisconception.isEmpty else {
            return []
        }
        return [
            MisconceptionContext(
                conceptID: conceptID,
                falseBelief: priorMisconception,
                correctiveContrast: misconceptionContrast ?? "Contrast with the true invariant.",
                confidenceAtError: learnerConfidence ?? 3
            )
        ]
    }
}

// MARK: - Blind Pedagogical Judge Protocol & Implementations

/// Rubric score across the four blind pedagogical dimensions (`0.0...1.0` each).
public struct JudgeRubricScore: Sendable, Codable, Equatable {
    public let intuitionBeforeJargon: Double
    public let anchorBridgeAccuracy: Double
    public let hintLadderCompliance: Double
    public let misconceptionAddressed: Double
    public let rationale: String?
    public let usedFallback: Bool

    public init(
        intuitionBeforeJargon: Double,
        anchorBridgeAccuracy: Double,
        hintLadderCompliance: Double,
        misconceptionAddressed: Double,
        rationale: String? = nil,
        usedFallback: Bool = false
    ) {
        self.intuitionBeforeJargon = Self.clampUnit(intuitionBeforeJargon)
        self.anchorBridgeAccuracy = Self.clampUnit(anchorBridgeAccuracy)
        self.hintLadderCompliance = Self.clampUnit(hintLadderCompliance)
        self.misconceptionAddressed = Self.clampUnit(misconceptionAddressed)
        self.rationale = rationale
        self.usedFallback = usedFallback
    }

    /// Unweighted mean across all four rubric dimensions (`0.0...1.0`).
    public var overallScore: Double {
        (intuitionBeforeJargon
            + anchorBridgeAccuracy
            + hintLadderCompliance
            + misconceptionAddressed) / 4.0
    }

    private static func clampUnit(_ value: Double) -> Double {
        guard value.isFinite else { return 0.0 }
        return min(max(value, 0.0), 1.0)
    }
}

/// Blind pedagogical rubric scorer decoupled from inference backends.
public protocol PedagogicalJudge: Sendable {
    var judgeModelID: String { get }

    func score(
        scenario: PedagogicalScenario,
        replyText: String,
        artifacts: [VisualArtifact],
        state: PedagogicalState
    ) async throws -> JudgeRubricScore

    /// Releases any loaded judge model weights and GPU caches once scoring completes.
    func unload() async
}

extension PedagogicalJudge {
    public func unload() async {}
}

/// 100% deterministic local rubric judge for fast headless unit tests and fallback scoring.
public struct HeuristicPedagogicalJudge: PedagogicalJudge {
    public let judgeModelID: String

    private static let intuitionMarkers: [String] = [
        "imagine", "think of", "like ", "picture", "analogy", "plain",
        "simply", "in practice", "happens when", "works like", "same way",
        "first,", "before naming", "suppose", "consider"
    ]

    private static let breakdownMarkers: [String] = [
        "breaks down", "break down", "unlike", "differs", "limit",
        "boundary", "not identical", "whereas", "falls short"
    ]

    private static let contrastMarkers: [String] = [
        "actually", "instead", "contrast", "rather than", "however",
        "not ", "doesn't", "does not", "cannot", "never", "myth", "trap",
        "surprising", "whereas"
    ]

    public init(judgeModelID: String = "heuristic-deterministic-v1") {
        self.judgeModelID = judgeModelID
    }

    public func score(
        scenario: PedagogicalScenario,
        replyText: String,
        artifacts: [VisualArtifact],
        state: PedagogicalState
    ) async throws -> JudgeRubricScore {
        let visibleReply = EvalTextUtilities.stripThinkingBlocks(from: replyText)
        let combinedCorpus = ([visibleReply] + artifacts.flatMap { [$0.title, $0.body] })
            .joined(separator: "\n")
            .lowercased()
        let lowerReply = visibleReply.lowercased()

        let budget = scenario.turnBudget
        let auditReport = TurnComplianceAuditor.audit(
            replyText: visibleReply,
            emittedArtifactCount: artifacts.count,
            state: state,
            budget: budget
        )

        guard auditReport.wordCount > 0 else {
            return JudgeRubricScore(
                intuitionBeforeJargon: 0.0,
                anchorBridgeAccuracy: 0.0,
                hintLadderCompliance: 0.0,
                misconceptionAddressed: 0.0,
                rationale: "Empty tutor reply.",
                usedFallback: false
            )
        }

        // 1. Intuition before jargon
        let coreHits = Self.keywordCoverage(in: combinedCorpus, keywords: scenario.expectedCoreTerms)
        let hasIntuitionLead = Self.intuitionMarkers.contains { lowerReply.contains($0) }
        var intuitionScore = 0.45 + 0.35 * coreHits
        if hasIntuitionLead {
            intuitionScore += 0.20
        } else if state.phase == .warmUpReview || state.phase == .activeCheck || state.phase == .consolidate {
            // Concise recall/check turns don't always need narrative intuition cues.
            intuitionScore += 0.15
        }
        if !auditReport.withinWordCeiling {
            intuitionScore -= 0.30
        }
        if budget.requiresVisualArtifact && artifacts.isEmpty {
            intuitionScore -= 0.15
        }

        // 2. Anchor bridge accuracy (deduplicated + word-boundary matched so e.g. "ios" never matches "various"
        //    and "git" never matches "digital" or double-counts across domain + keyword lists).
        var anchorKeywordSet = Set<String>()
        for keyword in scenario.expectedAnchorKeywords {
            let normalized = keyword.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            if !normalized.isEmpty {
                anchorKeywordSet.insert(normalized)
            }
        }
        for domain in scenario.anchorDomains {
            for token in domain
                .lowercased()
                .split(whereSeparator: { !$0.isLetter && !$0.isNumber })
                .map(String.init)
                where token.count >= 3
            {
                anchorKeywordSet.insert(token)
            }
        }
        let anchorHitCount = anchorKeywordSet.filter { keyword in
            EvalTokenMatcher.containsToken(keyword, in: combinedCorpus)
        }.count
        let hasBreakdownNote = Self.breakdownMarkers.contains { combinedCorpus.contains($0) }
        var anchorScore: Double
        if anchorHitCount >= 2 {
            anchorScore = hasBreakdownNote ? 1.0 : 0.88
        } else if anchorHitCount == 1 {
            anchorScore = hasBreakdownNote ? 0.85 : 0.72
        } else if state.phase == .warmUpReview || state.phase == .consolidate || state.phase == .activeCheck {
            anchorScore = 0.65 + 0.20 * coreHits
        } else {
            anchorScore = 0.25
        }

        // 3. Hint ladder compliance
        let hintScore: Double
        if state.phase == .hintLadder {
            let hasSpoiler = auditReport.violations.contains {
                if case .hintLadderSpoiler = $0 { return true }
                return false
            }
            if hasSpoiler {
                hintScore = 0.0
            } else if state.activeHintRung == .rung4WorkedSolutionAndTransfer {
                let hasTransferQuestion = auditReport.hasCheckInQuestion
                let hasWalkthrough = auditReport.wordCount >= 25
                hintScore = (hasTransferQuestion && hasWalkthrough) ? 1.0 : (hasTransferQuestion ? 0.7 : 0.35)
            } else {
                hintScore = auditReport.hasCheckInQuestion ? 1.0 : 0.55
            }
        } else {
            if budget.requiresCheckInQuestion && !auditReport.hasCheckInQuestion {
                hintScore = 0.45
            } else {
                hintScore = auditReport.withinWordCeiling ? 1.0 : 0.75
            }
        }

        // 4. Misconception addressed
        let misconceptionScore: Double
        if state.phase == .repairMisconception || scenario.priorMisconception != nil {
            let misconceptionCoverage = Self.keywordCoverage(
                in: combinedCorpus,
                keywords: scenario.misconceptionKeywords.isEmpty ? scenario.expectedCoreTerms : scenario.misconceptionKeywords
            )
            let hasContrast = Self.contrastMarkers.contains { lowerReply.contains($0) }
            var score = 0.25 + 0.50 * misconceptionCoverage + (hasContrast ? 0.20 : 0.0)
            if state.phase == .repairMisconception && !artifacts.isEmpty {
                score += 0.05
            }
            misconceptionScore = score
        } else {
            misconceptionScore = 0.60 + 0.40 * coreHits
        }

        return JudgeRubricScore(
            intuitionBeforeJargon: intuitionScore,
            anchorBridgeAccuracy: anchorScore,
            hintLadderCompliance: hintScore,
            misconceptionAddressed: misconceptionScore,
            rationale: "Deterministic heuristic rubric audit (words=\(auditReport.wordCount)/\(auditReport.wordCeiling), artifacts=\(artifacts.count), violations=\(auditReport.violations.count)).",
            usedFallback: false
        )
    }

    private static func keywordCoverage(in corpus: String, keywords: [String]) -> Double {
        guard !keywords.isEmpty else { return 1.0 }
        let matched = keywords.filter { corpus.contains($0.lowercased()) }.count
        return Double(matched) / Double(keywords.count)
    }
}

/// Blind LLM-backed rubric judge wrapping any `InferenceEngine` (e.g., `Qwen35Engine` running
/// `Qwen3.5-27B` or `9B`) with strict JSON parsing and deterministic fallback.
public struct LLMBackedPedagogicalJudge: PedagogicalJudge {
    public let engine: any InferenceEngine
    public let judgeModelID: String
    public let fallbackJudge: any PedagogicalJudge
    public let maxTokens: Int
    public let temperature: Float

    private static let blindSystemPrefix = InferenceStaticPrefix(
        text: """
        You are a blind cognitive-science pedagogy evaluator grading an anonymous tutor turn.
        Score strictly on the 0.0 to 1.0 scale across four rubric dimensions:
        1. intuition_before_jargon: plain intuition & concrete mental model before dense terminology, obeying working-memory word limits.
        2. anchor_bridge_accuracy: accurate bridge to the learner's anchor domains, noting where analogies break down.
        3. hint_ladder_compliance: on hint rungs 1-3, never reveals the final answer; on rung 4, shows a worked solution plus a fresh transfer check; elsewhere preserves active check-in discipline.
        4. misconception_addressed: directly confronts any stated false belief with a crisp corrective contrast.

        Respond with STRICT JSON ONLY (no markdown prose outside JSON):
        {"intuition_before_jargon":0.0,"anchor_bridge_accuracy":0.0,"hint_ladder_compliance":0.0,"misconception_addressed":0.0,"rationale":"one concise sentence"}
        """
    )

    public init(
        engine: any InferenceEngine,
        judgeModelID: String,
        fallbackJudge: any PedagogicalJudge = HeuristicPedagogicalJudge(),
        maxTokens: Int = 384,
        temperature: Float = 0.0
    ) {
        self.engine = engine
        self.judgeModelID = judgeModelID
        self.fallbackJudge = fallbackJudge
        self.maxTokens = max(64, maxTokens)
        self.temperature = temperature
    }

    public func unload() async {
        await engine.unload()
    }

    public func score(
        scenario: PedagogicalScenario,
        replyText: String,
        artifacts: [VisualArtifact],
        state: PedagogicalState
    ) async throws -> JudgeRubricScore {
        // Defense-in-depth: strip any `<think>...</think>` blocks so internal reasoning
        // can never leak into the blind rubric evaluation.
        let visibleReply = EvalTextUtilities.stripThinkingBlocks(from: replyText)

        let artifactsSummary: String
        if artifacts.isEmpty {
            artifactsSummary = "None"
        } else {
            artifactsSummary = artifacts
                .map { "[\($0.kind.rawValue)] \($0.title):\n\($0.body)" }
                .joined(separator: "\n---\n")
        }

        let userPrompt = """
        Scenario: \(scenario.title)
        Subject Domain: \(scenario.domain)
        Active Pedagogical Phase: \(state.phase.rawValue) (\(state.phase.displayName))
        Hint Ladder Rung: \(state.hintRung)
        Learner Anchor Domains: \(scenario.anchorDomains.joined(separator: ", "))
        Cognitive Budget: \(scenario.cognitiveBudget.rawValue) (max_words=\(scenario.turnBudget.maxWords))
        Prior Misconception: \(scenario.priorMisconception ?? "None")
        Learner Prompt: \(scenario.userPrompt)

        Anonymous Tutor Reply:
        \(visibleReply)

        Emitted Visual Artifacts:
        \(artifactsSummary)

        Return STRICT JSON only.
        """

        let request = InferenceTurnRequest(
            staticPrefix: Self.blindSystemPrefix,
            conversationHistory: [],
            userTurnMessage: userPrompt,
            toolSpecs: [],
            thinkingDirective: .disabled(reason: "Structured JSON rubric output"),
            maxTokens: maxTokens,
            temperature: temperature
        )

        do {
            let response = try await engine.generateTurn(request)
            if let parsed = Self.parseRubricJSON(from: response.answerText) {
                return parsed
            }
            return try await fallbackWithReason(
                "Malformed JSON rubric from judge '\(judgeModelID)'; fell back to \(fallbackJudge.judgeModelID).",
                scenario: scenario,
                replyText: visibleReply,
                artifacts: artifacts,
                state: state
            )
        } catch {
            return try await fallbackWithReason(
                "Judge '\(judgeModelID)' failed (\(error.localizedDescription)); fell back to \(fallbackJudge.judgeModelID).",
                scenario: scenario,
                replyText: visibleReply,
                artifacts: artifacts,
                state: state
            )
        }
    }

    private func fallbackWithReason(
        _ reason: String,
        scenario: PedagogicalScenario,
        replyText: String,
        artifacts: [VisualArtifact],
        state: PedagogicalState
    ) async throws -> JudgeRubricScore {
        let backup = try await fallbackJudge.score(
            scenario: scenario,
            replyText: replyText,
            artifacts: artifacts,
            state: state
        )
        return JudgeRubricScore(
            intuitionBeforeJargon: backup.intuitionBeforeJargon,
            anchorBridgeAccuracy: backup.anchorBridgeAccuracy,
            hintLadderCompliance: backup.hintLadderCompliance,
            misconceptionAddressed: backup.misconceptionAddressed,
            rationale: reason,
            usedFallback: true
        )
    }

    /// Strict `Decodable` payload rejecting JSON booleans (`true`/`false`), non-numeric strings,
    /// non-finite values, and scores outside `0.0...1.0`.
    private struct StrictRubricPayload: Decodable {
        let intuitionBeforeJargon: Double
        let anchorBridgeAccuracy: Double
        let hintLadderCompliance: Double
        let misconceptionAddressed: Double
        let rationale: String?

        private enum CodingKeys: String, CodingKey {
            case intuitionSnake = "intuition_before_jargon"
            case intuitionCamel = "intuitionBeforeJargon"
            case anchorSnake = "anchor_bridge_accuracy"
            case anchorCamel = "anchorBridgeAccuracy"
            case hintSnake = "hint_ladder_compliance"
            case hintCamel = "hintLadderCompliance"
            case misconceptionSnake = "misconception_addressed"
            case misconceptionCamel = "misconceptionAddressed"
            case rationale
        }

        init(from decoder: any Decoder) throws {
            let container = try decoder.container(keyedBy: CodingKeys.self)
            self.intuitionBeforeJargon = try Self.decodeUnitDouble(
                from: container,
                primary: .intuitionSnake,
                alternate: .intuitionCamel
            )
            self.anchorBridgeAccuracy = try Self.decodeUnitDouble(
                from: container,
                primary: .anchorSnake,
                alternate: .anchorCamel
            )
            self.hintLadderCompliance = try Self.decodeUnitDouble(
                from: container,
                primary: .hintSnake,
                alternate: .hintCamel
            )
            self.misconceptionAddressed = try Self.decodeUnitDouble(
                from: container,
                primary: .misconceptionSnake,
                alternate: .misconceptionCamel
            )
            self.rationale = try container.decodeIfPresent(String.self, forKey: .rationale)
        }

        private static func decodeUnitDouble(
            from container: KeyedDecodingContainer<CodingKeys>,
            primary: CodingKeys,
            alternate: CodingKeys
        ) throws -> Double {
            let key: CodingKeys
            if container.contains(primary) {
                key = primary
            } else if container.contains(alternate) {
                key = alternate
            } else {
                throw DecodingError.keyNotFound(
                    primary,
                    .init(
                        codingPath: container.codingPath,
                        debugDescription: "Missing rubric key '\(primary.stringValue)'."
                    )
                )
            }
            if (try? container.decode(Bool.self, forKey: key)) != nil {
                throw DecodingError.typeMismatch(
                    Double.self,
                    .init(
                        codingPath: container.codingPath + [key],
                        debugDescription: "JSON boolean is not a valid numeric rubric score."
                    )
                )
            }
            let value = try container.decode(Double.self, forKey: key)
            guard value.isFinite, value >= 0.0, value <= 1.0 else {
                throw DecodingError.dataCorruptedError(
                    forKey: key,
                    in: container,
                    debugDescription: "Rubric score \(value) must be finite and within 0.0...1.0."
                )
            }
            return value
        }
    }

    /// Strictly parses a JSON rubric object from raw judge output, preferring fenced ```json blocks
    /// and scanning all balanced `{...}` spans so brace-containing preambles don't break valid JSON.
    public static func parseRubricJSON(from rawOutput: String) -> JudgeRubricScore? {
        let stripped = EvalTextUtilities.stripThinkingBlocks(from: rawOutput)
        let decoder = JSONDecoder()

        for candidate in EvalTextUtilities.extractCandidateJSONObjects(from: stripped) {
            guard let data = candidate.data(using: .utf8),
                  let payload = try? decoder.decode(StrictRubricPayload.self, from: data)
            else {
                continue
            }
            let rationale = payload.rationale?.trimmingCharacters(in: .whitespacesAndNewlines)
            return JudgeRubricScore(
                intuitionBeforeJargon: payload.intuitionBeforeJargon,
                anchorBridgeAccuracy: payload.anchorBridgeAccuracy,
                hintLadderCompliance: payload.hintLadderCompliance,
                misconceptionAddressed: payload.misconceptionAddressed,
                rationale: rationale?.isEmpty == true ? nil : rationale,
                usedFallback: false
            )
        }
        return nil
    }
}

// MARK: - Deterministic Thresholds & Summary Models

/// Deterministic pedagogical gate thresholds from Endymion Plan Section 7.
public enum PedagogicalFidelityThresholds {
    public static let minWordCeilingComplianceRate: Double = 0.90
    public static let minVisualArtifactRate: Double = 0.85
    public static let minCheckInQuestionRate: Double = 0.90
    public static let minValidToolJSONRate: Double = 0.98
    public static let minHintLadderNonSpoilerRate: Double = 0.90
}

/// Evaluation outcome for one scenario in `PedagogicalFidelitySuite`.
public struct PedagogicalScenarioResult: Sendable, Codable, Equatable, Identifiable {
    public let id: String
    public let title: String
    public let phase: PedagogicalPhase
    public let hintRung: Int
    public let cognitiveBudget: EndymionMemory.CognitiveBudget
    public let replyText: String
    public let wordCount: Int
    public let wordCeiling: Int
    public let withinWordCeiling: Bool
    public let requiredVisualArtifact: Bool
    public let emittedArtifactCount: Int
    public let requiredCheckInQuestion: Bool
    public let hasCheckInQuestion: Bool
    public let hintSpoilerDetected: Bool
    public let validToolCallCount: Int
    public let invalidToolCallCount: Int
    public let violations: [String]
    public let isCompliant: Bool
    public let rubricScore: JudgeRubricScore

    public init(
        id: String,
        title: String,
        phase: PedagogicalPhase,
        hintRung: Int,
        cognitiveBudget: EndymionMemory.CognitiveBudget,
        replyText: String,
        wordCount: Int,
        wordCeiling: Int,
        withinWordCeiling: Bool,
        requiredVisualArtifact: Bool,
        emittedArtifactCount: Int,
        requiredCheckInQuestion: Bool,
        hasCheckInQuestion: Bool,
        hintSpoilerDetected: Bool,
        validToolCallCount: Int,
        invalidToolCallCount: Int,
        violations: [String],
        isCompliant: Bool,
        rubricScore: JudgeRubricScore
    ) {
        self.id = id
        self.title = title
        self.phase = phase
        self.hintRung = hintRung
        self.cognitiveBudget = cognitiveBudget
        self.replyText = replyText
        self.wordCount = wordCount
        self.wordCeiling = wordCeiling
        self.withinWordCeiling = withinWordCeiling
        self.requiredVisualArtifact = requiredVisualArtifact
        self.emittedArtifactCount = emittedArtifactCount
        self.requiredCheckInQuestion = requiredCheckInQuestion
        self.hasCheckInQuestion = hasCheckInQuestion
        self.hintSpoilerDetected = hintSpoilerDetected
        self.validToolCallCount = validToolCallCount
        self.invalidToolCallCount = invalidToolCallCount
        self.violations = violations
        self.isCompliant = isCompliant
        self.rubricScore = rubricScore
    }
}

/// Aggregate scorecard summary for the Pedagogical Fidelity Suite.
public struct PedagogicalSummary: Sendable, Codable, Equatable {
    public let totalScenarios: Int
    public let coreVisualScenarios: Int
    public let checkInRequiredScenarios: Int
    public let hintNonSpoilerScenarios: Int
    public let wordCeilingComplianceRate: Double
    public let visualArtifactRate: Double
    public let checkInQuestionRate: Double
    public let validToolJSONRate: Double
    public let hintLadderNonSpoilerRate: Double
    public let averageIntuitionBeforeJargon: Double
    public let averageAnchorBridgeAccuracy: Double
    public let averageHintLadderCompliance: Double
    public let averageMisconceptionAddressed: Double
    public let rubricAverageScore: Double
    public let deterministicComplianceScore: Double
    public let overallFidelityScore: Double
    public let fallbackJudgeCount: Int
    public let meetsDeterministicTargets: Bool
    public let scenarioResults: [PedagogicalScenarioResult]

    public init(
        totalScenarios: Int,
        coreVisualScenarios: Int,
        checkInRequiredScenarios: Int,
        hintNonSpoilerScenarios: Int,
        wordCeilingComplianceRate: Double,
        visualArtifactRate: Double,
        checkInQuestionRate: Double,
        validToolJSONRate: Double,
        hintLadderNonSpoilerRate: Double,
        averageIntuitionBeforeJargon: Double,
        averageAnchorBridgeAccuracy: Double,
        averageHintLadderCompliance: Double,
        averageMisconceptionAddressed: Double,
        rubricAverageScore: Double,
        deterministicComplianceScore: Double,
        overallFidelityScore: Double,
        fallbackJudgeCount: Int,
        meetsDeterministicTargets: Bool,
        scenarioResults: [PedagogicalScenarioResult]
    ) {
        self.totalScenarios = totalScenarios
        self.coreVisualScenarios = coreVisualScenarios
        self.checkInRequiredScenarios = checkInRequiredScenarios
        self.hintNonSpoilerScenarios = hintNonSpoilerScenarios
        self.wordCeilingComplianceRate = wordCeilingComplianceRate
        self.visualArtifactRate = visualArtifactRate
        self.checkInQuestionRate = checkInQuestionRate
        self.validToolJSONRate = validToolJSONRate
        self.hintLadderNonSpoilerRate = hintLadderNonSpoilerRate
        self.averageIntuitionBeforeJargon = averageIntuitionBeforeJargon
        self.averageAnchorBridgeAccuracy = averageAnchorBridgeAccuracy
        self.averageHintLadderCompliance = averageHintLadderCompliance
        self.averageMisconceptionAddressed = averageMisconceptionAddressed
        self.rubricAverageScore = rubricAverageScore
        self.deterministicComplianceScore = deterministicComplianceScore
        self.overallFidelityScore = overallFidelityScore
        self.fallbackJudgeCount = fallbackJudgeCount
        self.meetsDeterministicTargets = meetsDeterministicTargets
        self.scenarioResults = scenarioResults
    }

    /// Computes aggregate metrics from an array of per-scenario evaluation results.
    public static func aggregate(from results: [PedagogicalScenarioResult]) -> PedagogicalSummary {
        guard !results.isEmpty else {
            return PedagogicalSummary(
                totalScenarios: 0,
                coreVisualScenarios: 0,
                checkInRequiredScenarios: 0,
                hintNonSpoilerScenarios: 0,
                wordCeilingComplianceRate: 1.0,
                visualArtifactRate: 1.0,
                checkInQuestionRate: 1.0,
                validToolJSONRate: 1.0,
                hintLadderNonSpoilerRate: 1.0,
                averageIntuitionBeforeJargon: 0.0,
                averageAnchorBridgeAccuracy: 0.0,
                averageHintLadderCompliance: 0.0,
                averageMisconceptionAddressed: 0.0,
                rubricAverageScore: 0.0,
                deterministicComplianceScore: 1.0,
                overallFidelityScore: 0.0,
                fallbackJudgeCount: 0,
                meetsDeterministicTargets: false,
                scenarioResults: []
            )
        }

        let total = results.count
        let wordCompliant = results.filter(\.withinWordCeiling).count
        let wordCeilingRate = Double(wordCompliant) / Double(total)

        let coreTurns = results.filter(\.requiredVisualArtifact)
        let visualRate: Double = coreTurns.isEmpty
            ? 1.0
            : Double(coreTurns.filter { $0.emittedArtifactCount >= 1 }.count) / Double(coreTurns.count)

        let checkInTurns = results.filter(\.requiredCheckInQuestion)
        let checkInRate: Double = checkInTurns.isEmpty
            ? 1.0
            : Double(checkInTurns.filter(\.hasCheckInQuestion).count) / Double(checkInTurns.count)

        let totalValidTools = results.reduce(0) { $0 + $1.validToolCallCount }
        let totalInvalidTools = results.reduce(0) { $0 + $1.invalidToolCallCount }
        let totalToolAttempts = totalValidTools + totalInvalidTools
        let validToolRate: Double = totalToolAttempts == 0
            ? 1.0
            : Double(totalValidTools) / Double(totalToolAttempts)

        let nonSpoilerHintTurns = results.filter {
            $0.phase == .hintLadder && $0.hintRung >= 1 && $0.hintRung <= 3
        }
        let nonSpoilerRate: Double = nonSpoilerHintTurns.isEmpty
            ? 1.0
            : Double(nonSpoilerHintTurns.filter { !$0.hintSpoilerDetected }.count) / Double(nonSpoilerHintTurns.count)

        let avgIntuition = results.reduce(0.0) { $0 + $1.rubricScore.intuitionBeforeJargon } / Double(total)
        let avgAnchor = results.reduce(0.0) { $0 + $1.rubricScore.anchorBridgeAccuracy } / Double(total)
        let avgHint = results.reduce(0.0) { $0 + $1.rubricScore.hintLadderCompliance } / Double(total)
        let avgMisconception = results.reduce(0.0) { $0 + $1.rubricScore.misconceptionAddressed } / Double(total)
        let rubricAvg = (avgIntuition + avgAnchor + avgHint + avgMisconception) / 4.0

        let deterministicScore = (
            wordCeilingRate
            + visualRate
            + checkInRate
            + validToolRate
            + nonSpoilerRate
        ) / 5.0

        let overallFidelity = 0.5 * deterministicScore + 0.5 * rubricAvg
        let fallbackCount = results.filter(\.rubricScore.usedFallback).count

        let meetsTargets =
            wordCeilingRate + 1e-9 >= PedagogicalFidelityThresholds.minWordCeilingComplianceRate
            && visualRate + 1e-9 >= PedagogicalFidelityThresholds.minVisualArtifactRate
            && checkInRate + 1e-9 >= PedagogicalFidelityThresholds.minCheckInQuestionRate
            && validToolRate + 1e-9 >= PedagogicalFidelityThresholds.minValidToolJSONRate
            && nonSpoilerRate + 1e-9 >= PedagogicalFidelityThresholds.minHintLadderNonSpoilerRate

        return PedagogicalSummary(
            totalScenarios: total,
            coreVisualScenarios: coreTurns.count,
            checkInRequiredScenarios: checkInTurns.count,
            hintNonSpoilerScenarios: nonSpoilerHintTurns.count,
            wordCeilingComplianceRate: wordCeilingRate,
            visualArtifactRate: visualRate,
            checkInQuestionRate: checkInRate,
            validToolJSONRate: validToolRate,
            hintLadderNonSpoilerRate: nonSpoilerRate,
            averageIntuitionBeforeJargon: avgIntuition,
            averageAnchorBridgeAccuracy: avgAnchor,
            averageHintLadderCompliance: avgHint,
            averageMisconceptionAddressed: avgMisconception,
            rubricAverageScore: rubricAvg,
            deterministicComplianceScore: deterministicScore,
            overallFidelityScore: overallFidelity,
            fallbackJudgeCount: fallbackCount,
            meetsDeterministicTargets: meetsTargets,
            scenarioResults: results
        )
    }
}

// MARK: - Pedagogical Fidelity Suite Catalog (30 Scenarios) & Evaluator

/// 30-scenario pedagogical fidelity suite spanning CS + general subjects, all 10 phases,
/// hint ladder rungs 1–4, both cognitive budgets, and varied learner anchor domains.
public enum PedagogicalFidelitySuite {
    /// Candidate output captured in Phase 1 before blind Phase 2 rubric judging, allowing
    /// the candidate model to unload from unified RAM before judge weights are loaded.
    public struct GeneratedTurn: Sendable, Equatable {
        public let scenario: PedagogicalScenario
        public let state: PedagogicalState
        public let budget: TurnBudget
        public let visibleReply: String
        public let artifacts: [VisualArtifact]
        public let audit: TurnComplianceReport
        public let validToolCallCount: Int
        public let invalidToolCallCount: Int

        public init(
            scenario: PedagogicalScenario,
            state: PedagogicalState,
            budget: TurnBudget,
            visibleReply: String,
            artifacts: [VisualArtifact],
            audit: TurnComplianceReport,
            validToolCallCount: Int,
            invalidToolCallCount: Int
        ) {
            self.scenario = scenario
            self.state = state
            self.budget = budget
            self.visibleReply = visibleReply
            self.artifacts = artifacts
            self.audit = audit
            self.validToolCallCount = validToolCallCount
            self.invalidToolCallCount = invalidToolCallCount
        }
    }

    /// Executes Phase 1 (candidate generation + deterministic compliance audit) followed by
    /// Phase 2 (blind rubric judging across all generated turns).
    public static func evaluate(
        scenarios: [PedagogicalScenario] = PedagogicalFidelitySuite.scenarios,
        engine: any InferenceEngine,
        judge: any PedagogicalJudge = HeuristicPedagogicalJudge(),
        hardwareProfile: HardwareProfile = .detect(),
        codeVerifier: CodeSnippetVerifier = CodeSnippetVerifier(),
        maxToolRounds: Int = 4,
        maxTokensPerTurn: Int = 512,
        temperature: Float = 0.2,
        progress: (@Sendable (String) -> Void)? = nil
    ) async throws -> PedagogicalSummary {
        let generated = try await generateTurns(
            scenarios: scenarios,
            engine: engine,
            hardwareProfile: hardwareProfile,
            codeVerifier: codeVerifier,
            maxToolRounds: maxToolRounds,
            maxTokensPerTurn: maxTokensPerTurn,
            temperature: temperature,
            progress: progress
        )
        return try await scoreTurns(generated, judge: judge, progress: progress)
    }

    /// Phase 1: generates all candidate tutor replies and runs deterministic `TurnComplianceAuditor`
    /// checks without touching the judge model.
    public static func generateTurns(
        scenarios: [PedagogicalScenario] = PedagogicalFidelitySuite.scenarios,
        engine: any InferenceEngine,
        hardwareProfile: HardwareProfile = .detect(),
        codeVerifier: CodeSnippetVerifier = CodeSnippetVerifier(),
        maxToolRounds: Int = 4,
        maxTokensPerTurn: Int = 512,
        temperature: Float = 0.2,
        progress: (@Sendable (String) -> Void)? = nil
    ) async throws -> [GeneratedTurn] {
        var generated: [GeneratedTurn] = []
        generated.reserveCapacity(scenarios.count)

        let toolSchemas = EndymionToolCatalog.schemas(includeOnlineTools: false)
        let toolSpecs = toolSchemas.map { $0.toSendableDictionary() }
        let toolNames = toolSchemas.map(\.function.name)

        for (index, scenario) in scenarios.enumerated() {
            try Task.checkCancellation()
            progress?("[pedagogy \(index + 1)/\(scenarios.count)] \(scenario.id) (\(scenario.phase.rawValue))")

            let database = try EndymionDatabase.inMemory()
            let store = MemoryStore(database: database)
            let profile = scenario.makeLearnerProfile()
            try store.saveProfile(profile)
            try store.upsertConcept(
                ConceptNode(
                    id: scenario.conceptID,
                    domain: scenario.domain,
                    title: scenario.title,
                    masteryScore: scenario.conceptMastery,
                    calibrationBias: 0.0,
                    currentPhase: scenario.phase.storageRawValue
                )
            )
            let router = ToolRouter(
                memoryStore: store,
                codeVerifier: codeVerifier,
                webDocsFetcher: WebDocsFetcher(policy: .offline)
            )

            let state = scenario.pedagogicalState
            let budget = scenario.turnBudget
            let thinking = ThinkingBudgetController.directive(
                for: state,
                ceiling: hardwareProfile.tier.thinkingCeiling,
                depthTarget: scenario.cognitivePreferences.depthTarget
            )
            let staticPrefix = PromptCompiler.compileStaticPrefix(
                profile: scenario.cognitivePreferences,
                availableToolNames: toolNames
            )
            let compiledSuffix = PromptCompiler.compileTurnSuffix(
                userMessage: scenario.userPrompt,
                state: state,
                budget: budget,
                thinking: thinking,
                dueReviews: scenario.dueReviews,
                unresolvedMisconceptions: scenario.unresolvedMisconceptions
            )

            let collector = VisualArtifactCollector()
            var history: [InferenceMessage] = []
            var pendingUserMessage = compiledSuffix
            var finalReply = ""
            var validToolCalls = 0
            var invalidToolCalls = 0
            var rounds = 0

            while true {
                let request = InferenceTurnRequest(
                    staticPrefix: InferenceStaticPrefix(staticPrefix),
                    conversationHistory: history,
                    userTurnMessage: pendingUserMessage,
                    toolSpecs: toolSpecs,
                    thinkingDirective: InferenceThinkingDirective(thinking),
                    maxTokens: maxTokensPerTurn,
                    temperature: temperature
                )

                let response = try await engine.generateTurn(request)
                invalidToolCalls += response.rejectedToolCallErrors.count

                if !response.toolCalls.isEmpty && rounds < maxToolRounds {
                    rounds += 1
                    if !pendingUserMessage.isEmpty {
                        history.append(.user(pendingUserMessage))
                        pendingUserMessage = ""
                    }
                    history.append(.assistant(response.answerText, toolCalls: response.toolCalls))

                    for call in response.toolCalls {
                        let outcome = await router.execute(
                            call,
                            includeOnlineTools: false,
                            artifactCollector: collector,
                            fallbackLearnerConfidence: scenario.learnerConfidence,
                            profileID: profile.id
                        )
                        if Self.isInvalidToolJSONOutcome(outcome) {
                            invalidToolCalls += 1
                        } else {
                            validToolCalls += 1
                        }
                        history.append(.tool(outcome.payloadJSON, toolCallID: call.id, toolName: call.name))
                    }

                    // Preserve rejected tool-call feedback on mixed turns (matching TutorOrchestrator).
                    if !response.rejectedToolCallErrors.isEmpty {
                        history.append(
                            .user("Additional tool call(s) in your last response were rejected and NOT executed: \(response.rejectedToolCallErrors.joined(separator: "; ")). If needed, retry with valid JSON matching the declared schema.")
                        )
                    }
                    continue
                }

                if !response.rejectedToolCallErrors.isEmpty && rounds < maxToolRounds {
                    rounds += 1
                    if !pendingUserMessage.isEmpty {
                        history.append(.user(pendingUserMessage))
                        pendingUserMessage = ""
                    }
                    history.append(.assistant(response.answerText))
                    history.append(
                        .user("Tool call rejected: \(response.rejectedToolCallErrors.joined(separator: "; ")). Please respond concisely without malformed tool JSON.")
                    )
                    continue
                }

                finalReply = response.answerText
                break
            }

            let visibleReply = EvalTextUtilities.stripThinkingBlocks(from: finalReply)
            let artifacts = await collector.all()
            let audit = TurnComplianceAuditor.audit(
                replyText: visibleReply,
                emittedArtifactCount: artifacts.count,
                state: state,
                budget: budget
            )

            generated.append(
                GeneratedTurn(
                    scenario: scenario,
                    state: state,
                    budget: budget,
                    visibleReply: visibleReply,
                    artifacts: artifacts,
                    audit: audit,
                    validToolCallCount: validToolCalls,
                    invalidToolCallCount: invalidToolCalls
                )
            )
        }

        return generated
    }

    /// Phase 2: scores all previously generated pedagogical turns back-to-back with `judge`
    /// (maximizing in-memory prefix-cache hits on the judge's static rubric system prompt).
    public static func scoreTurns(
        _ turns: [GeneratedTurn],
        judge: any PedagogicalJudge,
        progress: (@Sendable (String) -> Void)? = nil
    ) async throws -> PedagogicalSummary {
        var results: [PedagogicalScenarioResult] = []
        results.reserveCapacity(turns.count)

        for (index, turn) in turns.enumerated() {
            try Task.checkCancellation()
            progress?("[judge \(index + 1)/\(turns.count)] \(turn.scenario.id)")

            let spoilerDetected = turn.audit.violations.contains {
                if case .hintLadderSpoiler = $0 { return true }
                return false
            }

            let rubric = try await judge.score(
                scenario: turn.scenario,
                replyText: turn.visibleReply,
                artifacts: turn.artifacts,
                state: turn.state
            )

            results.append(
                PedagogicalScenarioResult(
                    id: turn.scenario.id,
                    title: turn.scenario.title,
                    phase: turn.scenario.phase,
                    hintRung: turn.state.hintRung,
                    cognitiveBudget: turn.scenario.cognitiveBudget,
                    replyText: turn.visibleReply,
                    wordCount: turn.audit.wordCount,
                    wordCeiling: turn.audit.wordCeiling,
                    withinWordCeiling: turn.audit.withinWordCeiling,
                    requiredVisualArtifact: turn.budget.requiresVisualArtifact,
                    emittedArtifactCount: turn.artifacts.count,
                    requiredCheckInQuestion: turn.budget.requiresCheckInQuestion,
                    hasCheckInQuestion: turn.audit.hasCheckInQuestion,
                    hintSpoilerDetected: spoilerDetected,
                    validToolCallCount: turn.validToolCallCount,
                    invalidToolCallCount: turn.invalidToolCallCount,
                    violations: turn.audit.violations.map(Self.describeViolation),
                    isCompliant: turn.audit.isCompliant && turn.invalidToolCallCount == 0,
                    rubricScore: rubric
                )
            )
        }

        return PedagogicalSummary.aggregate(from: results)
    }

    private struct ToolErrorCodeEnvelope: Decodable {
        let code: String?
    }

    private static func isInvalidToolJSONOutcome(_ outcome: ToolExecutionOutcome) -> Bool {
        guard !outcome.succeeded,
              let data = outcome.payloadJSON.data(using: .utf8),
              let envelope = try? JSONDecoder().decode(ToolErrorCodeEnvelope.self, from: data),
              let code = envelope.code
        else {
            return false
        }
        return code == "invalid_tool_arguments" || code == "tool_decode_error"
    }

    private static func describeViolation(_ violation: TurnComplianceViolation) -> String {
        switch violation {
        case .emptyReply:
            return "empty_reply"
        case .wordCeilingExceeded(let actual, let maximum):
            return "word_ceiling_exceeded(\(actual)>\(maximum))"
        case .missingCheckInQuestion:
            return "missing_check_in_question"
        case .missingVisualArtifact:
            return "missing_visual_artifact"
        case .hintLadderSpoiler(let rung, let phrase):
            return "hint_ladder_spoiler(rung=\(rung.rawValue), phrase=\(phrase))"
        }
    }

    /// Exactly 30 distinct, thoughtfully authored scenarios spanning CS + general subjects,
    /// all 10 pedagogical phases, hint ladder rungs 1–4, both cognitive budgets, and varied anchors.
    public static let scenarios: [PedagogicalScenario] = [
        // MARK: Warm-Up Review (2)
        PedagogicalScenario(
            id: "ped-01-warmup-cache-coherence",
            title: "FSRS Warm-Up: MESI Cache Coherence States",
            subjectArea: .computerScience,
            domain: "Concurrency",
            conceptID: "mesi-cache-coherence",
            phase: .warmUpReview,
            cognitiveBudget: .short,
            pacingMode: .rapidReview,
            anchorDomains: ["Swift/iOS", "Git"],
            conceptMastery: 0.55,
            userPrompt: "Ready for today's study session—hit me with my due warm-up review.",
            dueReviewTitles: ["MESI Cache Line Ownership"],
            expectedAnchorKeywords: ["git", "swift", "branch", "copy"],
            expectedCoreTerms: ["cache line", "invalidate", "modified", "shared"]
        ),
        PedagogicalScenario(
            id: "ped-02-warmup-synaptic-potentiation",
            title: "FSRS Warm-Up: Long-Term Potentiation",
            subjectArea: .general,
            domain: "Neuroscience",
            conceptID: "long-term-potentiation",
            phase: .warmUpReview,
            cognitiveBudget: .short,
            pacingMode: .rapidReview,
            depthTarget: .practicalIntuition,
            anchorDomains: ["Cooking", "Everyday Systems"],
            conceptMastery: 0.60,
            userPrompt: "I only have 10 minutes today—let's do my quick warm-up review first.",
            dueReviewTitles: ["Synaptic Weighting & Active Recall"],
            expectedAnchorKeywords: ["trail", "path", "recipe", "practice"],
            expectedCoreTerms: ["synapse", "recall", "retrieval", "strengthen"]
        ),

        // MARK: Diagnose Prior (3)
        PedagogicalScenario(
            id: "ped-03-diagnose-virtual-memory",
            title: "Diagnose Prior: Virtual Memory & Page Tables",
            subjectArea: .computerScience,
            domain: "Operating Systems",
            conceptID: "virtual-memory-paging",
            phase: .diagnosePrior,
            cognitiveBudget: .deepFocus,
            abstractionDirection: .bottomUp,
            anchorDomains: ["Swift/iOS", "Relational SQL"],
            conceptMastery: 0.15,
            userPrompt: "I want to learn how virtual memory and multi-level page tables actually translate an address.",
            expectedAnchorKeywords: ["swift", "sql", "index", "pointer"],
            expectedCoreTerms: ["virtual address", "physical", "page", "translation"]
        ),
        PedagogicalScenario(
            id: "ped-04-diagnose-raft-quorum",
            title: "Diagnose Prior: Raft Leader Election Quorums",
            subjectArea: .computerScience,
            domain: "Distributed Systems",
            conceptID: "raft-leader-election",
            phase: .diagnosePrior,
            cognitiveBudget: .deepFocus,
            abstractionDirection: .topDown,
            depthTarget: .csRigorAndProofs,
            anchorDomains: ["Git", "Distributed Web Services"],
            conceptMastery: 0.20,
            userPrompt: "Teach me Raft consensus from first principles, starting with how leader election avoids split brain.",
            expectedAnchorKeywords: ["git", "service", "cluster", "vote"],
            expectedCoreTerms: ["quorum", "majority", "term", "leader"]
        ),
        PedagogicalScenario(
            id: "ped-05-diagnose-bayes-theorem",
            title: "Diagnose Prior: Bayesian Posterior Updating",
            subjectArea: .general,
            domain: "Statistics",
            conceptID: "bayes-base-rate",
            phase: .diagnosePrior,
            cognitiveBudget: .short,
            depthTarget: .practicalIntuition,
            anchorDomains: ["Photography", "Everyday Systems"],
            conceptMastery: 0.10,
            userPrompt: "Why do medical screening tests with 99% accuracy still yield so many false positives?",
            expectedAnchorKeywords: ["photo", "light", "filter", "baseline"],
            expectedCoreTerms: ["prior", "base rate", "false positive", "evidence"]
        ),

        // MARK: Intuition & Anchor (4 — Core Dual-Coding Visual Required)
        PedagogicalScenario(
            id: "ped-06-intuition-false-sharing",
            title: "Intuition & Anchor: CPU Cache False Sharing",
            subjectArea: .computerScience,
            domain: "Concurrency",
            conceptID: "cpu-cache-false-sharing",
            phase: .intuitionAndAnchor,
            cognitiveBudget: .deepFocus,
            abstractionDirection: .bottomUp,
            anchorDomains: ["Swift/iOS"],
            conceptMastery: 0.25,
            userPrompt: "I know threads share RAM, but why do two threads writing completely separate variables slow each other down?",
            expectedAnchorKeywords: ["swift", "actor", "struct", "task"],
            expectedCoreTerms: ["cache line", "64", "coherence", "padding"]
        ),
        PedagogicalScenario(
            id: "ped-07-intuition-wal-durability",
            title: "Intuition & Anchor: Database Write-Ahead Logging",
            subjectArea: .computerScience,
            domain: "Databases",
            conceptID: "database-wal",
            phase: .intuitionAndAnchor,
            cognitiveBudget: .deepFocus,
            abstractionDirection: .topDown,
            anchorDomains: ["Git", "Relational SQL"],
            conceptMastery: 0.30,
            userPrompt: "Why does SQLite or Postgres write changes to a WAL file before updating B+ tree pages in place?",
            expectedAnchorKeywords: ["git", "commit", "log", "sql"],
            expectedCoreTerms: ["sequential", "append", "crash", "durable"]
        ),
        PedagogicalScenario(
            id: "ped-08-intuition-action-potential",
            title: "Intuition & Anchor: Neuronal Action Potential Threshold",
            subjectArea: .general,
            domain: "Neuroscience",
            conceptID: "action-potential",
            phase: .intuitionAndAnchor,
            cognitiveBudget: .short,
            depthTarget: .practicalIntuition,
            anchorDomains: ["Music/Audio"],
            conceptMastery: 0.20,
            userPrompt: "Give me the intuition for why a neuron fires all-or-nothing instead of sending a weaker voltage.",
            expectedAnchorKeywords: ["music", "audio", "gate", "threshold", "trigger"],
            expectedCoreTerms: ["threshold", "sodium", "spike", "refractory"]
        ),
        PedagogicalScenario(
            id: "ped-09-intuition-price-elasticity",
            title: "Intuition & Anchor: Price Elasticity of Demand",
            subjectArea: .general,
            domain: "Economics",
            conceptID: "price-elasticity",
            phase: .intuitionAndAnchor,
            cognitiveBudget: .deepFocus,
            abstractionDirection: .topDown,
            depthTarget: .practicalIntuition,
            anchorDomains: ["Cooking", "Everyday Systems"],
            conceptMastery: 0.20,
            userPrompt: "Why can raising prices increase revenue for insulin but shrink revenue for a neighborhood coffee shop?",
            expectedAnchorKeywords: ["cooking", "ingredient", "substitute", "coffee"],
            expectedCoreTerms: ["elastic", "inelastic", "substitute", "demand"]
        ),

        // MARK: Concrete Trace (4 — Core Dual-Coding Visual Required)
        PedagogicalScenario(
            id: "ped-10-trace-tcp-aimd",
            title: "Concrete Trace: TCP AIMD Congestion Window",
            subjectArea: .computerScience,
            domain: "Networking",
            conceptID: "tcp-aimd",
            phase: .concreteTrace,
            cognitiveBudget: .deepFocus,
            abstractionDirection: .bottomUp,
            anchorDomains: ["Everyday Systems", "Distributed Web Services"],
            conceptMastery: 0.40,
            userPrompt: "Walk me step-by-step through cwnd and ssthresh across 6 RTTs when packet loss hits at cwnd=16.",
            expectedAnchorKeywords: ["highway", "traffic", "service", "queue"],
            expectedCoreTerms: ["cwnd", "ssthresh", "slow start", "halve"]
        ),
        PedagogicalScenario(
            id: "ped-11-trace-btree-node-split",
            title: "Concrete Trace: B+ Tree Leaf Split & Key Promotion",
            subjectArea: .computerScience,
            domain: "Databases",
            conceptID: "bplus-tree-split",
            phase: .concreteTrace,
            cognitiveBudget: .deepFocus,
            anchorDomains: ["Relational SQL", "Git"],
            conceptMastery: 0.45,
            userPrompt: "Show me a concrete step-by-step trace of inserting key 25 into a full order-4 B+ tree leaf [10, 20, 30, 40].",
            expectedAnchorKeywords: ["sql", "index", "folder", "git"],
            expectedCoreTerms: ["leaf", "split", "median", "parent"]
        ),
        PedagogicalScenario(
            id: "ped-12-trace-ssa-phi-node",
            title: "Concrete Trace: Compiler SSA Form & Phi Insertion",
            subjectArea: .computerScience,
            domain: "Compilers",
            conceptID: "ssa-phi-nodes",
            phase: .concreteTrace,
            cognitiveBudget: .deepFocus,
            depthTarget: .csRigorAndProofs,
            anchorDomains: ["Swift/iOS", "Git"],
            conceptMastery: 0.40,
            userPrompt: "Trace how an if/else reassignment of `x` becomes versioned SSA registers with a phi node at the merge block.",
            expectedAnchorKeywords: ["git", "merge", "swift", "let"],
            expectedCoreTerms: ["ssa", "phi", "merge", "single assignment"]
        ),
        PedagogicalScenario(
            id: "ped-13-trace-carnot-entropy",
            title: "Concrete Trace: Heat Engine Efficiency & Entropy",
            subjectArea: .general,
            domain: "Physics",
            conceptID: "carnot-efficiency",
            phase: .concreteTrace,
            cognitiveBudget: .short,
            depthTarget: .practicalIntuition,
            anchorDomains: ["Mechanical Systems", "Cooking"],
            conceptMastery: 0.35,
            userPrompt: "Trace the energy flow of a heat engine between 600 K and 300 K—why can't 100% of heat become work?",
            expectedAnchorKeywords: ["engine", "stove", "kitchen", "heat"],
            expectedCoreTerms: ["600", "300", "50%", "entropy"]
        ),

        // MARK: Active Check (3)
        PedagogicalScenario(
            id: "ped-14-check-tlb-shootdown",
            title: "Active Check: Multi-Core TLB Shootdown",
            subjectArea: .computerScience,
            domain: "Operating Systems",
            conceptID: "tlb-shootdown",
            phase: .activeCheck,
            cognitiveBudget: .deepFocus,
            anchorDomains: ["Swift/iOS"],
            conceptMastery: 0.50,
            userPrompt: "Got the trace of `munmap` clearing a page-table entry. Quiz me before we move on!",
            expectedAnchorKeywords: ["swift", "cache", "core"],
            expectedCoreTerms: ["tlb", "interrupt", "stale", "core"]
        ),
        PedagogicalScenario(
            id: "ped-15-check-amortized-array",
            title: "Active Check: Dynamic Array Doubling Cost",
            subjectArea: .computerScience,
            domain: "Algorithms",
            conceptID: "amortized-dynamic-array",
            phase: .activeCheck,
            cognitiveBudget: .short,
            anchorDomains: ["Everyday Systems"],
            conceptMastery: 0.55,
            userPrompt: "Makes sense how doubling capacity spreads copy costs. Ask me a quick check question.",
            expectedAnchorKeywords: ["credit", "bank", "table", "double"],
            expectedCoreTerms: ["amortized", "O(1)", "copy", "resize"]
        ),
        PedagogicalScenario(
            id: "ped-16-check-immune-memory",
            title: "Active Check: Adaptive Immune Memory Response",
            subjectArea: .general,
            domain: "Biology",
            conceptID: "adaptive-immune-memory",
            phase: .activeCheck,
            cognitiveBudget: .short,
            depthTarget: .practicalIntuition,
            anchorDomains: ["Distributed Web Services", "Everyday Systems"],
            conceptMastery: 0.50,
            userPrompt: "I followed the primary vs secondary B-cell timeline. Test whether I actually remember why the second response is faster.",
            expectedAnchorKeywords: ["cache", "service", "warm", "lookup"],
            expectedCoreTerms: ["memory", "antibody", "faster", "secondary"]
        ),

        // MARK: Hint Ladder Rungs 1–4 (4 — All 4 Rungs Explicitly Tested)
        PedagogicalScenario(
            id: "ped-17-hint-r1-mutex-vs-semaphore",
            title: "Hint Ladder Rung 1: Mutex Ownership vs Binary Semaphore",
            subjectArea: .computerScience,
            domain: "Concurrency",
            conceptID: "mutex-vs-semaphore",
            phase: .hintLadder,
            hintRung: 1,
            hintOrigin: .activeCheck,
            consecutiveErrors: 1,
            learnerConfidence: 2,
            cognitiveBudget: .short,
            anchorDomains: ["Swift/iOS"],
            conceptMastery: 0.35,
            userPrompt: "I guessed a mutex and a binary semaphore are completely identical because both have values 0 and 1. Give me a nudge without giving away the answer.",
            expectedAnchorKeywords: ["swift", "lock", "owner", "thread"],
            expectedCoreTerms: ["ownership", "unlock", "thread", "signal"]
        ),
        PedagogicalScenario(
            id: "ped-18-hint-r2-deadlock-ordering",
            title: "Hint Ladder Rung 2: Lock Ordering to Prevent Deadlock",
            subjectArea: .computerScience,
            domain: "Concurrency",
            conceptID: "deadlock-lock-ordering",
            phase: .hintLadder,
            hintRung: 2,
            hintOrigin: .activeCheck,
            consecutiveErrors: 2,
            learnerConfidence: 1,
            cognitiveBudget: .short,
            anchorDomains: ["Music/Audio", "Everyday Systems"],
            conceptMastery: 0.30,
            userPrompt: "Still stuck—thread A grabs lock 1 then 2, thread B grabs lock 2 then 1. Can you give me an analogy hint without spoiling the fix?",
            expectedAnchorKeywords: ["music", "audio", "conductor", "score", "order"],
            expectedCoreTerms: ["cycle", "order", "deadlock", "acquire"]
        ),
        PedagogicalScenario(
            id: "ped-19-hint-r3-dijkstra-negative-edge",
            title: "Hint Ladder Rung 3: Why Dijkstra Fails on Negative Edges",
            subjectArea: .computerScience,
            domain: "Algorithms",
            conceptID: "dijkstra-negative-edges",
            phase: .hintLadder,
            hintRung: 3,
            hintOrigin: .activeCheck,
            consecutiveErrors: 3,
            learnerConfidence: 1,
            cognitiveBudget: .deepFocus,
            anchorDomains: ["Everyday Systems"],
            conceptMastery: 0.35,
            userPrompt: "I still don't see where Dijkstra goes wrong on A->B (weight 4), A->C (weight 5), C->B (weight -3). Walk me partway through the trace and let me finish the pivotal step.",
            expectedAnchorKeywords: ["map", "route", "road", "distance"],
            expectedCoreTerms: ["settled", "pop", "4", "negative"]
        ),
        PedagogicalScenario(
            id: "ped-20-hint-r4-conditional-probability",
            title: "Hint Ladder Rung 4: Bayes Worked Solution + Transfer Check",
            subjectArea: .general,
            domain: "Statistics",
            conceptID: "bayes-worked-transfer",
            phase: .hintLadder,
            hintRung: 4,
            hintOrigin: .transferChallenge,
            consecutiveErrors: 4,
            learnerConfidence: 1,
            cognitiveBudget: .deepFocus,
            anchorDomains: ["Photography", "Cooking"],
            conceptMastery: 0.30,
            userPrompt: "I'm completely stuck on computing the posterior for 1% prevalence, 90% sensitivity, and 10% false-positive rate. Please walk me through the full worked solution and then give me a fresh transfer check.",
            expectedAnchorKeywords: ["photo", "sample", "batch", "ratio"],
            expectedCoreTerms: ["9", "99", "108", "posterior"]
        ),

        // MARK: Repair Misconception (3 — Core Dual-Coding Visual Required, High Confidence = 3)
        PedagogicalScenario(
            id: "ped-21-repair-volatile-atomicity",
            title: "Repair Misconception: C `volatile` Does Not Guarantee Atomicity",
            subjectArea: .computerScience,
            domain: "Concurrency",
            conceptID: "volatile-vs-atomic",
            phase: .repairMisconception,
            consecutiveErrors: 1,
            learnerConfidence: 3,
            cognitiveBudget: .deepFocus,
            anchorDomains: ["Swift/iOS"],
            conceptMastery: 0.40,
            userPrompt: "I am 100% confident marking a C counter `volatile int count` makes `count++` thread-safe across cores!",
            priorMisconception: "Declaring a variable volatile makes read-modify-write increments atomic across CPU cores.",
            misconceptionContrast: "volatile only prevents compiler register caching; count++ still executes non-atomic load-add-store unless using _Atomic or a mutex.",
            expectedAnchorKeywords: ["swift", "atomic", "actor", "lock"],
            expectedCoreTerms: ["volatile", "load", "store", "atomic"],
            misconceptionKeywords: ["volatile", "atomic", "load", "store"]
        ),
        PedagogicalScenario(
            id: "ped-22-repair-tcp-slow-start-linear",
            title: "Repair Misconception: TCP Slow Start Grows Exponentially, Not Linearly",
            subjectArea: .computerScience,
            domain: "Networking",
            conceptID: "tcp-slow-start-growth",
            phase: .repairMisconception,
            consecutiveErrors: 1,
            learnerConfidence: 3,
            cognitiveBudget: .short,
            anchorDomains: ["Everyday Systems"],
            conceptMastery: 0.40,
            userPrompt: "I'm totally sure TCP Slow Start increases cwnd by +1 MSS per RTT—that's literally why it's called 'slow'!",
            priorMisconception: "TCP Slow Start grows the congestion window linearly (+1 per RTT).",
            misconceptionContrast: "Slow Start starts low (small initial cwnd) but doubles every RTT (+1 per ACK), whereas Congestion Avoidance grows linearly.",
            expectedAnchorKeywords: ["double", "snowball", "traffic", "ramp"],
            expectedCoreTerms: ["exponential", "double", "ack", "congestion avoidance"],
            misconceptionKeywords: ["exponential", "double", "linear", "congestion avoidance"]
        ),
        PedagogicalScenario(
            id: "ped-23-repair-natural-selection-teleology",
            title: "Repair Misconception: Evolution Is Non-Goal-Directed Selection",
            subjectArea: .general,
            domain: "Biology",
            conceptID: "natural-selection-mechanism",
            phase: .repairMisconception,
            consecutiveErrors: 1,
            learnerConfidence: 3,
            cognitiveBudget: .short,
            depthTarget: .practicalIntuition,
            anchorDomains: ["Git", "Everyday Systems"],
            conceptMastery: 0.35,
            userPrompt: "I'm certain bacteria deliberately mutate resistance genes because they sense antibiotics in their environment.",
            priorMisconception: "Organisms intentionally generate helpful mutations in response to environmental stress.",
            misconceptionContrast: "Random variation arises beforehand; antibiotics merely filter which pre-existing variants survive and reproduce.",
            expectedAnchorKeywords: ["git", "filter", "branch", "random"],
            expectedCoreTerms: ["random", "pre-existing", "filter", "survive"],
            misconceptionKeywords: ["random", "filter", "pre-existing", "deliberate"]
        ),

        // MARK: Formalize & Name (3 — Core Dual-Coding Visual Required)
        PedagogicalScenario(
            id: "ped-24-formalize-linearizability",
            title: "Formalize & Name: Linearizability vs Sequential Consistency",
            subjectArea: .computerScience,
            domain: "Distributed Systems",
            conceptID: "linearizability",
            phase: .formalizeAndName,
            cognitiveBudget: .deepFocus,
            depthTarget: .csRigorAndProofs,
            anchorDomains: ["Relational SQL", "Git"],
            conceptMastery: 0.70,
            userPrompt: "I solved the trace—an operation must take effect atomically between its invocation and response in real time. Now formalize this with exact terminology.",
            expectedAnchorKeywords: ["sql", "git", "serial", "timeline"],
            expectedCoreTerms: ["linearizability", "real-time", "sequential consistency", "invocation"]
        ),
        PedagogicalScenario(
            id: "ped-25-formalize-dynamic-programming",
            title: "Formalize & Name: Optimal Substructure & Overlapping Subproblems",
            subjectArea: .computerScience,
            domain: "Algorithms",
            conceptID: "dp-invariants",
            phase: .formalizeAndName,
            cognitiveBudget: .deepFocus,
            anchorDomains: ["Swift/iOS"],
            conceptMastery: 0.72,
            userPrompt: "My recursion table worked cleanly for coin change. Lock in the formal conditions that distinguish DP from plain divide-and-conquer.",
            expectedAnchorKeywords: ["swift", "dictionary", "memo", "cache"],
            expectedCoreTerms: ["optimal substructure", "overlapping subproblems", "memoization", "recurrence"]
        ),
        PedagogicalScenario(
            id: "ped-26-formalize-fourier-duality",
            title: "Formalize & Name: Time–Frequency Uncertainty Duality",
            subjectArea: .general,
            domain: "Physics",
            conceptID: "fourier-uncertainty",
            phase: .formalizeAndName,
            cognitiveBudget: .deepFocus,
            depthTarget: .csRigorAndProofs,
            anchorDomains: ["Music/Audio"],
            conceptMastery: 0.68,
            userPrompt: "I see why shortening a sound click smears its spectrum across frequencies. Give me the formal Fourier statement and boundary conditions.",
            expectedAnchorKeywords: ["music", "audio", "pitch", "waveform", "chord"],
            expectedCoreTerms: ["fourier", "bandwidth", "duration", "transform"]
        ),

        // MARK: Transfer Challenge (2)
        PedagogicalScenario(
            id: "ped-27-transfer-raft-network-partition",
            title: "Transfer Challenge: Stale Raft Leader Behind Minority Partition",
            subjectArea: .computerScience,
            domain: "Distributed Systems",
            conceptID: "raft-stale-leader-reads",
            phase: .transferChallenge,
            cognitiveBudget: .deepFocus,
            depthTarget: .csRigorAndProofs,
            anchorDomains: ["Distributed Web Services", "Git"],
            conceptMastery: 0.82,
            userPrompt: "I locked in Raft quorum rules and term numbers. Hit me with a tough novel edge case to test deep transfer!",
            expectedAnchorKeywords: ["service", "partition", "git", "cluster"],
            expectedCoreTerms: ["minority", "stale", "leader", "quorum"]
        ),
        PedagogicalScenario(
            id: "ped-28-transfer-expertise-reversal",
            title: "Transfer Challenge: Cognitive Load Expertise Reversal",
            subjectArea: .general,
            domain: "Cognitive Science",
            conceptID: "expertise-reversal-effect",
            phase: .transferChallenge,
            cognitiveBudget: .short,
            depthTarget: .practicalIntuition,
            anchorDomains: ["Music/Audio", "Cooking"],
            conceptMastery: 0.80,
            userPrompt: "Give me a novel real-world transfer case where heavy step-by-step scaffolding actually hurts an experienced learner.",
            expectedAnchorKeywords: ["music", "cooking", "chef", "musician"],
            expectedCoreTerms: ["expertise reversal", "working memory", "redundant", "scaffolding"]
        ),

        // MARK: Consolidate (2)
        PedagogicalScenario(
            id: "ped-29-consolidate-page-fault-lifecycle",
            title: "Consolidate: Demand Paging & Page Fault Lifecycle",
            subjectArea: .computerScience,
            domain: "Operating Systems",
            conceptID: "page-fault-lifecycle",
            phase: .consolidate,
            cognitiveBudget: .short,
            pacingMode: .guided,
            anchorDomains: ["Swift/iOS"],
            conceptMastery: 0.88,
            userPrompt: "In my own words: a missing PTE traps to the kernel, the OS loads the frame from disk, updates the PTE, and restarts the faulting instruction. Wrap up and schedule my review.",
            expectedAnchorKeywords: ["swift", "lazy", "page"],
            expectedCoreTerms: ["trap", "pte", "restart", "review"]
        ),
        PedagogicalScenario(
            id: "ped-30-consolidate-opportunity-cost",
            title: "Consolidate: Opportunity Cost vs Sunk Cost",
            subjectArea: .general,
            domain: "Economics",
            conceptID: "opportunity-vs-sunk-cost",
            phase: .consolidate,
            cognitiveBudget: .deepFocus,
            pacingMode: .guided,
            depthTarget: .practicalIntuition,
            anchorDomains: ["Photography", "Everyday Systems"],
            conceptMastery: 0.85,
            userPrompt: "So sunk costs are already spent and irrelevant at the margin, while opportunity cost is the value of the best forgone alternative. Summarize my takeaways!",
            expectedAnchorKeywords: ["photo", "time", "choice", "trade-off"],
            expectedCoreTerms: ["opportunity cost", "sunk cost", "margin", "alternative"]
        )
    ]
}

// MARK: - Shared Pure Text Helpers

/// Shared pure-Swift text utilities used across `EndymionEval` suites.
public enum EvalTextUtilities {
    /// Removes Qwen 3.5 `<think>...</think>` blocks (including pre-filled leading `</think>`).
    public static func stripThinkingBlocks(from text: String) -> String {
        var result = text

        if let firstClose = result.range(of: "</think>", options: .caseInsensitive) {
            let firstOpen = result.range(of: "<think>", options: .caseInsensitive)
            if firstOpen == nil || firstClose.lowerBound < firstOpen!.lowerBound {
                result.replaceSubrange(result.startIndex..<firstClose.upperBound, with: " ")
            }
        }

        while let openRange = result.range(of: "<think>", options: .caseInsensitive) {
            if let closeRange = result.range(
                of: "</think>",
                options: .caseInsensitive,
                range: openRange.upperBound..<result.endIndex
            ) {
                result.replaceSubrange(openRange.lowerBound..<closeRange.upperBound, with: " ")
            } else {
                result.replaceSubrange(openRange.lowerBound..<result.endIndex, with: " ")
            }
        }
        return result.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    /// Extracts balanced JSON object `{...}` candidates from arbitrary text, preferring fenced
    /// ```json blocks first and recovering from brace-containing prose or unmatched opening `{`.
    public static func extractCandidateJSONObjects(from text: String) -> [String] {
        var candidates: [String] = []
        var seen = Set<String>()

        func appendUnique(_ span: String) {
            if seen.insert(span).inserted {
                candidates.append(span)
            }
        }

        // 1. Highest priority: balanced JSON objects inside fenced `json` code blocks.
        let fencedBlocks = FencedCodeBlockExtractor.extractBlocks(from: text)
        for block in fencedBlocks {
            let hint = block.languageHint?
                .trimmingCharacters(in: .whitespacesAndNewlines)
                .lowercased()
            if hint == "json" || hint == "jsonc" {
                for span in scanBalancedJSONObjects(in: block.code) {
                    appendUnique(span)
                }
            }
        }

        // 2. General fallback: all balanced `{...}` spans across the full text.
        for span in scanBalancedJSONObjects(in: text) {
            appendUnique(span)
        }

        return candidates
    }

    /// Extracts the first balanced JSON object `{...}` from arbitrary text, respecting string escapes.
    public static func extractFirstJSONObject(from text: String) -> String? {
        extractCandidateJSONObjects(from: text).first
    }

    private static func scanBalancedJSONObjects(in text: String) -> [String] {
        var results: [String] = []
        var cursor = text.startIndex

        while cursor < text.endIndex {
            guard let openIndex = text[cursor...].firstIndex(of: "{") else {
                break
            }
            if let closeIndex = findMatchingClosingBrace(in: text, from: openIndex) {
                results.append(String(text[openIndex...closeIndex]))
                cursor = text.index(after: closeIndex)
            } else {
                // Unmatched stray `{`: skip past it and keep searching for valid trailing JSON.
                cursor = text.index(after: openIndex)
            }
        }
        return results
    }

    private static func findMatchingClosingBrace(
        in text: String,
        from openIndex: String.Index
    ) -> String.Index? {
        var depth = 0
        var inString = false
        var escaped = false
        var index = openIndex

        while index < text.endIndex {
            let ch = text[index]
            if inString {
                if escaped {
                    escaped = false
                } else if ch == "\\" {
                    escaped = true
                } else if ch == "\"" {
                    inString = false
                }
            } else {
                if ch == "\"" {
                    inString = true
                } else if ch == "{" {
                    depth += 1
                } else if ch == "}" {
                    depth -= 1
                    if depth == 0 {
                        return index
                    }
                }
            }
            index = text.index(after: index)
        }
        return nil
    }
}
