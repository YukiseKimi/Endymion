import Foundation

/// Explicit pedagogical phase tracked per tutoring concept so the model follows
/// Concrete-Representational-Abstract (CRA) progression and retrieval practice
/// instead of drifting into passive Q&A essays.
public enum PedagogicalPhase: String, Sendable, Equatable, Hashable, Codable, CaseIterable {
    /// Quick FSRS spaced-repetition warm-up on due cards at session start.
    case warmUpReview
    /// Probe the learner's existing mental models and prerequisites before teaching.
    case diagnosePrior
    /// Build plain-English intuition anchored to a known domain + dual-coding visual.
    case intuitionAndAnchor
    /// Walk through a concrete step-by-step trace or worked example + visual artifact.
    case concreteTrace
    /// Ask the learner to predict, trace, fix, or self-explain without scaffolding.
    case activeCheck
    /// Deliver graduated hints (rungs 1–4) after an incorrect or stuck attempt.
    case hintLadder
    /// Explicitly confront a diagnosed false mental model with a corrective contrast case.
    case repairMisconception
    /// Lock in technical terminology, formal invariants, and boundary conditions.
    case formalizeAndName
    /// Pose a novel edge case or cross-context problem to verify deep transfer.
    case transferChallenge
    /// Recap in the learner's own words, update mastery, and schedule FSRS review.
    case consolidate

    /// Human-readable phase title for UI badges and prompt metadata.
    public var displayName: String {
        switch self {
        case .warmUpReview: "Warm-Up Review"
        case .diagnosePrior: "Diagnose Prior"
        case .intuitionAndAnchor: "Intuition & Anchor"
        case .concreteTrace: "Concrete Trace"
        case .activeCheck: "Active Check"
        case .hintLadder: "Hint Ladder"
        case .repairMisconception: "Repair Misconception"
        case .formalizeAndName: "Formalize & Name"
        case .transferChallenge: "Transfer Challenge"
        case .consolidate: "Consolidate"
        }
    }

    /// Dual Coding requirement: core conceptual/repair/formalization phases pair
    /// concise prose with at least one structured visual artifact.
    public var requiresVisualArtifact: Bool {
        switch self {
        case .intuitionAndAnchor, .concreteTrace, .repairMisconception, .formalizeAndName:
            true
        case .warmUpReview, .diagnosePrior, .activeCheck, .hintLadder, .transferChallenge, .consolidate:
            false
        }
    }

    /// Phases whose turns ask the learner to actively respond, predict, or solve.
    public var requiresCheckInQuestion: Bool {
        self != .consolidate
    }
}

/// Domain events driving transitions in ``PedagogicalStateMachine``.
public enum PedagogicalEvent: Sendable, Equatable, Hashable {
    case startSession(hasDueReviews: Bool)
    case warmUpCompleted
    case priorDiagnosed
    case intuitionConfirmed
    case workedExampleShown
    case learnerAnswered(correct: Bool, confidence: Int?, misconceptionDetected: Bool)
    case hintEscalated
    case misconceptionRepaired
    case formalizationLocked
    case transferSolved
    case resetToConcept(conceptID: String)
}

/// Phase from which the learner entered `.hintLadder`, determining where a successful
/// recovery returns once the learner resolves the block.
public enum HintOrigin: String, Sendable, Equatable, Hashable, Codable {
    /// Entered hint ladder during `.activeCheck`; rungs 1–3 advance to `.formalizeAndName`,
    /// while rung 4 returns to `.activeCheck` for unassisted verification.
    case activeCheck
    /// Entered hint ladder during `.transferChallenge`; rungs 1–3 advance to `.consolidate`,
    /// while rung 4 returns to `.transferChallenge` for unassisted verification.
    case transferChallenge
}

/// Immutable snapshot of the active tutoring state for a concept.
public struct PedagogicalState: Sendable, Equatable, Codable {
    public let phase: PedagogicalPhase
    public let conceptID: String
    /// Active hint ladder rung (`0` outside `.hintLadder`, `1...4` inside `.hintLadder`).
    public let hintRung: Int
    /// Origin phase when currently inside `.hintLadder`; strictly `nil` outside `.hintLadder`.
    public let hintOrigin: HintOrigin?
    /// Count of explanation turns delivered since the last active retrieval check.
    public let conceptsExplainedSinceLastCheck: Int
    /// Learner's self-reported confidence (`1` = low, `2` = medium, `3` = high), if supplied.
    public let lastConfidence: Int?
    /// Consecutive incorrect answers recorded on the active concept.
    public let consecutiveErrors: Int

    public init(
        phase: PedagogicalPhase,
        conceptID: String,
        hintRung: Int = HintLadder.inactiveRung,
        hintOrigin: HintOrigin? = nil,
        conceptsExplainedSinceLastCheck: Int = 0,
        lastConfidence: Int? = nil,
        consecutiveErrors: Int = 0
    ) {
        self.phase = phase
        self.conceptID = conceptID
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
        self.conceptsExplainedSinceLastCheck = max(conceptsExplainedSinceLastCheck, 0)
        self.lastConfidence = lastConfidence.map { min(max($0, 1), 3) }
        self.consecutiveErrors = max(consecutiveErrors, 0)
    }

    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let phase = try container.decode(PedagogicalPhase.self, forKey: .phase)
        let conceptID = try container.decode(String.self, forKey: .conceptID)
        let hintRung = try container.decodeIfPresent(Int.self, forKey: .hintRung) ?? HintLadder.inactiveRung
        let hintOrigin = try container.decodeIfPresent(HintOrigin.self, forKey: .hintOrigin)
        let explained = try container.decodeIfPresent(Int.self, forKey: .conceptsExplainedSinceLastCheck) ?? 0
        let confidence = try container.decodeIfPresent(Int.self, forKey: .lastConfidence)
        let errors = try container.decodeIfPresent(Int.self, forKey: .consecutiveErrors) ?? 0
        self.init(
            phase: phase,
            conceptID: conceptID,
            hintRung: hintRung,
            hintOrigin: hintOrigin,
            conceptsExplainedSinceLastCheck: explained,
            lastConfidence: confidence,
            consecutiveErrors: errors
        )
    }

    /// Creates a clean initial state for a session targeting `conceptID`.
    public static func initial(conceptID: String, hasDueReviews: Bool) -> PedagogicalState {
        PedagogicalState(
            phase: hasDueReviews ? .warmUpReview : .diagnosePrior,
            conceptID: conceptID
        )
    }

    /// Strongly typed active hint rung, or `nil` when `hintRung == 0`.
    public var activeHintRung: HintRung? {
        HintRung(rawValue: hintRung)
    }
}

/// Pedagogical action emitted alongside each state transition so `PromptCompiler`
/// and `EndymionCore` know *why* a transition occurred and what constraints apply.
public enum TransitionDirective: Sendable, Equatable, Hashable {
    /// Standard progression along the pedagogical state machine.
    case proceed
    /// Triggered when `correct == false && confidence == 3` (Butterfield & Metcalfe
    /// hypercorrection effect): present a direct prediction-error contrast case.
    case triggerHypercorrectionContrast
    /// Guardrail triggered: 2+ explanation turns elapsed without an active check,
    /// forcing `.activeCheck` before explaining further.
    case forceActiveCheck
    /// Deliver scaffolding strictly constrained to the given hint rung.
    case deliverHint(HintRung)
    /// Rung 4 revealed the worked solution; require an unassisted follow-up check
    /// before locking formalization.
    case requireFollowUpTransferCheck
    /// Diagnose and contrast a false mental model before re-testing.
    case repairMisconception
    /// Concept passed transfer challenge; record mastery update and schedule FSRS review.
    case consolidateMastery
    /// Event was not valid in the current phase; state remained unchanged.
    case ignored(reason: String)
}

/// Pure output of ``PedagogicalStateMachine/transition(_:on:)``.
public struct PedagogicalTransition: Sendable, Equatable {
    public let previousState: PedagogicalState
    public let nextState: PedagogicalState
    public let directive: TransitionDirective

    public init(
        previousState: PedagogicalState,
        nextState: PedagogicalState,
        directive: TransitionDirective
    ) {
        self.previousState = previousState
        self.nextState = nextState
        self.directive = directive
    }

    /// Convenience indicating whether the transition moved to a different phase.
    public var didChangePhase: Bool {
        previousState.phase != nextState.phase
    }
}

/// Pure, deterministic pedagogical state machine enforcing CRA progression,
/// retrieval-practice check caps, hypercorrection contrast, and the 4-rung hint ladder.
public enum PedagogicalStateMachine {
    /// Maximum passive explanation turns permitted before forcing an `.activeCheck`.
    public static let maxExplanationsWithoutCheck: Int = 2

    /// Applies `event` to `state` and returns the next state paired with its ``TransitionDirective``.
    public static func transition(
        _ state: PedagogicalState,
        on event: PedagogicalEvent
    ) -> PedagogicalTransition {
        switch event {
        case .startSession(let hasDueReviews):
            let next = PedagogicalState(
                phase: hasDueReviews ? .warmUpReview : .diagnosePrior,
                conceptID: state.conceptID,
                hintRung: HintLadder.reset(),
                conceptsExplainedSinceLastCheck: 0,
                lastConfidence: nil,
                consecutiveErrors: 0
            )
            return PedagogicalTransition(previousState: state, nextState: next, directive: .proceed)

        case .resetToConcept(let conceptID):
            // Preserve `conceptsExplainedSinceLastCheck` so jumping across concepts
            // mid-lecture still triggers the retrieval-practice guard after 2 explanations.
            let next = PedagogicalState(
                phase: .diagnosePrior,
                conceptID: conceptID,
                hintRung: HintLadder.reset(),
                conceptsExplainedSinceLastCheck: state.conceptsExplainedSinceLastCheck,
                lastConfidence: nil,
                consecutiveErrors: 0
            )
            return PedagogicalTransition(previousState: state, nextState: next, directive: .proceed)

        case .warmUpCompleted:
            guard state.phase == .warmUpReview else {
                return ignored(state, reason: "warmUpCompleted is only valid during warmUpReview.")
            }
            let next = PedagogicalState(
                phase: .diagnosePrior,
                conceptID: state.conceptID,
                hintRung: HintLadder.reset(),
                conceptsExplainedSinceLastCheck: 0,
                lastConfidence: nil,
                consecutiveErrors: 0
            )
            return PedagogicalTransition(previousState: state, nextState: next, directive: .proceed)

        case .priorDiagnosed:
            guard state.phase == .diagnosePrior else {
                return ignored(state, reason: "priorDiagnosed is only valid during diagnosePrior.")
            }
            if state.conceptsExplainedSinceLastCheck >= maxExplanationsWithoutCheck {
                return forceActiveCheck(from: state)
            }
            let next = PedagogicalState(
                phase: .intuitionAndAnchor,
                conceptID: state.conceptID,
                hintRung: HintLadder.reset(),
                conceptsExplainedSinceLastCheck: state.conceptsExplainedSinceLastCheck + 1,
                lastConfidence: state.lastConfidence,
                consecutiveErrors: state.consecutiveErrors
            )
            return PedagogicalTransition(previousState: state, nextState: next, directive: .proceed)

        case .intuitionConfirmed:
            guard state.phase == .intuitionAndAnchor else {
                return ignored(state, reason: "intuitionConfirmed is only valid during intuitionAndAnchor.")
            }
            if state.conceptsExplainedSinceLastCheck >= maxExplanationsWithoutCheck {
                return forceActiveCheck(from: state)
            }
            let next = PedagogicalState(
                phase: .concreteTrace,
                conceptID: state.conceptID,
                hintRung: HintLadder.reset(),
                conceptsExplainedSinceLastCheck: state.conceptsExplainedSinceLastCheck + 1,
                lastConfidence: state.lastConfidence,
                consecutiveErrors: state.consecutiveErrors
            )
            return PedagogicalTransition(previousState: state, nextState: next, directive: .proceed)

        case .workedExampleShown:
            guard state.phase == .concreteTrace else {
                return ignored(state, reason: "workedExampleShown is only valid during concreteTrace.")
            }
            let next = PedagogicalState(
                phase: .activeCheck,
                conceptID: state.conceptID,
                hintRung: HintLadder.reset(),
                conceptsExplainedSinceLastCheck: state.conceptsExplainedSinceLastCheck,
                lastConfidence: state.lastConfidence,
                consecutiveErrors: state.consecutiveErrors
            )
            let directive: TransitionDirective =
                state.conceptsExplainedSinceLastCheck > maxExplanationsWithoutCheck
                ? .forceActiveCheck
                : .proceed
            return PedagogicalTransition(previousState: state, nextState: next, directive: directive)

        case .learnerAnswered(let correct, let confidence, let misconceptionDetected):
            return handleLearnerAnswer(
                state,
                correct: correct,
                confidence: confidence,
                misconceptionDetected: misconceptionDetected
            )

        case .hintEscalated:
            return handleHintEscalated(state)

        case .misconceptionRepaired:
            guard state.phase == .repairMisconception else {
                return ignored(state, reason: "misconceptionRepaired is only valid during repairMisconception.")
            }
            let next = PedagogicalState(
                phase: .activeCheck,
                conceptID: state.conceptID,
                hintRung: HintLadder.reset(),
                conceptsExplainedSinceLastCheck: 0,
                lastConfidence: state.lastConfidence,
                consecutiveErrors: state.consecutiveErrors
            )
            return PedagogicalTransition(previousState: state, nextState: next, directive: .proceed)

        case .formalizationLocked:
            guard state.phase == .formalizeAndName else {
                return ignored(state, reason: "formalizationLocked is only valid during formalizeAndName.")
            }
            let next = PedagogicalState(
                phase: .transferChallenge,
                conceptID: state.conceptID,
                hintRung: HintLadder.reset(),
                conceptsExplainedSinceLastCheck: state.conceptsExplainedSinceLastCheck,
                lastConfidence: state.lastConfidence,
                consecutiveErrors: state.consecutiveErrors
            )
            return PedagogicalTransition(previousState: state, nextState: next, directive: .proceed)

        case .transferSolved:
            guard state.phase == .transferChallenge else {
                return ignored(state, reason: "transferSolved is only valid during transferChallenge.")
            }
            let next = PedagogicalState(
                phase: .consolidate,
                conceptID: state.conceptID,
                hintRung: HintLadder.reset(),
                conceptsExplainedSinceLastCheck: 0,
                lastConfidence: state.lastConfidence,
                consecutiveErrors: 0
            )
            return PedagogicalTransition(previousState: state, nextState: next, directive: .consolidateMastery)
        }
    }

    // MARK: - Private Transition Helpers

    private static func handleLearnerAnswer(
        _ state: PedagogicalState,
        correct: Bool,
        confidence: Int?,
        misconceptionDetected: Bool
    ) -> PedagogicalTransition {
        let clampedConfidence = confidence.map { min(max($0, 1), 3) }
        let isHighConfidenceFailure = (!correct || misconceptionDetected) && clampedConfidence == 3

        switch state.phase {
        case .activeCheck:
            if misconceptionDetected {
                let next = PedagogicalState(
                    phase: .repairMisconception,
                    conceptID: state.conceptID,
                    hintRung: HintLadder.reset(),
                    conceptsExplainedSinceLastCheck: 0,
                    lastConfidence: clampedConfidence,
                    consecutiveErrors: state.consecutiveErrors + 1
                )
                let directive: TransitionDirective = isHighConfidenceFailure
                    ? .triggerHypercorrectionContrast
                    : .repairMisconception
                return PedagogicalTransition(previousState: state, nextState: next, directive: directive)
            }

            if correct {
                let next = PedagogicalState(
                    phase: .formalizeAndName,
                    conceptID: state.conceptID,
                    hintRung: HintLadder.reset(),
                    conceptsExplainedSinceLastCheck: 1,
                    lastConfidence: clampedConfidence,
                    consecutiveErrors: 0
                )
                return PedagogicalTransition(previousState: state, nextState: next, directive: .proceed)
            }

            let startRung = HintLadder.start()
            let next = PedagogicalState(
                phase: .hintLadder,
                conceptID: state.conceptID,
                hintRung: startRung.rawValue,
                hintOrigin: .activeCheck,
                conceptsExplainedSinceLastCheck: 0,
                lastConfidence: clampedConfidence,
                consecutiveErrors: state.consecutiveErrors + 1
            )
            let directive: TransitionDirective = isHighConfidenceFailure
                ? .triggerHypercorrectionContrast
                : .deliverHint(startRung)
            return PedagogicalTransition(previousState: state, nextState: next, directive: directive)

        case .hintLadder:
            let origin = state.hintOrigin ?? .activeCheck

            if misconceptionDetected {
                let next = PedagogicalState(
                    phase: .repairMisconception,
                    conceptID: state.conceptID,
                    hintRung: HintLadder.reset(),
                    conceptsExplainedSinceLastCheck: 0,
                    lastConfidence: clampedConfidence,
                    consecutiveErrors: state.consecutiveErrors + 1
                )
                let directive: TransitionDirective = isHighConfidenceFailure
                    ? .triggerHypercorrectionContrast
                    : .repairMisconception
                return PedagogicalTransition(previousState: state, nextState: next, directive: directive)
            }

            if correct {
                if state.activeHintRung == .rung4WorkedSolutionAndTransfer {
                    // Rung 4 revealed the worked solution: require one clean unassisted check
                    // back in the originating challenge phase before advancing.
                    let returnPhase: PedagogicalPhase = switch origin {
                    case .activeCheck: .activeCheck
                    case .transferChallenge: .transferChallenge
                    }
                    let next = PedagogicalState(
                        phase: returnPhase,
                        conceptID: state.conceptID,
                        hintRung: HintLadder.reset(),
                        conceptsExplainedSinceLastCheck: 0,
                        lastConfidence: clampedConfidence,
                        consecutiveErrors: 0
                    )
                    return PedagogicalTransition(
                        previousState: state,
                        nextState: next,
                        directive: .requireFollowUpTransferCheck
                    )
                }

                switch origin {
                case .activeCheck:
                    let next = PedagogicalState(
                        phase: .formalizeAndName,
                        conceptID: state.conceptID,
                        hintRung: HintLadder.reset(),
                        conceptsExplainedSinceLastCheck: 1,
                        lastConfidence: clampedConfidence,
                        consecutiveErrors: 0
                    )
                    return PedagogicalTransition(previousState: state, nextState: next, directive: .proceed)

                case .transferChallenge:
                    let next = PedagogicalState(
                        phase: .consolidate,
                        conceptID: state.conceptID,
                        hintRung: HintLadder.reset(),
                        conceptsExplainedSinceLastCheck: 0,
                        lastConfidence: clampedConfidence,
                        consecutiveErrors: 0
                    )
                    return PedagogicalTransition(
                        previousState: state,
                        nextState: next,
                        directive: .consolidateMastery
                    )
                }
            }

            let nextErrors = state.consecutiveErrors + 1
            switch HintLadder.escalate(from: state.activeHintRung) {
            case .advanced(let nextRung):
                let next = PedagogicalState(
                    phase: .hintLadder,
                    conceptID: state.conceptID,
                    hintRung: nextRung.rawValue,
                    hintOrigin: origin,
                    conceptsExplainedSinceLastCheck: 0,
                    lastConfidence: clampedConfidence,
                    consecutiveErrors: nextErrors
                )
                let directive: TransitionDirective = isHighConfidenceFailure
                    ? .triggerHypercorrectionContrast
                    : .deliverHint(nextRung)
                return PedagogicalTransition(previousState: state, nextState: next, directive: directive)

            case .exhausted:
                let next = PedagogicalState(
                    phase: .repairMisconception,
                    conceptID: state.conceptID,
                    hintRung: HintLadder.reset(),
                    conceptsExplainedSinceLastCheck: 0,
                    lastConfidence: clampedConfidence,
                    consecutiveErrors: nextErrors
                )
                let directive: TransitionDirective = isHighConfidenceFailure
                    ? .triggerHypercorrectionContrast
                    : .repairMisconception
                return PedagogicalTransition(previousState: state, nextState: next, directive: directive)
            }

        case .repairMisconception:
            if misconceptionDetected || !correct {
                let next = PedagogicalState(
                    phase: .repairMisconception,
                    conceptID: state.conceptID,
                    hintRung: HintLadder.reset(),
                    conceptsExplainedSinceLastCheck: 0,
                    lastConfidence: clampedConfidence,
                    consecutiveErrors: state.consecutiveErrors + 1
                )
                let directive: TransitionDirective = isHighConfidenceFailure
                    ? .triggerHypercorrectionContrast
                    : .repairMisconception
                return PedagogicalTransition(previousState: state, nextState: next, directive: directive)
            }

            let next = PedagogicalState(
                phase: .activeCheck,
                conceptID: state.conceptID,
                hintRung: HintLadder.reset(),
                conceptsExplainedSinceLastCheck: 0,
                lastConfidence: clampedConfidence,
                consecutiveErrors: 0
            )
            return PedagogicalTransition(previousState: state, nextState: next, directive: .proceed)

        case .transferChallenge:
            if misconceptionDetected {
                let next = PedagogicalState(
                    phase: .repairMisconception,
                    conceptID: state.conceptID,
                    hintRung: HintLadder.reset(),
                    conceptsExplainedSinceLastCheck: 0,
                    lastConfidence: clampedConfidence,
                    consecutiveErrors: state.consecutiveErrors + 1
                )
                let directive: TransitionDirective = isHighConfidenceFailure
                    ? .triggerHypercorrectionContrast
                    : .repairMisconception
                return PedagogicalTransition(previousState: state, nextState: next, directive: directive)
            }

            if correct {
                let next = PedagogicalState(
                    phase: .consolidate,
                    conceptID: state.conceptID,
                    hintRung: HintLadder.reset(),
                    conceptsExplainedSinceLastCheck: 0,
                    lastConfidence: clampedConfidence,
                    consecutiveErrors: 0
                )
                return PedagogicalTransition(
                    previousState: state,
                    nextState: next,
                    directive: .consolidateMastery
                )
            }

            let startRung = HintLadder.start()
            let next = PedagogicalState(
                phase: .hintLadder,
                conceptID: state.conceptID,
                hintRung: startRung.rawValue,
                hintOrigin: .transferChallenge,
                conceptsExplainedSinceLastCheck: 0,
                lastConfidence: clampedConfidence,
                consecutiveErrors: state.consecutiveErrors + 1
            )
            let directive: TransitionDirective = isHighConfidenceFailure
                ? .triggerHypercorrectionContrast
                : .deliverHint(startRung)
            return PedagogicalTransition(previousState: state, nextState: next, directive: directive)

        case .warmUpReview:
            let next = PedagogicalState(
                phase: .warmUpReview,
                conceptID: state.conceptID,
                hintRung: HintLadder.reset(),
                conceptsExplainedSinceLastCheck: 0,
                lastConfidence: clampedConfidence,
                consecutiveErrors: (!correct || misconceptionDetected) ? state.consecutiveErrors + 1 : 0
            )
            let directive: TransitionDirective
            if isHighConfidenceFailure {
                directive = .triggerHypercorrectionContrast
            } else if misconceptionDetected {
                directive = .repairMisconception
            } else {
                directive = .proceed
            }
            return PedagogicalTransition(previousState: state, nextState: next, directive: directive)

        case .diagnosePrior, .intuitionAndAnchor, .concreteTrace, .formalizeAndName, .consolidate:
            return ignored(
                state,
                reason: "learnerAnswered is not evaluated during \(state.phase.rawValue)."
            )
        }
    }

    private static func handleHintEscalated(_ state: PedagogicalState) -> PedagogicalTransition {
        switch state.phase {
        case .activeCheck:
            let startRung = HintLadder.start()
            let next = PedagogicalState(
                phase: .hintLadder,
                conceptID: state.conceptID,
                hintRung: startRung.rawValue,
                hintOrigin: .activeCheck,
                conceptsExplainedSinceLastCheck: 0,
                lastConfidence: state.lastConfidence,
                consecutiveErrors: state.consecutiveErrors
            )
            return PedagogicalTransition(
                previousState: state,
                nextState: next,
                directive: .deliverHint(startRung)
            )

        case .transferChallenge:
            let startRung = HintLadder.start()
            let next = PedagogicalState(
                phase: .hintLadder,
                conceptID: state.conceptID,
                hintRung: startRung.rawValue,
                hintOrigin: .transferChallenge,
                conceptsExplainedSinceLastCheck: 0,
                lastConfidence: state.lastConfidence,
                consecutiveErrors: state.consecutiveErrors
            )
            return PedagogicalTransition(
                previousState: state,
                nextState: next,
                directive: .deliverHint(startRung)
            )

        case .hintLadder:
            let origin = state.hintOrigin ?? .activeCheck
            switch HintLadder.escalate(from: state.activeHintRung) {
            case .advanced(let nextRung):
                let next = PedagogicalState(
                    phase: .hintLadder,
                    conceptID: state.conceptID,
                    hintRung: nextRung.rawValue,
                    hintOrigin: origin,
                    conceptsExplainedSinceLastCheck: 0,
                    lastConfidence: state.lastConfidence,
                    consecutiveErrors: state.consecutiveErrors
                )
                return PedagogicalTransition(
                    previousState: state,
                    nextState: next,
                    directive: .deliverHint(nextRung)
                )

            case .exhausted:
                let next = PedagogicalState(
                    phase: .repairMisconception,
                    conceptID: state.conceptID,
                    hintRung: HintLadder.reset(),
                    conceptsExplainedSinceLastCheck: 0,
                    lastConfidence: state.lastConfidence,
                    consecutiveErrors: state.consecutiveErrors
                )
                return PedagogicalTransition(
                    previousState: state,
                    nextState: next,
                    directive: .repairMisconception
                )
            }

        default:
            return ignored(
                state,
                reason: "hintEscalated is only valid during activeCheck, transferChallenge, or hintLadder."
            )
        }
    }

    private static func forceActiveCheck(from state: PedagogicalState) -> PedagogicalTransition {
        let next = PedagogicalState(
            phase: .activeCheck,
            conceptID: state.conceptID,
            hintRung: HintLadder.reset(),
            conceptsExplainedSinceLastCheck: state.conceptsExplainedSinceLastCheck,
            lastConfidence: state.lastConfidence,
            consecutiveErrors: state.consecutiveErrors
        )
        return PedagogicalTransition(
            previousState: state,
            nextState: next,
            directive: .forceActiveCheck
        )
    }

    private static func ignored(
        _ state: PedagogicalState,
        reason: String
    ) -> PedagogicalTransition {
        PedagogicalTransition(
            previousState: state,
            nextState: state,
            directive: .ignored(reason: reason)
        )
    }
}
