import Foundation

/// Post-turn action driven by prediction-error and hypercorrection dynamics
/// (Butterfield & Metcalfe).
public enum HypercorrectionAction: Sendable, Equatable, Codable {
    /// No special hypercorrection intervention needed.
    case none
    /// Mild prediction error or fragile low-confidence recall: affirm or lightly reinforce.
    case reinforce
    /// High-confidence error (`correct == false && confidence == 3`): trigger explicit
    /// corrective contrast and prioritize extra FSRS review weight (`> 1.0`).
    case highConfidenceRepair(extraReviewWeight: Double)
}

/// Pure-Swift FSRS rating recommendation mapped from check outcome, confidence, and error streak.
public enum RecommendedFSRSRating: String, Sendable, Equatable, Hashable, Codable, CaseIterable {
    case again
    case hard
    case good
    case easy
}

/// Pure input payload for ``BookkeepingAnalyzer``.
public struct TurnBookkeepingInput: Sendable, Equatable {
    public let conceptID: String
    public let phase: PedagogicalPhase
    public let correct: Bool
    /// Self-reported confidence on a 1–3 scale (`1` = low, `2` = medium, `3` = high), or `nil`.
    public let confidence: Int?
    /// Prior EMA calibration bias in `[-1.0, +1.0]` (`> 0` overconfident, `< 0` underconfident).
    public let previousCalibrationBias: Double
    public let consecutiveErrors: Int
    public let misconceptionDetected: Bool
    /// Exponential moving average smoothing factor in `[0.0, 1.0]`.
    public let smoothingAlpha: Double

    public init(
        conceptID: String,
        phase: PedagogicalPhase,
        correct: Bool,
        confidence: Int?,
        previousCalibrationBias: Double = 0.0,
        consecutiveErrors: Int = 0,
        misconceptionDetected: Bool = false,
        smoothingAlpha: Double = BookkeepingAnalyzer.defaultSmoothingAlpha
    ) {
        self.conceptID = conceptID
        self.phase = phase
        self.correct = correct
        self.confidence = confidence
        self.previousCalibrationBias = previousCalibrationBias.isFinite
            ? min(max(previousCalibrationBias, -1.0), 1.0)
            : 0.0
        self.consecutiveErrors = max(consecutiveErrors, 0)
        self.misconceptionDetected = misconceptionDetected
        self.smoothingAlpha = smoothingAlpha.isFinite
            ? min(max(smoothingAlpha, 0.0), 1.0)
            : BookkeepingAnalyzer.defaultSmoothingAlpha
    }
}

/// Deterministic post-turn bookkeeping output ready to be persisted asynchronously by `EndymionCore`.
public struct BookkeepingAnalysis: Sendable, Equatable {
    public let conceptID: String
    /// Updated EMA calibration bias in `[-1.0, +1.0]`: positive = overconfident, negative = underconfident.
    public let updatedCalibrationBias: Double
    /// Instantaneous signed calibration error for this turn (`expectedAccuracy - actualAccuracy`),
    /// or `nil` when no learner confidence was supplied.
    public let sampleCalibrationError: Double?
    public let hypercorrectionAction: HypercorrectionAction
    public let recommendedFSRSRating: RecommendedFSRSRating
    public let shouldLogMisconception: Bool

    public init(
        conceptID: String,
        updatedCalibrationBias: Double,
        sampleCalibrationError: Double?,
        hypercorrectionAction: HypercorrectionAction,
        recommendedFSRSRating: RecommendedFSRSRating,
        shouldLogMisconception: Bool
    ) {
        self.conceptID = conceptID
        self.updatedCalibrationBias = updatedCalibrationBias
        self.sampleCalibrationError = sampleCalibrationError
        self.hypercorrectionAction = hypercorrectionAction
        self.recommendedFSRSRating = recommendedFSRSRating
        self.shouldLogMisconception = shouldLogMisconception
    }
}

/// Pure-Swift post-turn calibration and hypercorrection calculator.
///
/// Decoupled from SQLite/GRDB so `EndymionCore` can run bookkeeping asynchronously
/// after streaming a tutor reply and unit tests stay 100% deterministic.
public enum BookkeepingAnalyzer {
    /// Default EMA smoothing weight balancing responsiveness with stability across turns.
    public static let defaultSmoothingAlpha: Double = 0.3

    /// Computes updated `calibrationBias`, ``HypercorrectionAction``, FSRS rating hint,
    /// and misconception-logging flag from a completed turn.
    public static func analyze(_ input: TurnBookkeepingInput) -> BookkeepingAnalysis {
        let clampedConfidence = input.confidence.map { min(max($0, 1), 3) }

        let sampleError: Double?
        let updatedBias: Double

        if let confidence = clampedConfidence {
            // Map 1 -> 0.0, 2 -> 0.5, 3 -> 1.0 subjective accuracy expectation.
            // A diagnosed misconception means the underlying mental model was wrong even if
            // the surface guess happened to match.
            let expectedAccuracy = Double(confidence - 1) / 2.0
            let actualAccuracy = (input.correct && !input.misconceptionDetected) ? 1.0 : 0.0
            let error = expectedAccuracy - actualAccuracy
            sampleError = error

            let ema = (1.0 - input.smoothingAlpha) * input.previousCalibrationBias
                + input.smoothingAlpha * error
            updatedBias = min(max(ema, -1.0), 1.0)
        } else {
            sampleError = nil
            updatedBias = input.previousCalibrationBias
        }

        let action = computeHypercorrectionAction(
            correct: input.correct,
            clampedConfidence: clampedConfidence,
            consecutiveErrors: input.consecutiveErrors,
            misconceptionDetected: input.misconceptionDetected
        )

        let rating = recommendFSRSRating(
            correct: input.correct,
            phase: input.phase,
            clampedConfidence: clampedConfidence,
            consecutiveErrors: input.consecutiveErrors,
            misconceptionDetected: input.misconceptionDetected
        )

        let isHighConfidenceMiss = (!input.correct || input.misconceptionDetected) && clampedConfidence == 3
        let shouldLogMisconception = input.misconceptionDetected || isHighConfidenceMiss

        return BookkeepingAnalysis(
            conceptID: input.conceptID,
            updatedCalibrationBias: updatedBias,
            sampleCalibrationError: sampleError,
            hypercorrectionAction: action,
            recommendedFSRSRating: rating,
            shouldLogMisconception: shouldLogMisconception
        )
    }

    /// Direct convenience overload without manually building ``TurnBookkeepingInput``.
    public static func analyze(
        conceptID: String,
        phase: PedagogicalPhase,
        correct: Bool,
        confidence: Int?,
        previousCalibrationBias: Double = 0.0,
        consecutiveErrors: Int = 0,
        misconceptionDetected: Bool = false,
        smoothingAlpha: Double = defaultSmoothingAlpha
    ) -> BookkeepingAnalysis {
        analyze(
            TurnBookkeepingInput(
                conceptID: conceptID,
                phase: phase,
                correct: correct,
                confidence: confidence,
                previousCalibrationBias: previousCalibrationBias,
                consecutiveErrors: consecutiveErrors,
                misconceptionDetected: misconceptionDetected,
                smoothingAlpha: smoothingAlpha
            )
        )
    }

    // MARK: - Private Calculations

    private static func computeHypercorrectionAction(
        correct: Bool,
        clampedConfidence: Int?,
        consecutiveErrors: Int,
        misconceptionDetected: Bool
    ) -> HypercorrectionAction {
        guard let confidence = clampedConfidence else {
            return .none
        }

        if !correct || misconceptionDetected {
            switch confidence {
            case 3:
                // High-confidence miss or high-confidence misconception: strong hypercorrection
                // repair with scaled extra FSRS review weight.
                let baseWeight = misconceptionDetected ? 2.0 : 1.5
                let streakBonus = 0.25 * Double(max(consecutiveErrors - 1, 0))
                let totalWeight = min(baseWeight + streakBonus, 3.0)
                return .highConfidenceRepair(extraReviewWeight: totalWeight)
            case 2:
                return .reinforce
            default:
                return .none
            }
        } else {
            // Low-confidence correct answer indicates fragile or lucky retrieval: reinforce!
            if confidence == 1 {
                return .reinforce
            }
            return .none
        }
    }

    private static func recommendFSRSRating(
        correct: Bool,
        phase: PedagogicalPhase,
        clampedConfidence: Int?,
        consecutiveErrors: Int,
        misconceptionDetected: Bool
    ) -> RecommendedFSRSRating {
        guard correct && !misconceptionDetected else {
            return .again
        }
        // Scaffolded recoveries during hint ladder or misconception repair cap at `.hard`.
        if phase == .hintLadder || phase == .repairMisconception {
            return .hard
        }
        if clampedConfidence == 1 || consecutiveErrors > 0 {
            return .hard
        }
        if clampedConfidence == 3 && consecutiveErrors == 0 {
            return .easy
        }
        return .good
    }
}
