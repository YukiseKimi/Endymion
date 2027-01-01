import Foundation

/// Recall quality rating used by the FSRS spaced-repetition scheduler.
public enum FSRSRating: Int, Codable, Sendable, Equatable, Hashable, CaseIterable {
    case again = 1
    case hard = 2
    case good = 3
    case easy = 4
}

/// Output of scheduling a review for a `ReviewCard`.
public struct FSRSScheduleResult: Sendable, Equatable {
    /// Updated review card with new stability, difficulty, counters, and due date.
    public let card: ReviewCard
    /// Scheduled interval in fractional days (`>= 0`).
    public let intervalDays: Double
    /// Estimated retrievability (`0.0...1.0`) immediately prior to this review.
    public let retrievability: Double

    public init(card: ReviewCard, intervalDays: Double, retrievability: Double) {
        self.card = card
        self.intervalDays = intervalDays
        self.retrievability = retrievability
    }
}

/// Pure-Swift FSRS-5 spaced-repetition scheduler with hypercorrection support.
///
/// Implements the power forgetting curve, difficulty mean-reversion with linear damping,
/// recall/lapse/same-day stability updates, and shortened intervals for high-confidence errors.
public struct FSRSScheduler: Sendable, Equatable {
    /// Standard FSRS-5 default 19-parameter weight vector (`w[0...18]`).
    public static let defaultWeights: [Double] = [
        0.40255, 1.18385, 3.173, 15.69105,
        7.1949, 0.5345, 1.4604, 0.0046,
        1.54575, 0.1192, 1.01925,
        1.9395, 0.11, 0.29605, 2.2698,
        0.2315, 2.9898,
        0.51655, 0.6621
    ]

    public static let minimumDifficulty: Double = 1.0
    public static let maximumDifficulty: Double = 10.0
    public static let minimumStability: Double = 0.001
    public static let maximumIntervalDays: Double = 36_500.0
    public static let defaultDesiredRetention: Double = 0.9
    public static let defaultHypercorrectionFactor: Double = 0.5

    // FSRS-4.5 / FSRS-5 forgetting-curve constants: R(t, S) = (1 + FACTOR * t / S)^DECAY,
    // calibrated so that R(S, S) == 0.9 exactly.
    private static let factor: Double = 19.0 / 81.0
    private static let decay: Double = -0.5
    private static let secondsPerDay: Double = 86_400.0

    public let weights: [Double]
    public let hypercorrectionFactor: Double

    /// Creates an FSRS scheduler.
    ///
    /// - Parameters:
    ///   - weights: 19 finite FSRS-5 parameters. Falls back to `defaultWeights` if invalid.
    ///   - hypercorrectionFactor: Multiplier in `(0, 1)` applied to high-confidence errors
    ///     so confidently held misconceptions resurface sooner. Clamped to `0.1...0.95`.
    public init(
        weights: [Double] = FSRSScheduler.defaultWeights,
        hypercorrectionFactor: Double = FSRSScheduler.defaultHypercorrectionFactor
    ) {
        if weights.count == Self.defaultWeights.count && weights.allSatisfy(\.isFinite) {
            self.weights = weights
        } else {
            self.weights = Self.defaultWeights
        }

        if hypercorrectionFactor.isFinite {
            self.hypercorrectionFactor = min(max(hypercorrectionFactor, 0.1), 0.95)
        } else {
            self.hypercorrectionFactor = Self.defaultHypercorrectionFactor
        }
    }

    /// Computes estimated recall probability `R(t, S)` on `[0.0, 1.0]`.
    public func retrievability(elapsedDays: Double, stability: Double) -> Double {
        guard !stability.isNaN, stability > 0.0, !elapsedDays.isNaN else {
            return 0.0
        }
        if elapsedDays <= 0.0 {
            return 1.0
        }
        if elapsedDays.isInfinite {
            return 0.0
        }
        if stability.isInfinite {
            return 1.0
        }
        let base = 1.0 + Self.factor * (elapsedDays / stability)
        guard base.isFinite, base > 0.0 else {
            return 0.0
        }
        let value = pow(base, Self.decay)
        guard value.isFinite else {
            return 0.0
        }
        return min(max(value, 0.0), 1.0)
    }

    /// Computes the target interval in days for a given stability and desired retention.
    public func intervalDays(
        forStability stability: Double,
        desiredRetention: Double = FSRSScheduler.defaultDesiredRetention
    ) -> Double {
        let safeStability = clampStability(stability)
        let safeRetention = clampRetention(desiredRetention)
        let raw = (safeStability / Self.factor) * (pow(safeRetention, 1.0 / Self.decay) - 1.0)
        guard raw.isFinite else {
            return 0.0
        }
        return min(max(raw, 0.0), Self.maximumIntervalDays)
    }

    /// Schedules the next review for `card` given `rating` at timestamp `now`.
    ///
    /// When `highConfidenceError` is `true`, the hypercorrection multiplier shortens the
    /// resulting stability and interval so confident misconceptions resurface sooner.
    public func schedule(
        card: ReviewCard,
        rating: FSRSRating,
        now: Date = Date(),
        desiredRetention: Double = FSRSScheduler.defaultDesiredRetention,
        highConfidenceError: Bool = false
    ) -> FSRSScheduleResult {
        let safeRetention = clampRetention(desiredRetention)
        let isInitialReview = card.reps <= 0 || card.fsrsStability.isNaN || card.fsrsStability <= 0.0

        let priorRetrievability: Double
        var newStability: Double
        let newDifficulty: Double

        if isInitialReview {
            priorRetrievability = 0.0
            newStability = initialStability(for: rating)
            newDifficulty = initialDifficulty(for: rating)
        } else {
            let currentStability = clampStability(card.fsrsStability)
            let currentDifficulty = !card.fsrsDifficulty.isNaN
                ? clampDifficulty(card.fsrsDifficulty)
                : initialDifficulty(for: rating)

            let elapsedDays: Double
            if let lastReviewAt = card.lastReviewAt {
                elapsedDays = max(0.0, now.timeIntervalSince(lastReviewAt) / Self.secondsPerDay)
            } else {
                elapsedDays = 0.0
            }

            priorRetrievability = retrievability(elapsedDays: elapsedDays, stability: currentStability)
            newDifficulty = nextDifficulty(currentDifficulty, rating: rating)

            if elapsedDays < 1.0 {
                let shortTerm = shortTermStability(currentStability, rating: rating)
                newStability = rating == .again ? min(shortTerm, currentStability) : shortTerm
            } else if rating == .again {
                let lapse = lapseStability(
                    difficulty: currentDifficulty,
                    stability: currentStability,
                    retrievability: priorRetrievability
                )
                newStability = min(lapse, currentStability)
            } else {
                newStability = recallStability(
                    difficulty: currentDifficulty,
                    stability: currentStability,
                    retrievability: priorRetrievability,
                    rating: rating
                )
            }
        }

        newStability = clampStability(newStability)
        let clampedDifficulty = clampDifficulty(newDifficulty)

        let scheduledInterval: Double
        if highConfidenceError {
            newStability = clampStability(newStability * hypercorrectionFactor)
            let baseInterval = intervalDays(forStability: newStability, desiredRetention: safeRetention)
            scheduledInterval = min(max(baseInterval, 0.0), Self.maximumIntervalDays)
        } else {
            scheduledInterval = intervalDays(forStability: newStability, desiredRetention: safeRetention)
        }

        var updatedCard = card
        updatedCard.fsrsStability = newStability
        updatedCard.fsrsDifficulty = clampedDifficulty
        updatedCard.reps = max(0, card.reps) + 1
        updatedCard.lapses = max(0, card.lapses) + (rating == .again ? 1 : 0)
        updatedCard.lastReviewAt = now
        updatedCard.dueAt = now.addingTimeInterval(scheduledInterval * Self.secondsPerDay)

        return FSRSScheduleResult(
            card: updatedCard,
            intervalDays: scheduledInterval,
            retrievability: priorRetrievability
        )
    }

    // MARK: - FSRS-5 Core Equations

    private func initialStability(for rating: FSRSRating) -> Double {
        clampStability(weights[rating.rawValue - 1])
    }

    private func initialDifficulty(for rating: FSRSRating) -> Double {
        let grade = Double(rating.rawValue)
        let raw = weights[4] - exp(weights[5] * (grade - 1.0)) + 1.0
        return clampDifficulty(raw)
    }

    private func nextDifficulty(_ difficulty: Double, rating: FSRSRating) -> Double {
        let grade = Double(rating.rawValue)
        let delta = -weights[6] * (grade - 3.0)
        // Linear damping keeps extreme difficulty updates smooth near bounds.
        let damped = difficulty + delta * ((10.0 - difficulty) / 9.0)
        let meanReversionTarget = initialDifficulty(for: .easy)
        let updated = weights[7] * meanReversionTarget + (1.0 - weights[7]) * damped
        return clampDifficulty(updated)
    }

    private func shortTermStability(_ stability: Double, rating: FSRSRating) -> Double {
        let grade = Double(rating.rawValue)
        let multiplier = exp(weights[17] * (grade - 3.0 + weights[18]))
        return clampStability(stability * multiplier)
    }

    private func recallStability(
        difficulty: Double,
        stability: Double,
        retrievability: Double,
        rating: FSRSRating
    ) -> Double {
        let hardPenalty = (rating == .hard) ? weights[15] : 1.0
        let easyBonus = (rating == .easy) ? weights[16] : 1.0
        let growth = exp(weights[8])
            * (11.0 - difficulty)
            * pow(stability, -weights[9])
            * (exp(weights[10] * (1.0 - retrievability)) - 1.0)
            * hardPenalty
            * easyBonus
        let safeGrowth = growth.isFinite ? max(0.0, growth) : 0.0
        return clampStability(stability * (1.0 + safeGrowth))
    }

    private func lapseStability(
        difficulty: Double,
        stability: Double,
        retrievability: Double
    ) -> Double {
        let raw = weights[11]
            * pow(difficulty, -weights[12])
            * (pow(stability + 1.0, weights[13]) - 1.0)
            * exp(weights[14] * (1.0 - retrievability))
        return clampStability(raw)
    }

    private func clampDifficulty(_ value: Double) -> Double {
        guard !value.isNaN else {
            return (Self.minimumDifficulty + Self.maximumDifficulty) / 2.0
        }
        return min(max(value, Self.minimumDifficulty), Self.maximumDifficulty)
    }

    private func clampStability(_ value: Double) -> Double {
        guard !value.isNaN, value > 0.0 else {
            return Self.minimumStability
        }
        return min(max(value, Self.minimumStability), Self.maximumIntervalDays)
    }

    private func clampRetention(_ value: Double) -> Double {
        guard !value.isNaN else {
            return Self.defaultDesiredRetention
        }
        return min(max(value, 0.5), 0.99)
    }
}
