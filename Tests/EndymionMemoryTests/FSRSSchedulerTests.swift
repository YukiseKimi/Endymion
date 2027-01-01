import Foundation
import Testing
@testable import EndymionMemory

@Suite("FSRS Spaced-Repetition Scheduler", .timeLimit(.minutes(1)))
struct FSRSSchedulerTests {
    private let scheduler = FSRSScheduler()
    private let baseline = Date(timeIntervalSince1970: 1_700_000_000)

    private func makeNewCard(conceptID: String = "concept-1") -> ReviewCard {
        ReviewCard(id: "card-\(conceptID)", conceptID: conceptID, dueAt: baseline)
    }

    @Test("Retrievability curve satisfies boundary conditions and R(S, S) == 0.9")
    func retrievabilityCurveProperties() {
        #expect(scheduler.retrievability(elapsedDays: 0, stability: 5.0) == 1.0)
        #expect(abs(scheduler.retrievability(elapsedDays: 5.0, stability: 5.0) - 0.9) < 1e-12)
        #expect(abs(scheduler.retrievability(elapsedDays: 12.5, stability: 12.5) - 0.9) < 1e-12)

        let r1 = scheduler.retrievability(elapsedDays: 1.0, stability: 5.0)
        let r5 = scheduler.retrievability(elapsedDays: 5.0, stability: 5.0)
        let r20 = scheduler.retrievability(elapsedDays: 20.0, stability: 5.0)
        #expect(r1 > r5)
        #expect(r5 > r20)
        #expect(r20 > 0.0)

        // Invalid or zero stability yields 0.0 safely without NaN.
        #expect(scheduler.retrievability(elapsedDays: 1.0, stability: 0.0) == 0.0)
        #expect(scheduler.retrievability(elapsedDays: 1.0, stability: -2.0) == 0.0)
        #expect(scheduler.retrievability(elapsedDays: 1.0, stability: .nan) == 0.0)
    }

    @Test("Initial review intervals and stabilities strictly order again < hard < good < easy")
    func initialRatingsOrdering() {
        let card = makeNewCard()
        let again = scheduler.schedule(card: card, rating: .again, now: baseline)
        let hard = scheduler.schedule(card: card, rating: .hard, now: baseline)
        let good = scheduler.schedule(card: card, rating: .good, now: baseline)
        let easy = scheduler.schedule(card: card, rating: .easy, now: baseline)

        #expect(again.intervalDays < hard.intervalDays)
        #expect(hard.intervalDays < good.intervalDays)
        #expect(good.intervalDays < easy.intervalDays)

        #expect(again.card.fsrsStability < hard.card.fsrsStability)
        #expect(hard.card.fsrsStability < good.card.fsrsStability)
        #expect(good.card.fsrsStability < easy.card.fsrsStability)

        // Higher quality recall starts with lower difficulty.
        #expect(again.card.fsrsDifficulty > hard.card.fsrsDifficulty)
        #expect(hard.card.fsrsDifficulty > good.card.fsrsDifficulty)
        #expect(good.card.fsrsDifficulty > easy.card.fsrsDifficulty)

        #expect(again.card.reps == 1)
        #expect(again.card.lapses == 1)
        #expect(good.card.lapses == 0)
    }

    @Test("Repeated good and easy reviews grow stability monotonically, with easy outpacing good")
    func stabilityGrowsOnRepeatedSuccess() {
        var goodCard = makeNewCard(conceptID: "good-track")
        var easyCard = makeNewCard(conceptID: "easy-track")

        var goodTime = baseline
        var easyTime = baseline

        var previousGoodStability = 0.0
        var previousEasyStability = 0.0

        for step in 1...4 {
            let goodResult = scheduler.schedule(card: goodCard, rating: .good, now: goodTime)
            let easyResult = scheduler.schedule(card: easyCard, rating: .easy, now: easyTime)

            #expect(goodResult.card.fsrsStability > previousGoodStability)
            #expect(easyResult.card.fsrsStability > previousEasyStability)
            #expect(goodResult.card.reps == step)
            #expect(goodResult.card.lapses == 0)

            previousGoodStability = goodResult.card.fsrsStability
            previousEasyStability = easyResult.card.fsrsStability

            goodCard = goodResult.card
            easyCard = easyResult.card
            goodTime = goodCard.dueAt
            easyTime = easyCard.dueAt
        }

        #expect(easyCard.fsrsStability > goodCard.fsrsStability)
    }

    @Test("Lapse on a learned card drops stability, increments lapses, and raises difficulty")
    func lapseDropsStabilityAndIncrementsLapses() {
        let first = scheduler.schedule(card: makeNewCard(), rating: .good, now: baseline)
        let second = scheduler.schedule(card: first.card, rating: .good, now: first.card.dueAt)
        let priorStability = second.card.fsrsStability
        let priorDifficulty = second.card.fsrsDifficulty

        let lapseTime = second.card.dueAt
        let lapsed = scheduler.schedule(card: second.card, rating: .again, now: lapseTime)

        #expect(lapsed.card.fsrsStability < priorStability)
        #expect(lapsed.card.fsrsStability > 0.0)
        #expect(lapsed.card.lapses == 1)
        #expect(lapsed.card.reps == 3)
        #expect(lapsed.card.fsrsDifficulty > priorDifficulty)
        #expect(lapsed.intervalDays < second.intervalDays)
    }

    @Test("Difficulty stays clamped to 1.0...10.0 across extreme rating streaks")
    func difficultyClampingAtBothExtremes() {
        var hardCard = makeNewCard(conceptID: "all-again")
        var easyCard = makeNewCard(conceptID: "all-easy")
        var now = baseline

        for _ in 0..<25 {
            hardCard = scheduler.schedule(card: hardCard, rating: .again, now: now).card
            easyCard = scheduler.schedule(card: easyCard, rating: .easy, now: now).card

            #expect(hardCard.fsrsDifficulty >= 1.0 && hardCard.fsrsDifficulty <= 10.0)
            #expect(easyCard.fsrsDifficulty >= 1.0 && easyCard.fsrsDifficulty <= 10.0)
            #expect(hardCard.fsrsStability > 0.0 && hardCard.fsrsStability.isFinite)
            #expect(easyCard.fsrsStability > 0.0 && easyCard.fsrsStability.isFinite)

            now = now.addingTimeInterval(2 * 86_400)
        }

        // Verify a card pinned at maximum difficulty still recovers downward on .easy.
        var maxDifficultyCard = hardCard
        maxDifficultyCard.fsrsDifficulty = 10.0
        let recovered = scheduler.schedule(card: maxDifficultyCard, rating: .easy, now: now)
        #expect(recovered.card.fsrsDifficulty < 10.0)
        #expect(recovered.card.fsrsDifficulty >= 1.0)
    }

    @Test("High-confidence error applies hypercorrection shortening to interval and dueAt")
    func hypercorrectionShortensInterval() {
        // Case 1: initial misconception
        let freshCard = makeNewCard(conceptID: "hyper-initial")
        let normalInitial = scheduler.schedule(
            card: freshCard,
            rating: .again,
            now: baseline,
            highConfidenceError: false
        )
        let hyperInitial = scheduler.schedule(
            card: freshCard,
            rating: .again,
            now: baseline,
            highConfidenceError: true
        )
        #expect(hyperInitial.intervalDays < normalInitial.intervalDays)
        #expect(hyperInitial.card.dueAt < normalInitial.card.dueAt)
        #expect(hyperInitial.card.fsrsStability > 0.0)

        // Case 2: lapse on a previously learned card
        let learned = scheduler.schedule(card: makeNewCard(conceptID: "hyper-lapse"), rating: .good, now: baseline).card
        let reviewTime = learned.dueAt
        let normalLapse = scheduler.schedule(
            card: learned,
            rating: .again,
            now: reviewTime,
            highConfidenceError: false
        )
        let hyperLapse = scheduler.schedule(
            card: learned,
            rating: .again,
            now: reviewTime,
            highConfidenceError: true
        )
        #expect(hyperLapse.intervalDays < normalLapse.intervalDays)
        #expect(hyperLapse.card.dueAt < normalLapse.card.dueAt)
        #expect(abs(hyperLapse.intervalDays - normalLapse.intervalDays * scheduler.hypercorrectionFactor) < 1e-9)
    }

    @Test("Floating-point guards handle NaN/negative stability and NaN retention safely")
    func guardsAgainstNaNAndNegativeStability() {
        for badStability in [Double.nan, -5.0, 0.0] {
            let corrupt = ReviewCard(
                id: "corrupt-s",
                conceptID: "c-bad-s",
                fsrsStability: badStability,
                fsrsDifficulty: 5.0,
                reps: 3,
                lapses: 0,
                dueAt: baseline,
                lastReviewAt: baseline.addingTimeInterval(-86_400)
            )
            let result = scheduler.schedule(
                card: corrupt,
                rating: .good,
                now: baseline,
                desiredRetention: .nan
            )
            #expect(result.card.fsrsStability.isFinite && result.card.fsrsStability > 0.0)
            #expect(result.card.fsrsDifficulty.isFinite && (1.0...10.0).contains(result.card.fsrsDifficulty))
            #expect(result.intervalDays.isFinite && result.intervalDays >= 0.0)
            #expect(result.retrievability == 0.0)
        }
    }

    @Test("Learned card handles corrupt difficulty (+inf/NaN), +inf stability, and backwards clock skew")
    func guardsLearnedCardCorruptDifficultyAndClockSkew() {
        let futureLastReview = baseline.addingTimeInterval(10 * 86_400)

        // +infinity difficulty clamps to 10.0 (upper bound) rather than resetting to midpoint 5.5.
        let infDifficultyCard = ReviewCard(
            id: "inf-d",
            conceptID: "c-inf-d",
            fsrsStability: 5.0,
            fsrsDifficulty: .infinity,
            reps: 3,
            lapses: 0,
            dueAt: baseline,
            lastReviewAt: futureLastReview
        )
        let infResult = scheduler.schedule(card: infDifficultyCard, rating: .again, now: baseline)
        #expect(infResult.retrievability == 1.0)
        #expect(infResult.card.fsrsDifficulty > 9.9 && infResult.card.fsrsDifficulty <= 10.0)
        #expect(infResult.card.fsrsStability.isFinite && infResult.card.fsrsStability > 0.0)
        #expect(infResult.intervalDays.isFinite && infResult.intervalDays >= 0.0)

        // NaN difficulty falls back safely while keeping learned stability and clamping negative elapsed time.
        let nanDifficultyCard = ReviewCard(
            id: "nan-d",
            conceptID: "c-nan-d",
            fsrsStability: 5.0,
            fsrsDifficulty: .nan,
            reps: 3,
            lapses: 0,
            dueAt: baseline,
            lastReviewAt: futureLastReview
        )
        let nanResult = scheduler.schedule(card: nanDifficultyCard, rating: .good, now: baseline)
        #expect(nanResult.retrievability == 1.0)
        #expect(nanResult.card.fsrsDifficulty.isFinite && (1.0...10.0).contains(nanResult.card.fsrsDifficulty))
        #expect(nanResult.card.fsrsStability.isFinite && nanResult.card.fsrsStability > 0.0)

        // +infinity stability clamps to maximumIntervalDays rather than collapsing to minimumStability.
        let infStabilityCard = ReviewCard(
            id: "inf-s",
            conceptID: "c-inf-s",
            fsrsStability: .infinity,
            fsrsDifficulty: 5.0,
            reps: 3,
            lapses: 0,
            dueAt: baseline,
            lastReviewAt: baseline.addingTimeInterval(-86_400)
        )
        let infStabilityResult = scheduler.schedule(card: infStabilityCard, rating: .good, now: baseline)
        #expect(infStabilityResult.card.fsrsStability == FSRSScheduler.maximumIntervalDays)
        #expect(abs(infStabilityResult.intervalDays - FSRSScheduler.maximumIntervalDays) < 1e-6)
    }

    @Test("Retrievability clamps negative elapsed days to 1.0")
    func retrievabilityClampsNegativeElapsedDays() {
        #expect(scheduler.retrievability(elapsedDays: -5.0, stability: 5.0) == 1.0)
        #expect(scheduler.retrievability(elapsedDays: -0.001, stability: 0.5) == 1.0)
    }

    @Test("Same-day review updates stability via FSRS-5 short-term rule")
    func sameDayReviewUpdatesStability() {
        let first = scheduler.schedule(card: makeNewCard(), rating: .good, now: baseline)
        let twoHoursLater = baseline.addingTimeInterval(2 * 3_600)

        let sameDayGood = scheduler.schedule(card: first.card, rating: .good, now: twoHoursLater)
        let sameDayAgain = scheduler.schedule(card: first.card, rating: .again, now: twoHoursLater)

        #expect(sameDayGood.card.fsrsStability > first.card.fsrsStability)
        #expect(sameDayAgain.card.fsrsStability < first.card.fsrsStability)
        #expect(sameDayAgain.card.lapses == 1)
    }
}
