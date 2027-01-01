import Testing
@testable import EndymionPedagogy

@Suite("BookkeepingAnalyzer Calibration & Hypercorrection", .timeLimit(.minutes(1)))
struct BookkeepingAnalyzerTests {
    @Test("High-confidence wrong answer triggers highConfidenceRepair with >1.0 weight, positive bias shift, and misconception logging")
    func highConfidenceErrorTriggersHypercorrectionRepair() {
        let baseMiss = BookkeepingAnalyzer.analyze(
            conceptID: "raft-split-brain",
            phase: .activeCheck,
            correct: false,
            confidence: 3,
            previousCalibrationBias: 0.0,
            consecutiveErrors: 1,
            misconceptionDetected: false
        )

        #expect(baseMiss.sampleCalibrationError == 1.0)
        #expect(baseMiss.updatedCalibrationBias > 0.0)
        #expect(baseMiss.recommendedFSRSRating == .again)
        #expect(baseMiss.shouldLogMisconception)
        guard case .highConfidenceRepair(let baseWeight) = baseMiss.hypercorrectionAction else {
            Issue.record("Expected .highConfidenceRepair, got \(baseMiss.hypercorrectionAction)")
            return
        }
        #expect(baseWeight > 1.0)

        // Confirmed misconception + repeated error streak increases review priority further without exceeding cap.
        let escalatedMiss = BookkeepingAnalyzer.analyze(
            conceptID: "raft-split-brain",
            phase: .activeCheck,
            correct: false,
            confidence: 3,
            previousCalibrationBias: baseMiss.updatedCalibrationBias,
            consecutiveErrors: 3,
            misconceptionDetected: true
        )
        guard case .highConfidenceRepair(let escalatedWeight) = escalatedMiss.hypercorrectionAction else {
            Issue.record("Expected .highConfidenceRepair, got \(escalatedMiss.hypercorrectionAction)")
            return
        }
        #expect(escalatedWeight > baseWeight)
        #expect(escalatedWeight <= 3.0)
        #expect(escalatedMiss.updatedCalibrationBias > baseMiss.updatedCalibrationBias)
    }

    @Test("Low-confidence correct recall triggers reinforce and shifts calibration bias negative (underconfidence)")
    func lowConfidenceCorrectTriggersReinforceAndNegativeBias() {
        let result = BookkeepingAnalyzer.analyze(
            conceptID: "amortized-doubling",
            phase: .activeCheck,
            correct: true,
            confidence: 1,
            previousCalibrationBias: 0.0
        )

        #expect(result.sampleCalibrationError == -1.0)
        #expect(result.updatedCalibrationBias < 0.0)
        #expect(result.hypercorrectionAction == .reinforce)
        #expect(result.recommendedFSRSRating == .hard)
        #expect(!result.shouldLogMisconception)
    }

    @Test("EMA calibration bias converges toward +1 for sustained overconfidence, -1 for underconfidence, and back toward 0 when calibrated")
    func calibrationBiasEMAConvergence() {
        // 1. Sustained high-confidence misses converge toward +1.0.
        var overconfidentBias = 0.0
        for _ in 0..<15 {
            let analysis = BookkeepingAnalyzer.analyze(
                conceptID: "memory-barriers",
                phase: .activeCheck,
                correct: false,
                confidence: 3,
                previousCalibrationBias: overconfidentBias
            )
            #expect(analysis.updatedCalibrationBias >= overconfidentBias)
            overconfidentBias = analysis.updatedCalibrationBias
        }
        #expect(overconfidentBias > 0.95)
        #expect(overconfidentBias <= 1.0)

        // 2. Sustained calibrated outcomes (high-confidence correct) pull bias back down toward 0.0.
        var recoveredBias = overconfidentBias
        for _ in 0..<15 {
            let analysis = BookkeepingAnalyzer.analyze(
                conceptID: "memory-barriers",
                phase: .activeCheck,
                correct: true,
                confidence: 3,
                previousCalibrationBias: recoveredBias
            )
            #expect(analysis.hypercorrectionAction == .none)
            #expect(analysis.recommendedFSRSRating == .easy)
            #expect(analysis.updatedCalibrationBias <= recoveredBias)
            recoveredBias = analysis.updatedCalibrationBias
        }
        #expect(abs(recoveredBias) < 0.05)

        // 3. Sustained low-confidence correct hits converge toward -1.0.
        var underconfidentBias = 0.0
        for _ in 0..<15 {
            let analysis = BookkeepingAnalyzer.analyze(
                conceptID: "memory-barriers",
                phase: .activeCheck,
                correct: true,
                confidence: 1,
                previousCalibrationBias: underconfidentBias
            )
            #expect(analysis.updatedCalibrationBias <= underconfidentBias)
            underconfidentBias = analysis.updatedCalibrationBias
        }
        #expect(underconfidentBias < -0.95)
        #expect(underconfidentBias >= -1.0)
    }

    @Test("Misconception detection caps FSRS at .again (and triggers highConfidenceRepair when confidence == 3), even if surface answer is correct")
    func misconceptionDetectedCapsFSRSRatingAndTriggersRepair() {
        let highConfLucky = BookkeepingAnalyzer.analyze(
            conceptID: "raft-election",
            phase: .activeCheck,
            correct: true,
            confidence: 3,
            previousCalibrationBias: 0.0,
            consecutiveErrors: 0,
            misconceptionDetected: true
        )
        #expect(highConfLucky.recommendedFSRSRating == .again)
        #expect(highConfLucky.shouldLogMisconception)
        #expect(highConfLucky.updatedCalibrationBias > 0.0)
        if case .highConfidenceRepair(let weight) = highConfLucky.hypercorrectionAction {
            #expect(weight >= 2.0)
        } else {
            Issue.record("Expected .highConfidenceRepair on high-confidence misconception, got \(highConfLucky.hypercorrectionAction)")
        }

        let medConfLucky = BookkeepingAnalyzer.analyze(
            conceptID: "raft-election",
            phase: .activeCheck,
            correct: true,
            confidence: 2,
            previousCalibrationBias: 0.0,
            consecutiveErrors: 0,
            misconceptionDetected: true
        )
        #expect(medConfLucky.recommendedFSRSRating == .again)
        #expect(medConfLucky.hypercorrectionAction == .reinforce)
        #expect(medConfLucky.shouldLogMisconception)
    }

    @Test("Scaffolded recoveries in hintLadder and repairMisconception cap FSRS rating at .hard")
    func scaffoldedPhasesCapFSRSRatingAtHard() {
        for phase in [PedagogicalPhase.hintLadder, .repairMisconception] {
            let analysis = BookkeepingAnalyzer.analyze(
                conceptID: "tlb-shootdown",
                phase: phase,
                correct: true,
                confidence: 3,
                previousCalibrationBias: 0.0,
                consecutiveErrors: 0,
                misconceptionDetected: false
            )
            #expect(analysis.recommendedFSRSRating == .hard)
        }
    }

    @Test("Missing confidence preserves previous calibration bias unchanged and emits .none hypercorrection")
    func missingConfidencePreservesBias() {
        let result = BookkeepingAnalyzer.analyze(
            conceptID: "wal-checkpoint",
            phase: .activeCheck,
            correct: true,
            confidence: nil,
            previousCalibrationBias: 0.42
        )

        #expect(result.sampleCalibrationError == nil)
        #expect(result.updatedCalibrationBias == 0.42)
        #expect(result.hypercorrectionAction == .none)
        #expect(result.recommendedFSRSRating == .good)
    }

    @Test("Out-of-range inputs are safely clamped within [-1.0, +1.0] and 1...3 confidence bounds")
    func boundaryClampingPreventsInvalidBias() {
        let highOutOfBounds = BookkeepingAnalyzer.analyze(
            conceptID: "edge",
            phase: .activeCheck,
            correct: false,
            confidence: 99,
            previousCalibrationBias: 5.0,
            smoothingAlpha: 2.0
        )
        #expect(highOutOfBounds.updatedCalibrationBias == 1.0)
        if case .highConfidenceRepair(let weight) = highOutOfBounds.hypercorrectionAction {
            #expect(weight > 1.0)
        } else {
            Issue.record("Expected clamped confidence 99 -> 3 to trigger .highConfidenceRepair")
        }

        let lowOutOfBounds = BookkeepingAnalyzer.analyze(
            conceptID: "edge",
            phase: .activeCheck,
            correct: true,
            confidence: -5,
            previousCalibrationBias: -5.0,
            smoothingAlpha: -1.0
        )
        #expect(lowOutOfBounds.updatedCalibrationBias == -1.0)
        #expect(lowOutOfBounds.hypercorrectionAction == .reinforce)

        let nonFinite = BookkeepingAnalyzer.analyze(
            conceptID: "edge",
            phase: .activeCheck,
            correct: false,
            confidence: 3,
            previousCalibrationBias: .nan,
            smoothingAlpha: .infinity
        )
        #expect(nonFinite.updatedCalibrationBias.isFinite)
        #expect((-1.0...1.0).contains(nonFinite.updatedCalibrationBias))
        #expect(abs(nonFinite.updatedCalibrationBias - BookkeepingAnalyzer.defaultSmoothingAlpha) < 1e-9)
    }
}
