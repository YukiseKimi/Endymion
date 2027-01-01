import Foundation
import Testing
@testable import EndymionPedagogy

@Suite("PedagogicalStateMachine & HintLadder", .timeLimit(.minutes(1)))
struct PedagogicalStateMachineTests {
    @Test("Full happy-path walkthrough with due reviews progresses cleanly through every CRA phase")
    func fullHappyPathWithWarmUp() {
        var state = PedagogicalState.initial(conceptID: "swift-actors", hasDueReviews: true)
        #expect(state.phase == .warmUpReview)

        let steps: [(PedagogicalEvent, PedagogicalPhase, TransitionDirective)] = [
            (.warmUpCompleted, .diagnosePrior, .proceed),
            (.priorDiagnosed, .intuitionAndAnchor, .proceed),
            (.intuitionConfirmed, .concreteTrace, .proceed),
            (.workedExampleShown, .activeCheck, .proceed),
            (.learnerAnswered(correct: true, confidence: 2, misconceptionDetected: false), .formalizeAndName, .proceed),
            (.formalizationLocked, .transferChallenge, .proceed),
            (.transferSolved, .consolidate, .consolidateMastery)
        ]

        for (event, expectedPhase, expectedDirective) in steps {
            let result = PedagogicalStateMachine.transition(state, on: event)
            #expect(result.nextState.phase == expectedPhase)
            #expect(result.directive == expectedDirective)
            #expect(result.didChangePhase)
            state = result.nextState
        }

        #expect(state.hintRung == HintLadder.inactiveRung)
        #expect(state.consecutiveErrors == 0)
        #expect(state.conceptsExplainedSinceLastCheck == 0)
    }

    @Test("Session without due reviews starts directly at diagnosePrior")
    func startSessionWithoutDueReviews() {
        let initial = PedagogicalState(phase: .hintLadder, conceptID: "raft-election", hintRung: 2, consecutiveErrors: 3)
        #expect(initial.hintRung == 2)
        let transition = PedagogicalStateMachine.transition(initial, on: .startSession(hasDueReviews: false))

        #expect(transition.nextState.phase == .diagnosePrior)
        #expect(transition.nextState.hintRung == 0)
        #expect(transition.nextState.consecutiveErrors == 0)
        #expect(transition.nextState.conceptsExplainedSinceLastCheck == 0)
        #expect(transition.nextState.lastConfidence == nil)
    }

    @Test("PedagogicalState makes illegal hintRung/hintOrigin/phase combinations impossible across init and JSON decoding")
    func pedagogicalStateNormalizesIllegalCombinations() throws {
        // Non-hint phase forces hintRung to 0 and hintOrigin to nil; hintLadder forces 1...4 and non-nil origin.
        let nonHint = PedagogicalState(
            phase: .formalizeAndName,
            conceptID: "wal",
            hintRung: 3,
            hintOrigin: .transferChallenge
        )
        #expect(nonHint.hintRung == 0)
        #expect(nonHint.activeHintRung == nil)
        #expect(nonHint.hintOrigin == nil)

        let zeroHint = PedagogicalState(phase: .hintLadder, conceptID: "wal", hintRung: 0)
        #expect(zeroHint.hintRung == 1)
        #expect(zeroHint.activeHintRung == .rung1ConceptualNudge)
        #expect(zeroHint.hintOrigin == .activeCheck)

        let corruptedNonHintJSON = Data("""
            {
                "phase": "formalizeAndName",
                "conceptID": "wal",
                "hintRung": 4,
                "hintOrigin": "transferChallenge",
                "conceptsExplainedSinceLastCheck": -5,
                "lastConfidence": 9,
                "consecutiveErrors": -2
            }
            """.utf8)
        let decodedNonHint = try JSONDecoder().decode(PedagogicalState.self, from: corruptedNonHintJSON)
        #expect(decodedNonHint.hintRung == 0)
        #expect(decodedNonHint.hintOrigin == nil)
        #expect(decodedNonHint.conceptsExplainedSinceLastCheck == 0)
        #expect(decodedNonHint.lastConfidence == 3)
        #expect(decodedNonHint.consecutiveErrors == 0)

        // Decoding .hintLadder without hintOrigin defaults hintOrigin to .activeCheck and clamps hintRung into 1...4.
        let missingOriginJSON = Data("""
            {
                "phase": "hintLadder",
                "conceptID": "wal",
                "hintRung": 0
            }
            """.utf8)
        let decodedHint = try JSONDecoder().decode(PedagogicalState.self, from: missingOriginJSON)
        #expect(decodedHint.hintRung == 1)
        #expect(decodedHint.hintOrigin == .activeCheck)
    }

    @Test("Transfer-origin hint ladder returns to consolidate on rungs 1-3 and transferChallenge on rung 4")
    func transferOriginHintLadderRouting() {
        let transferState = PedagogicalState(phase: .transferChallenge, conceptID: "raft-quorum")

        // Entering hint ladder from transferChallenge records .transferChallenge origin.
        let miss = PedagogicalStateMachine.transition(
            transferState,
            on: .learnerAnswered(correct: false, confidence: 2, misconceptionDetected: false)
        )
        #expect(miss.nextState.phase == .hintLadder)
        #expect(miss.nextState.hintRung == 1)
        #expect(miss.nextState.hintOrigin == .transferChallenge)

        // Escalating preserves .transferChallenge origin.
        let rung2 = PedagogicalStateMachine.transition(miss.nextState, on: .hintEscalated)
        #expect(rung2.nextState.phase == .hintLadder)
        #expect(rung2.nextState.hintRung == 2)
        #expect(rung2.nextState.hintOrigin == .transferChallenge)

        // Solving on rung 1-3 with .transferChallenge origin advances directly to .consolidate.
        for rung in 1...3 {
            let hintState = PedagogicalState(
                phase: .hintLadder,
                conceptID: "raft-quorum",
                hintRung: rung,
                hintOrigin: .transferChallenge
            )
            let solved = PedagogicalStateMachine.transition(
                hintState,
                on: .learnerAnswered(correct: true, confidence: 2, misconceptionDetected: false)
            )
            #expect(solved.nextState.phase == .consolidate)
            #expect(solved.nextState.hintOrigin == nil)
            #expect(solved.nextState.hintRung == 0)
            #expect(solved.directive == .consolidateMastery)
        }

        // Solving on rung 4 with .transferChallenge origin routes back to .transferChallenge for unassisted check.
        let rung4Transfer = PedagogicalState(
            phase: .hintLadder,
            conceptID: "raft-quorum",
            hintRung: 4,
            hintOrigin: .transferChallenge
        )
        let rung4Solved = PedagogicalStateMachine.transition(
            rung4Transfer,
            on: .learnerAnswered(correct: true, confidence: 2, misconceptionDetected: false)
        )
        #expect(rung4Solved.nextState.phase == .transferChallenge)
        #expect(rung4Solved.nextState.hintOrigin == nil)
        #expect(rung4Solved.nextState.hintRung == 0)
        #expect(rung4Solved.directive == .requireFollowUpTransferCheck)
    }

    @Test("Diagnosed misconception overrides surface-correct answers and triggers hypercorrection when confidence == 3")
    func misconceptionDetectedOverridesCorrectAnswer() {
        let phases: [PedagogicalState] = [
            PedagogicalState(phase: .activeCheck, conceptID: "mutex"),
            PedagogicalState(phase: .hintLadder, conceptID: "mutex", hintRung: 2, hintOrigin: .activeCheck),
            PedagogicalState(phase: .transferChallenge, conceptID: "mutex"),
            PedagogicalState(phase: .repairMisconception, conceptID: "mutex")
        ]

        for state in phases {
            // Right final answer for the wrong conceptual reason at confidence 2 -> repairMisconception.
            let midConf = PedagogicalStateMachine.transition(
                state,
                on: .learnerAnswered(correct: true, confidence: 2, misconceptionDetected: true)
            )
            #expect(midConf.nextState.phase == .repairMisconception)
            #expect(midConf.nextState.hintRung == 0)
            #expect(midConf.nextState.hintOrigin == nil)
            #expect(midConf.directive == .repairMisconception)

            // Right final answer with high-confidence misconception (confidence 3) -> hypercorrection contrast.
            let highConf = PedagogicalStateMachine.transition(
                state,
                on: .learnerAnswered(correct: true, confidence: 3, misconceptionDetected: true)
            )
            #expect(highConf.nextState.phase == .repairMisconception)
            #expect(highConf.directive == .triggerHypercorrectionContrast)
        }
    }

    @Test("formalizationLocked always transitions formalizeAndName to transferChallenge without detouring to activeCheck")
    func formalizationLockedAlwaysAdvancesToTransferChallenge() {
        let state = PedagogicalState(
            phase: .formalizeAndName,
            conceptID: "b-tree",
            conceptsExplainedSinceLastCheck: 3
        )
        let result = PedagogicalStateMachine.transition(state, on: .formalizationLocked)
        #expect(result.nextState.phase == .transferChallenge)
        #expect(result.directive == .proceed)
    }

    @Test("Wrong answer escalates through hint ladder rungs 1..4, then repairs misconception and returns to activeCheck")
    func wrongAnswerHintLadderThroughMisconceptionRepair() {
        var state = PedagogicalState(phase: .activeCheck, conceptID: "false-sharing")

        // Miss #1 enters hint ladder rung 1.
        let t1 = PedagogicalStateMachine.transition(
            state,
            on: .learnerAnswered(correct: false, confidence: 2, misconceptionDetected: false)
        )
        #expect(t1.nextState.phase == .hintLadder)
        #expect(t1.nextState.hintRung == 1)
        #expect(t1.nextState.consecutiveErrors == 1)
        #expect(t1.directive == .deliverHint(.rung1ConceptualNudge))
        state = t1.nextState

        // Escalate through rungs 2, 3, and 4.
        let t2 = PedagogicalStateMachine.transition(state, on: .hintEscalated)
        #expect(t2.nextState.phase == .hintLadder)
        #expect(t2.nextState.hintRung == 2)
        #expect(t2.directive == .deliverHint(.rung2Analogy))
        state = t2.nextState

        let t3 = PedagogicalStateMachine.transition(state, on: .hintEscalated)
        #expect(t3.nextState.phase == .hintLadder)
        #expect(t3.nextState.hintRung == 3)
        #expect(t3.directive == .deliverHint(.rung3PartialTrace))
        state = t3.nextState

        let t4 = PedagogicalStateMachine.transition(state, on: .hintEscalated)
        #expect(t4.nextState.phase == .hintLadder)
        #expect(t4.nextState.hintRung == 4)
        #expect(t4.directive == .deliverHint(.rung4WorkedSolutionAndTransfer))
        state = t4.nextState

        // Exhausting rung 4 transitions to misconception repair with hintRung reset.
        let t5 = PedagogicalStateMachine.transition(state, on: .hintEscalated)
        #expect(t5.nextState.phase == .repairMisconception)
        #expect(t5.nextState.hintRung == 0)
        #expect(t5.directive == .repairMisconception)
        state = t5.nextState

        // Completing contrast repair routes back to activeCheck for verification.
        let t6 = PedagogicalStateMachine.transition(state, on: .misconceptionRepaired)
        #expect(t6.nextState.phase == .activeCheck)
        #expect(t6.nextState.hintRung == 0)
        #expect(t6.directive == .proceed)
        state = t6.nextState

        // Passing activeCheck clears error streak and enters formalizeAndName.
        let t7 = PedagogicalStateMachine.transition(
            state,
            on: .learnerAnswered(correct: true, confidence: 2, misconceptionDetected: false)
        )
        #expect(t7.nextState.phase == .formalizeAndName)
        #expect(t7.nextState.consecutiveErrors == 0)
        #expect(t7.directive == .proceed)
    }

    @Test("High-confidence wrong answer (confidence == 3) triggers hypercorrection contrast")
    func hypercorrectionContrastOnHighConfidenceError() {
        let activeState = PedagogicalState(phase: .activeCheck, conceptID: "mutex-vs-semaphore")

        // Without explicit misconception flag: enters hint ladder rung 1 with hypercorrection directive.
        let tHint = PedagogicalStateMachine.transition(
            activeState,
            on: .learnerAnswered(correct: false, confidence: 3, misconceptionDetected: false)
        )
        #expect(tHint.nextState.phase == .hintLadder)
        #expect(tHint.nextState.hintRung == 1)
        #expect(tHint.nextState.lastConfidence == 3)
        #expect(tHint.directive == .triggerHypercorrectionContrast)

        // With explicit misconception flag: jumps directly to repairMisconception with hypercorrection directive.
        let tRepair = PedagogicalStateMachine.transition(
            activeState,
            on: .learnerAnswered(correct: false, confidence: 3, misconceptionDetected: true)
        )
        #expect(tRepair.nextState.phase == .repairMisconception)
        #expect(tRepair.nextState.hintRung == 0)
        #expect(tRepair.directive == .triggerHypercorrectionContrast)

        // Low-confidence error does NOT trigger hypercorrection.
        let tLow = PedagogicalStateMachine.transition(
            activeState,
            on: .learnerAnswered(correct: false, confidence: 1, misconceptionDetected: false)
        )
        #expect(tLow.directive == .deliverHint(.rung1ConceptualNudge))
    }

    @Test("Advancing past 2 explanation turns without an active check forces activeCheck")
    func forcesActiveCheckAfterTwoExplanationsWithoutCheck() {
        // Scenario 1: Learner advances through 2 explanation turns then switches concepts mid-lecture without checking.
        var state = PedagogicalState(phase: .diagnosePrior, conceptID: "virtual-memory")
        state = PedagogicalStateMachine.transition(state, on: .priorDiagnosed).nextState
        #expect(state.phase == .intuitionAndAnchor)
        #expect(state.conceptsExplainedSinceLastCheck == 1)

        state = PedagogicalStateMachine.transition(state, on: .intuitionConfirmed).nextState
        #expect(state.phase == .concreteTrace)
        #expect(state.conceptsExplainedSinceLastCheck == 2)

        // Jump to another concept without performing activeCheck: passive explanation count persists.
        state = PedagogicalStateMachine.transition(state, on: .resetToConcept(conceptID: "tlb-shootdown")).nextState
        #expect(state.phase == .diagnosePrior)
        #expect(state.conceptID == "tlb-shootdown")
        #expect(state.conceptsExplainedSinceLastCheck == 2)

        // Attempting a 3rd explanation turn without a check forces activeCheck.
        let forced = PedagogicalStateMachine.transition(state, on: .priorDiagnosed)
        #expect(forced.nextState.phase == .activeCheck)
        #expect(forced.directive == .forceActiveCheck)

        // Scenario 2: Directly attempting intuitionConfirmed at count == 2 also forces activeCheck.
        let overloadedIntuition = PedagogicalState(
            phase: .intuitionAndAnchor,
            conceptID: "b-tree-wal",
            conceptsExplainedSinceLastCheck: 2
        )
        let forcedFromIntuition = PedagogicalStateMachine.transition(overloadedIntuition, on: .intuitionConfirmed)
        #expect(forcedFromIntuition.nextState.phase == .activeCheck)
        #expect(forcedFromIntuition.directive == .forceActiveCheck)
    }

    @Test("Correct answer on rung 1-3 advances to formalizeAndName; rung 4 requires follow-up activeCheck")
    func hintLadderRung4RequiresFollowUpCheck() {
        for rung in [HintRung.rung1ConceptualNudge, .rung2Analogy, .rung3PartialTrace] {
            let state = PedagogicalState(phase: .hintLadder, conceptID: "tcp-cwnd", hintRung: rung.rawValue)
            let result = PedagogicalStateMachine.transition(
                state,
                on: .learnerAnswered(correct: true, confidence: 2, misconceptionDetected: false)
            )
            #expect(result.nextState.phase == .formalizeAndName)
            #expect(result.nextState.hintRung == 0)
            #expect(result.directive == .proceed)
        }

        // Rung 4 revealed the worked solution, so learner must pass an unassisted check first.
        let rung4State = PedagogicalState(phase: .hintLadder, conceptID: "tcp-cwnd", hintRung: 4)
        let rung4Result = PedagogicalStateMachine.transition(
            rung4State,
            on: .learnerAnswered(correct: true, confidence: 2, misconceptionDetected: false)
        )
        #expect(rung4Result.nextState.phase == .activeCheck)
        #expect(rung4Result.nextState.hintRung == 0)
        #expect(rung4Result.directive == .requireFollowUpTransferCheck)
    }

    @Test("Invalid out-of-phase events leave state unmodified and return ignored directive")
    func outOfPhaseEventsAreSafelyIgnored() {
        let state = PedagogicalState(phase: .diagnosePrior, conceptID: "ssa-form")
        let invalidEvents: [PedagogicalEvent] = [
            .warmUpCompleted,
            .intuitionConfirmed,
            .workedExampleShown,
            .hintEscalated,
            .misconceptionRepaired,
            .formalizationLocked,
            .transferSolved,
            .learnerAnswered(correct: true, confidence: 3, misconceptionDetected: false)
        ]

        for event in invalidEvents {
            let result = PedagogicalStateMachine.transition(state, on: event)
            #expect(result.nextState == state)
            #expect(!result.didChangePhase)
            if case .ignored(let reason) = result.directive {
                #expect(!reason.isEmpty)
            } else {
                Issue.record("Expected .ignored directive for \(event) in \(state.phase), got \(result.directive)")
            }
        }
    }

    @Test("HintLadder strictly forbids solution reveals on rungs 1-3 and requires transfer check on rung 4")
    func hintLadderNonSpoilerAndEscalationInvariants() {
        var current: HintRung? = nil
        var visited: [HintRung] = []

        while case .advanced(let next) = HintLadder.escalate(from: current) {
            visited.append(next)
            current = next
        }

        #expect(visited == [
            .rung1ConceptualNudge,
            .rung2Analogy,
            .rung3PartialTrace,
            .rung4WorkedSolutionAndTransfer
        ])
        #expect(HintLadder.escalate(from: .rung4WorkedSolutionAndTransfer) == .exhausted(lastRung: .rung4WorkedSolutionAndTransfer))
        #expect(HintLadder.reset() == 0)

        for rung in visited {
            let guidance = HintLadder.guidance(for: rung)
            #expect(guidance.allowsFinalSolutionReveal == rung.allowsFinalSolutionReveal)
            #expect(guidance.requiresFollowUpTransferCheck == rung.requiresFollowUpTransferCheck)
            #expect(!guidance.tutorInstruction.isEmpty)
            #expect(!guidance.prohibitedBehaviors.isEmpty)

            if rung < .rung4WorkedSolutionAndTransfer {
                #expect(!guidance.allowsFinalSolutionReveal)
                #expect(!guidance.requiresFollowUpTransferCheck)
                #expect(guidance.prohibitedBehaviors.contains { $0.localizedCaseInsensitiveContains("Do NOT") })
            } else {
                #expect(guidance.allowsFinalSolutionReveal)
                #expect(guidance.requiresFollowUpTransferCheck)
                #expect(guidance.tutorInstruction.localizedCaseInsensitiveContains("transfer check"))
            }
        }
    }
}
