import Foundation
import Testing
@testable import EndymionPedagogy

@Suite("CognitiveLoadBudgeter & TurnComplianceAuditor", .timeLimit(.minutes(1)))
struct CognitiveLoadAndAuditTests {
    @Test("Balanced budget enforces 1-3 ideas and 120-180 word window; shortTired and errors tighten to 80-120")
    func cognitiveLoadTightensUnderFatigueAndErrors() {
        let baseState = PedagogicalState(phase: .intuitionAndAnchor, conceptID: "page-tables")
        let balancedPrefs = LearnerCognitivePreferences(cognitiveBudget: .balanced)

        let defaultBudget = CognitiveLoadBudgeter.budget(
            for: baseState,
            preferences: balancedPrefs,
            conceptMastery: 0.3
        )
        #expect((1...3).contains(defaultBudget.maxNewIdeas))
        #expect(defaultBudget.minWords == 120)
        #expect(defaultBudget.maxWords == 180)
        #expect(defaultBudget.requiresVisualArtifact)
        #expect(defaultBudget.requiresCheckInQuestion)

        // Short/Tired cognitive budget tightens to 80-120 words and 1 idea.
        let tiredPrefs = LearnerCognitivePreferences(cognitiveBudget: .shortTired)
        let tiredBudget = CognitiveLoadBudgeter.budget(
            for: baseState,
            preferences: tiredPrefs,
            conceptMastery: 0.3
        )
        #expect(tiredBudget.maxNewIdeas == 1)
        #expect(tiredBudget.minWords == 80)
        #expect(tiredBudget.maxWords == 120)

        // Consecutive errors >= 1 tightens even if learner chose deepFocus!
        let errorState = PedagogicalState(
            phase: .concreteTrace,
            conceptID: "page-tables",
            consecutiveErrors: 1
        )
        let deepPrefs = LearnerCognitivePreferences(cognitiveBudget: .deepFocus)
        let errorBudget = CognitiveLoadBudgeter.budget(
            for: errorState,
            preferences: deepPrefs,
            conceptMastery: 0.3
        )
        #expect(errorBudget.maxNewIdeas == 1)
        #expect(errorBudget.minWords == 80)
        #expect(errorBudget.maxWords == 120)
    }

    @Test("Expertise reversal expands chunk budget for mastery >= 0.8 unless learner is fatigued or hitting errors")
    func expertiseReversalExpansionAndSafetyOverride() {
        let prefs = LearnerCognitivePreferences(cognitiveBudget: .balanced)
        let state = PedagogicalState(phase: .formalizeAndName, conceptID: "lock-free-cas")

        let noviceBudget = CognitiveLoadBudgeter.budget(for: state, preferences: prefs, conceptMastery: 0.25)
        let expertBudget = CognitiveLoadBudgeter.budget(for: state, preferences: prefs, conceptMastery: 0.85)

        #expect(expertBudget.maxNewIdeas > noviceBudget.maxNewIdeas)
        #expect(expertBudget.maxWords > noviceBudget.maxWords)
        #expect(expertBudget.minWords > noviceBudget.minWords)
        #expect(expertBudget.toneGuidance.localizedCaseInsensitiveContains("expertise reversal"))

        // Even at 0.95 mastery, consecutive errors override expertise expansion to avoid overload.
        let strugglingExpert = PedagogicalState(
            phase: .formalizeAndName,
            conceptID: "lock-free-cas",
            consecutiveErrors: 1
        )
        let guardedBudget = CognitiveLoadBudgeter.budget(for: strugglingExpert, preferences: prefs, conceptMastery: 0.95)
        #expect(guardedBudget.maxNewIdeas == 1)
        #expect(guardedBudget.maxWords == 120)

        // Struggling phases (.repairMisconception and .hintLadder) disable expertise reversal even with 0 errors.
        let deepPrefs = LearnerCognitivePreferences(cognitiveBudget: .deepFocus)
        let repairExpert = PedagogicalState(phase: .repairMisconception, conceptID: "lock-free-cas")
        let repairBudget = CognitiveLoadBudgeter.budget(for: repairExpert, preferences: deepPrefs, conceptMastery: 0.95)
        #expect(repairBudget.maxNewIdeas == 1)
        #expect(repairBudget.maxWords == 120)
        #expect(!repairBudget.toneGuidance.localizedCaseInsensitiveContains("expertise reversal"))

        let escalatedHintExpert = PedagogicalState(phase: .hintLadder, conceptID: "lock-free-cas", hintRung: 2)
        let escalatedHintBudget = CognitiveLoadBudgeter.budget(for: escalatedHintExpert, preferences: deepPrefs, conceptMastery: 0.95)
        #expect(escalatedHintBudget.maxNewIdeas == 1)
        #expect(escalatedHintBudget.maxWords == 120)

        let rung1HintExpert = PedagogicalState(phase: .hintLadder, conceptID: "lock-free-cas", hintRung: 1)
        let rung1Budget = CognitiveLoadBudgeter.budget(for: rung1HintExpert, preferences: prefs, conceptMastery: 0.95)
        #expect(rung1Budget.maxWords == 180)
        #expect(!rung1Budget.toneGuidance.localizedCaseInsensitiveContains("expertise reversal"))
    }

    @Test("Dual Coding requires visual artifact exclusively on intuitionAndAnchor, concreteTrace, repairMisconception, and formalizeAndName")
    func dualCodingArtifactRequirementByPhase() {
        let expectedVisualPhases: Set<PedagogicalPhase> = [
            .intuitionAndAnchor,
            .concreteTrace,
            .repairMisconception,
            .formalizeAndName
        ]
        let prefs = LearnerCognitivePreferences.default

        for phase in PedagogicalPhase.allCases {
            let state = PedagogicalState(phase: phase, conceptID: "raft-log")
            let budget = CognitiveLoadBudgeter.budget(for: state, preferences: prefs, conceptMastery: 0.4)
            #expect(budget.requiresVisualArtifact == expectedVisualPhases.contains(phase))
            #expect(budget.requiresCheckInQuestion == (phase != .consolidate))
        }
    }

    @Test("TurnComplianceAuditor catches info-dumps, missing check-ins, missing visual artifacts, and ignores <think> blocks")
    func auditorDetectsViolationsAccurately() {
        let state = PedagogicalState(phase: .intuitionAndAnchor, conceptID: "cache-coherence")
        let budget = CognitiveLoadBudgeter.budget(
            for: state,
            preferences: LearnerCognitivePreferences(cognitiveBudget: .balanced),
            conceptMastery: 0.2
        )

        // Compliant turn with <think> block that would exceed ceiling if mistakenly counted.
        let longInternalThinking = Array(repeating: "reasoning", count: 250).joined(separator: " ")
        let compliantBody = """
            <think>\(longInternalThinking)</think>
            Think of each CPU core's L1 cache like a local Git working tree on two laptops editing the same file.
            When Core 0 updates a shared counter, Core 1's cached copy becomes stale until the coherence protocol invalidates it.
            Unlike Git, hardware cache lines move fixed 64-byte blocks automatically on every write, not whole files.
            Look at the memory layout diagram: what happens to Core 1's cache line when Core 0 writes to an adjacent counter in the same 64 bytes?
            """
        let compliantReport = TurnComplianceAuditor.audit(
            replyText: compliantBody,
            emittedArtifactCount: 1,
            phase: .intuitionAndAnchor,
            hintRung: 0,
            budget: budget
        )
        #expect(compliantReport.isCompliant)
        #expect(compliantReport.withinWordCeiling)
        #expect(compliantReport.hasCheckInQuestion)
        #expect(compliantReport.violations.isEmpty)

        // Info-dump + missing check-in + missing visual artifact triggers all three violations.
        let infoDump = Array(repeating: "explanation", count: budget.maxWords + 25).joined(separator: " ")
        let badReport = TurnComplianceAuditor.audit(
            replyText: infoDump,
            emittedArtifactCount: 0,
            phase: .intuitionAndAnchor,
            hintRung: 0,
            budget: budget
        )
        #expect(!badReport.isCompliant)
        #expect(badReport.violations.contains(.wordCeilingExceeded(actual: budget.maxWords + 25, maximum: budget.maxWords)))
        #expect(badReport.violations.contains(.missingCheckInQuestion))
        #expect(badReport.violations.contains(.missingVisualArtifact))
    }

    @Test("TurnComplianceAuditor does not mistake URLs, Markdown links, inline optionals, or code fences for check-in questions")
    func auditorAvoidsFalsePositiveQuestionDetection() {
        let state = PedagogicalState(phase: .activeCheck, conceptID: "optionals")
        let budget = CognitiveLoadBudgeter.budget(for: state, preferences: .default)

        let sneakyNoQuestion = """
            Read [Swift docs](https://swift.org/docs?version=6) and bare https://swift.org?a=1 for details.
            In Swift, `Int?` and `flag ? 1 : 0` represent optionality and branching.
            ```swift
            let result = isReady ? 1 : 0
            ```
            That covers the syntax cleanly.
            """
        let report = TurnComplianceAuditor.audit(
            replyText: sneakyNoQuestion,
            emittedArtifactCount: 0,
            phase: .activeCheck,
            hintRung: 0,
            budget: budget
        )
        #expect(!report.hasCheckInQuestion)
        #expect(report.violations.contains(.missingCheckInQuestion))
    }

    @Test("TurnComplianceAuditor catches hint-ladder spoilers on rungs 1-3 and permits worked solution with transfer check on rung 4")
    func auditorEnforcesHintLadderSpoilerGuard() {
        for rung in [1, 2, 3] {
            let state = PedagogicalState(phase: .hintLadder, conceptID: "deadlock", hintRung: rung)
            let budget = CognitiveLoadBudgeter.budget(for: state, preferences: .default)

            let spoilerReply = "The answer is that Thread A holds lock 1 while waiting on lock 2. Does that make sense?"
            let report = TurnComplianceAuditor.audit(
                replyText: spoilerReply,
                emittedArtifactCount: 0,
                phase: .hintLadder,
                hintRung: rung,
                budget: budget
            )
            #expect(!report.isCompliant)
            #expect(report.violations.contains { violation in
                if case .hintLadderSpoiler(let violatedRung, _) = violation {
                    return violatedRung.rawValue == rung
                }
                return false
            })
        }

        // Rung 4 permits worked solution reveal, provided it ends with a follow-up transfer check question.
        let rung4State = PedagogicalState(phase: .hintLadder, conceptID: "deadlock", hintRung: 4)
        let rung4Budget = CognitiveLoadBudgeter.budget(for: rung4State, preferences: .default)

        let validRung4 = "The full solution is imposing a global lock order (lock 1 before lock 2) so no cycle can form. Now suppose we add a third lock 3 acquired after lock 2: which acquisition order would still break the invariant?"
        let validReport = TurnComplianceAuditor.audit(
            replyText: validRung4,
            emittedArtifactCount: 0,
            phase: .hintLadder,
            hintRung: 4,
            budget: rung4Budget
        )
        #expect(validReport.isCompliant)

        // Rung 4 without a follow-up transfer question still fails compliance.
        let missingFollowUpRung4 = "The full solution is imposing a global lock order so no cycle can form."
        let invalidRung4Report = TurnComplianceAuditor.audit(
            replyText: missingFollowUpRung4,
            emittedArtifactCount: 0,
            phase: .hintLadder,
            hintRung: 4,
            budget: rung4Budget
        )
        #expect(!invalidRung4Report.isCompliant)
        #expect(invalidRung4Report.violations.contains(.missingCheckInQuestion))
    }

    @Test("TurnComplianceAuditor handles Qwen 3.5 pre-filled </think> outputs and separates words around <think> blocks")
    func auditorHandlesPrefilledClosingThinkAndWordBoundaries() {
        let state = PedagogicalState(phase: .activeCheck, conceptID: "cache-coherence")
        let budget = CognitiveLoadBudgeter.budget(for: state, preferences: .default)

        // Qwen 3.5 pre-filled `<think>\n` template: output begins mid-thought with a closing `</think>` only.
        let longPrefilledThoughts = Array(repeating: "deliberation", count: 250).joined(separator: " ")
        let prefilledReply = "\(longPrefilledThoughts)</think>Which core invalidates the shared line?"
        let prefilledReport = TurnComplianceAuditor.audit(
            replyText: prefilledReply,
            emittedArtifactCount: 0,
            state: state,
            budget: budget
        )
        #expect(prefilledReport.isCompliant)
        #expect(prefilledReport.wordCount == 6)
        #expect(prefilledReport.hasCheckInQuestion)

        // Adjacent words separated by `<think>...</think>` must remain distinct words, not concatenate.
        let inlineThinkReply = "hello<think>internal reasoning</think>world?"
        let inlineReport = TurnComplianceAuditor.audit(
            replyText: inlineThinkReply,
            emittedArtifactCount: 0,
            state: state,
            budget: budget
        )
        #expect(inlineReport.isCompliant)
        #expect(inlineReport.wordCount == 2)
    }

    @Test("TurnComplianceAuditor obeys CommonMark double-backtick spans, unmatched backticks, and nested code fences")
    func auditorHandlesCommonMarkInlineAndNestedFences() {
        let state = PedagogicalState(phase: .activeCheck, conceptID: "markdown-parsing")
        let budget = CognitiveLoadBudgeter.budget(for: state, preferences: .default)

        // Double-backtick inline code containing single backticks + `?` and nested 3-backtick fence inside 4-backtick fence.
        let nestedCodeNoQuestion = """
            Use `` `Int?` `` to represent optional values.
            ````markdown
            ```swift
            let x = ready ? 1 : 0
            ```
            ````
            ~~~text
            ```
            still inside tilde fence?
            ~~~
            No real question follows.
            """
        let noQuestionReport = TurnComplianceAuditor.audit(
            replyText: nestedCodeNoQuestion,
            emittedArtifactCount: 0,
            state: state,
            budget: budget
        )
        #expect(!noQuestionReport.hasCheckInQuestion)
        #expect(noQuestionReport.violations.contains(.missingCheckInQuestion))

        // Unmatched literal backtick before a real check-in question must NOT swallow the question.
        let unmatchedBacktickWithQuestion = "Notice the stray ` token in the output. What invariant broke?"
        let questionReport = TurnComplianceAuditor.audit(
            replyText: unmatchedBacktickWithQuestion,
            emittedArtifactCount: 0,
            state: state,
            budget: budget
        )
        #expect(questionReport.hasCheckInQuestion)
        #expect(questionReport.isCompliant)
    }

    @Test("TurnComplianceAuditor clamps raw hintRung into 1...4 so hintRung: 0 cannot bypass spoiler detection")
    func auditorClampsRawHintRungOnHintLadder() {
        let state = PedagogicalState(phase: .hintLadder, conceptID: "deadlock", hintRung: 1)
        let budget = CognitiveLoadBudgeter.budget(for: state, preferences: .default)

        let spoilerReply = "The answer is to sort lock acquisition order. Make sense?"
        let rawZeroReport = TurnComplianceAuditor.audit(
            replyText: spoilerReply,
            emittedArtifactCount: 0,
            phase: .hintLadder,
            hintRung: 0,
            budget: budget
        )
        #expect(!rawZeroReport.isCompliant)
        #expect(rawZeroReport.violations.contains { violation in
            if case .hintLadderSpoiler(let rung, _) = violation {
                return rung == .rung1ConceptualNudge
            }
            return false
        })

        // Primary PedagogicalState overload catches the same violation cleanly.
        let stateReport = TurnComplianceAuditor.audit(
            replyText: spoilerReply,
            emittedArtifactCount: 0,
            state: state,
            budget: budget
        )
        #expect(stateReport.violations == rawZeroReport.violations)
    }

    @Test("TurnBudget preserves clamping invariants when decoded from corrupted JSON")
    func turnBudgetDecodablePreservesClamping() throws {
        let corruptedJSON = Data("""
            {
                "maxNewIdeas": 99,
                "minWords": -10,
                "maxWords": 0,
                "requiresVisualArtifact": false,
                "requiresCheckInQuestion": true,
                "toneGuidance": "concise"
            }
            """.utf8)
        let decoded = try JSONDecoder().decode(TurnBudget.self, from: corruptedJSON)
        #expect(decoded.maxNewIdeas == 3)
        #expect(decoded.minWords == 1)
        #expect(decoded.maxWords >= decoded.minWords)
    }

    @Test("TurnComplianceAuditor flags empty or think-only replies as emptyReply")
    func auditorRejectsEmptyOrThinkOnlyReplies() {
        let state = PedagogicalState(phase: .consolidate, conceptID: "wal")
        let budget = CognitiveLoadBudgeter.budget(for: state, preferences: .default)

        let report = TurnComplianceAuditor.audit(
            replyText: "<think>Only internal monologue with no visible output</think>   ",
            emittedArtifactCount: 0,
            phase: .consolidate,
            hintRung: 0,
            budget: budget
        )
        #expect(!report.isCompliant)
        #expect(report.wordCount == 0)
        #expect(report.violations.contains(.emptyReply))
    }
}
