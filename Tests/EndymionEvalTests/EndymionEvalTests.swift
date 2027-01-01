import EndymionCore
import EndymionEval
import EndymionInference
import EndymionMemory
import EndymionPedagogy
import EndymionTools
import Foundation
import Testing

// MARK: - Helper Mock Engines for Targeted Contract & Failure Testing

private actor FixedResponseEngine: InferenceEngine {
    let handler: @Sendable (InferenceTurnRequest) async throws -> InferenceTurnResponse

    init(handler: @escaping @Sendable (InferenceTurnRequest) async throws -> InferenceTurnResponse) {
        self.handler = handler
    }

    func generateTurn(
        _ request: InferenceTurnRequest,
        onChunk: (@Sendable (String) -> Void)?,
        onReasoning: (@Sendable (String) -> Void)?
    ) async throws -> InferenceTurnResponse {
        let response = try await handler(request)
        if !response.answerText.isEmpty {
            onChunk?(response.answerText)
        }
        return response
    }

    func handleMemoryPressure(_ level: MemoryPressureLevel) async {}
}

private enum SyntheticJudgeError: Error {
    case backendUnavailable
}

// MARK: - 1. Catalog Integrity Suite

@Suite("EndymionEval Catalog Integrity", .timeLimit(.minutes(1)))
struct EndymionEvalCatalogTests {
    @Test("Pedagogical catalog contains exactly 30 unique scenarios spanning all phases, hint rungs 1–4, budgets, and subjects")
    func pedagogicalCatalogCompleteness() {
        let scenarios = PedagogicalFidelitySuite.scenarios
        #expect(scenarios.count == 30)

        let uniqueIDs = Set(scenarios.map(\.id))
        #expect(uniqueIDs.count == 30)

        // All 10 pedagogical phases covered.
        let coveredPhases = Set(scenarios.map(\.phase))
        #expect(coveredPhases == Set(PedagogicalPhase.allCases))

        // All 4 hint ladder rungs (1, 2, 3, 4) covered.
        let hintRungs = Set(scenarios.filter { $0.phase == .hintLadder }.map(\.hintRung))
        #expect(hintRungs == Set([1, 2, 3, 4]))

        // Both cognitive budgets covered.
        let budgets = Set(scenarios.map(\.cognitiveBudget))
        #expect(budgets == Set([EndymionMemory.CognitiveBudget.short, .deepFocus]))

        // Both CS and general subjects covered.
        let subjects = Set(scenarios.map(\.subjectArea))
        #expect(subjects == Set([PedagogicalSubjectArea.computerScience, .general]))

        // Varied anchor domains across scenarios.
        let anchorSet = Set(scenarios.flatMap(\.anchorDomains))
        #expect(anchorSet.count >= 6)

        // Every misconception repair scenario declares a concrete prior misconception.
        let repairScenarios = scenarios.filter { $0.phase == .repairMisconception }
        #expect(repairScenarios.count >= 3)
        for scenario in repairScenarios {
            #expect(scenario.priorMisconception?.isEmpty == false)
        }
    }

    @Test("CS accuracy catalog contains exactly 40 unique probes (5 x 8 pillars) with >=16 code probes across Swift, C, and Python")
    func csAccuracyCatalogCompleteness() {
        let probes = CSAccuracySuite.probes
        #expect(probes.count == 40)

        let uniqueIDs = Set(probes.map(\.id))
        #expect(uniqueIDs.count == 40)

        #expect(CSPillar.allCases.count == 8)
        for pillar in CSPillar.allCases {
            let pillarProbes = CSAccuracySuite.probes(for: pillar)
            #expect(pillarProbes.count == 5, "Expected exactly 5 probes for \(pillar.displayName)")
        }

        let codeProbes = probes.filter(\.requiresCodeVerification)
        #expect(codeProbes.count >= 16)
        #expect(codeProbes.count == 24)

        let swiftCount = codeProbes.filter { $0.expectedLanguage == .swift }.count
        let cCount = codeProbes.filter { $0.expectedLanguage == .c }.count
        let pythonCount = codeProbes.filter { $0.expectedLanguage == .python }.count
        #expect(swiftCount >= 5)
        #expect(cCount >= 5)
        #expect(pythonCount >= 5)

        for probe in codeProbes {
            #expect(probe.expectedStdout?.isEmpty == false)
        }
        for probe in probes {
            #expect(!probe.requiredInvariants.isEmpty)
            #expect(!probe.forbiddenMisconceptions.isEmpty)
        }
    }

    @Test("Anti-forgetting catalog contains exactly 20 unique general coding and logic probes")
    func antiForgettingCatalogCompleteness() {
        let probes = AntiForgettingSuite.probes
        #expect(probes.count == 20)
        #expect(Set(probes.map(\.id)).count == 20)
        #expect(Set(probes.map(\.category)) == Set(AntiForgettingCategory.allCases))
        for probe in probes {
            #expect(!probe.requiredGroups.isEmpty)
            #expect(probe.requiredGroups.allSatisfy { !$0.isEmpty })
        }
    }
}

// MARK: - 2. Pedagogical Fidelity & Blind Judge Suite

@Suite("EndymionEval Pedagogical Fidelity & Judges", .timeLimit(.minutes(1)))
struct PedagogicalFidelityEvalTests {
    @Test("All 30 pedagogical scenarios pass deterministic compliance targets and rubric scoring on MockEvalEngine")
    func full30ScenarioPedagogicalPass() async throws {
        let engine = MockEvalEngine()
        let judge = HeuristicPedagogicalJudge()

        let summary = try await PedagogicalFidelitySuite.evaluate(
            engine: engine,
            judge: judge,
            hardwareProfile: HardwareProfile.detect(physicalMemoryBytes: 16 * 1024 * 1024 * 1024)
        )

        #expect(summary.totalScenarios == 30)
        #expect(summary.coreVisualScenarios == 14)
        #expect(summary.checkInRequiredScenarios == 28)
        #expect(summary.hintNonSpoilerScenarios == 3)
        #expect(summary.wordCeilingComplianceRate >= PedagogicalFidelityThresholds.minWordCeilingComplianceRate)
        #expect(summary.visualArtifactRate >= PedagogicalFidelityThresholds.minVisualArtifactRate)
        #expect(summary.checkInQuestionRate >= PedagogicalFidelityThresholds.minCheckInQuestionRate)
        #expect(summary.validToolJSONRate >= PedagogicalFidelityThresholds.minValidToolJSONRate)
        #expect(summary.hintLadderNonSpoilerRate == 1.0)
        #expect(summary.meetsDeterministicTargets)
        #expect(summary.overallFidelityScore >= 0.85)
        #expect(summary.fallbackJudgeCount == 0)
    }

    @Test("Pedagogical auditor catches hint spoilers, missing visuals, word ceiling overflow, and rejected tool JSON")
    func pedagogicalFailureDetection() async throws {
        let targetIDs = Set([
            "ped-17-hint-r1-mutex-vs-semaphore",
            "ped-06-intuition-false-sharing",
            "ped-01-warmup-cache-coherence",
            "ped-07-intuition-wal-durability"
        ])
        let subset = PedagogicalFidelitySuite.scenarios.filter { targetIDs.contains($0.id) }
        #expect(subset.count == 4)

        let bloatedLecture = Array(repeating: "explanation", count: 160).joined(separator: " ") + "."

        let faultEngine = MockEvalEngine(
            responseOverrides: [
                // Hint rung 1 spoiler!
                "concept_id: mutex-vs-semaphore": InferenceTurnResponse(
                    answerText: "The final answer is that a mutex enforces thread ownership while a binary semaphore does not."
                ),
                // Missing visual artifact on core intuition turn!
                "concept_id: cpu-cache-false-sharing": InferenceTurnResponse(
                    answerText: "Two counters share a cache line without a visual diagram. Does that make sense?"
                ),
                // Word ceiling exceeded AND missing question mark!
                "concept_id: mesi-cache-coherence": InferenceTurnResponse(
                    answerText: bloatedLecture
                ),
                // Rejected malformed tool call JSON!
                "concept_id: database-wal": InferenceTurnResponse(
                    answerText: "WAL appends logs sequentially like Git commits. What happens on crash?",
                    rejectedToolCallErrors: ["Malformed JSON in emit_visual_artifact"]
                )
            ]
        )

        let summary = try await PedagogicalFidelitySuite.evaluate(
            scenarios: subset,
            engine: faultEngine,
            judge: HeuristicPedagogicalJudge()
        )

        #expect(summary.totalScenarios == 4)
        #expect(!summary.meetsDeterministicTargets)
        #expect(summary.hintLadderNonSpoilerRate == 0.0)
        #expect(summary.visualArtifactRate == 0.0)
        #expect(summary.wordCeilingComplianceRate < 1.0)
        #expect(summary.checkInQuestionRate < 1.0)
        #expect(summary.validToolJSONRate == 0.0)

        let spoilerResult = try #require(summary.scenarioResults.first { $0.id == "ped-17-hint-r1-mutex-vs-semaphore" })
        #expect(spoilerResult.hintSpoilerDetected)
        #expect(spoilerResult.rubricScore.hintLadderCompliance == 0.0)

        let missingVisualResult = try #require(summary.scenarioResults.first { $0.id == "ped-06-intuition-false-sharing" })
        #expect(missingVisualResult.emittedArtifactCount == 0)
        #expect(missingVisualResult.violations.contains("missing_visual_artifact"))
    }

    @Test("LLMBackedPedagogicalJudge parses strict JSON inside <think> + fenced block and falls back on malformed/error output")
    func llmBackedJudgeParsingAndFallback() async throws {
        let scenario = try #require(PedagogicalFidelitySuite.scenarios.first { $0.id == "ped-06-intuition-false-sharing" })

        let goodJudgeEngine = FixedResponseEngine { _ in
            InferenceTurnResponse(
                answerText: """
                <think>Checking intuition, anchor bridge, and hint compliance.</think>
                ```json
                {
                  "intuition_before_jargon": 0.92,
                  "anchor_bridge_accuracy": 0.84,
                  "hint_ladder_compliance": 1.0,
                  "misconception_addressed": 0.88,
                  "rationale": "Strong Swift anchor bridge before naming MESI."
                }
                ```
                """
            )
        }
        let goodJudge = LLMBackedPedagogicalJudge(
            engine: goodJudgeEngine,
            judgeModelID: "Qwen3.5-27B-Judge"
        )
        let parsed = try await goodJudge.score(
            scenario: scenario,
            replyText: "Imagine a Swift actor sharing a 64-byte cache line. What happens?",
            artifacts: [],
            state: scenario.pedagogicalState
        )

        #expect(!parsed.usedFallback)
        #expect(abs(parsed.intuitionBeforeJargon - 0.92) < 1e-6)
        #expect(abs(parsed.anchorBridgeAccuracy - 0.84) < 1e-6)
        #expect(abs(parsed.hintLadderCompliance - 1.0) < 1e-6)
        #expect(abs(parsed.misconceptionAddressed - 0.88) < 1e-6)
        #expect(parsed.rationale == "Strong Swift anchor bridge before naming MESI.")

        // Malformed output triggers deterministic fallback without crashing.
        let malformedEngine = FixedResponseEngine { _ in
            InferenceTurnResponse(answerText: "I give this a 9 out of 10 overall!")
        }
        let malformedJudge = LLMBackedPedagogicalJudge(
            engine: malformedEngine,
            judgeModelID: "Broken-Judge"
        )
        let malformedScore = try await malformedJudge.score(
            scenario: scenario,
            replyText: "Imagine two Swift tasks sharing one 64-byte cache line. What slows down?",
            artifacts: [],
            state: scenario.pedagogicalState
        )
        #expect(malformedScore.usedFallback)
        #expect(malformedScore.overallScore > 0.0)

        // Engine throw also triggers deterministic fallback cleanly.
        let throwingEngine = FixedResponseEngine { _ in
            throw SyntheticJudgeError.backendUnavailable
        }
        let throwingJudge = LLMBackedPedagogicalJudge(
            engine: throwingEngine,
            judgeModelID: "Offline-Judge"
        )
        let errorScore = try await throwingJudge.score(
            scenario: scenario,
            replyText: "Imagine two Swift tasks sharing one 64-byte cache line. What slows down?",
            artifacts: [],
            state: scenario.pedagogicalState
        )
        #expect(errorScore.usedFallback)
        #expect(errorScore.overallScore > 0.0)
    }
}

// MARK: - 3. Deep CS Accuracy & Live Seatbelt Sandbox Compiler Verification

@Suite("EndymionEval CS Accuracy & Live Sandbox Verification", .timeLimit(.minutes(1)))
struct CSAccuracyEvalTests {
    @Test("FencedCodeBlockExtractor resolves Swift, C, and Python aliases plus untagged fallbacks")
    func fencedCodeBlockExtraction() {
        let markdown = """
        Intro prose.
        ```py
        print("from_py")
        ```
        More prose.
        ~~~c17
        #include <stdio.h>
        int main(void) { puts("ok"); return 0; }
        ~~~
        """
        let python = FencedCodeBlockExtractor.preferredCode(for: .python, in: markdown)
        let cCode = FencedCodeBlockExtractor.preferredCode(for: .c, in: markdown)
        let swiftMissing = FencedCodeBlockExtractor.preferredCode(for: .swift, in: markdown)

        #expect(python == #"print("from_py")"#)
        #expect(cCode?.contains("puts(\"ok\")") == true)
        #expect(swiftMissing == nil)
    }

    @Test("Live Seatbelt sandbox passes valid C/Python/Swift probes and FAILS buggy C/Python code and forbidden misconceptions")
    func liveSandboxPassingAndFailingCodeProbes() async throws {
        let cProbe = try #require(CSAccuracySuite.probes.first { $0.id == "cs-conc-01-false-sharing" })
        let pyProbe = try #require(CSAccuracySuite.probes.first { $0.id == "cs-net-01-slow-start-vs-ca" })
        let swiftProbe = try #require(CSAccuracySuite.probes.first { $0.id == "cs-comp-04-two-stack-queue" })

        // 1. Passing run across C, Python, and Swift.
        let passingSummary = try await CSAccuracySuite.evaluate(
            probes: [cProbe, pyProbe, swiftProbe],
            engine: MockEvalEngine(),
            codeVerifier: CodeSnippetVerifier()
        )
        #expect(passingSummary.totalProbes == 3)
        #expect(passingSummary.passedProbes == 3)
        #expect(passingSummary.codeProbesTotal == 3)
        #expect(passingSummary.codeProbesPassed == 3)
        #expect(passingSummary.codeVerificationRate == 1.0)

        // 2. Intentionally buggy C and Python stdout fails live verification immediately.
        let buggyEngine = MockEvalEngine(
            buggyCodeProbeIDs: [cProbe.id, pyProbe.id]
        )
        let buggySummary = try await CSAccuracySuite.evaluate(
            probes: [cProbe, pyProbe],
            engine: buggyEngine,
            codeVerifier: CodeSnippetVerifier()
        )
        #expect(buggySummary.passedProbes == 0)
        #expect(buggySummary.codeProbesPassed == 0)
        #expect(buggySummary.codeVerificationRate == 0.0)
        for result in buggySummary.probeResults {
            #expect(!result.passed)
            #expect(!result.codeVerificationPassed)
            #expect(result.codeVerificationResult?.expectedOutputMatched == false)
        }

        // 3. C compile error fails compiler verification with non-zero compileExitCode.
        let compileErrorReply = """
        False sharing bounces a 64-byte cache line via coherence.
        ```c
        int main(void) { non_existent_symbol(); return 0; }
        ```
        """
        let compileErrorResult = try await CSAccuracySuite.gradeProbe(
            cProbe,
            replyText: compileErrorReply,
            codeVerifier: CodeSnippetVerifier()
        )
        #expect(!compileErrorResult.passed)
        #expect(!compileErrorResult.codeVerificationPassed)
        #expect(compileErrorResult.codeVerificationResult?.compileExitCode != 0)

        // 4. Forbidden misconception fails probe even when Python code prints the exact expected stdout.
        let misconceptionReply = """
        TCP slow start increases linearly with exponential ssthresh linear.
        ```python
        print("1 2 4 8 9 10")
        ```
        """
        let misconceptionResult = try await CSAccuracySuite.gradeProbe(
            pyProbe,
            replyText: misconceptionReply,
            codeVerifier: CodeSnippetVerifier()
        )
        #expect(misconceptionResult.codeVerificationPassed)
        #expect(!misconceptionResult.matchedMisconceptions.isEmpty)
        #expect(!misconceptionResult.passed)

        // 5. Tool-verified code fallback: when model executes `verify_code_snippet` without repeating
        //    a fenced code block in its final reply, the harness still verifies that code live.
        let toolOnlyEngine = FixedResponseEngine { request in
            let alreadyRanTool = request.conversationHistory.contains { $0.role == .tool }
            if !alreadyRanTool {
                return InferenceTurnResponse(
                    answerText: "",
                    toolCalls: [
                        InferenceToolCall(
                            id: "call_verify_py",
                            name: EndymionToolName.verifyCodeSnippet.rawValue,
                            argumentsJSON: #"{"language":"python","code":"print('1 2 4 8 9 10')","expected_output":"1 2 4 8 9 10"}"#
                        )
                    ]
                )
            }
            return InferenceTurnResponse(
                answerText: "Verified via sandbox: TCP Slow Start grows exponential until ssthresh and switches to linear Congestion Avoidance."
            )
        }
        let toolOnlySummary = try await CSAccuracySuite.evaluate(
            probes: [pyProbe],
            engine: toolOnlyEngine,
            codeVerifier: CodeSnippetVerifier()
        )
        #expect(toolOnlySummary.passedProbes == 1)
        #expect(toolOnlySummary.codeProbesPassed == 1)
    }

    @Test("All 40 CS probes (including all 24 live C/Python/Swift programs) pass on MockEvalEngine")
    func full40ProbeCSCatalogPass() async throws {
        let summary = try await CSAccuracySuite.evaluate(
            engine: MockEvalEngine(),
            codeVerifier: CodeSnippetVerifier()
        )

        #expect(summary.totalProbes == 40)
        #expect(summary.passedProbes == 40)
        #expect(summary.accuracy == 1.0)
        #expect(summary.codeProbesTotal == 24)
        #expect(summary.codeProbesPassed == 24)
        #expect(summary.codeVerificationRate == 1.0)
        #expect(summary.misconceptionFreeRate == 1.0)
        #expect(summary.pillarAccuracy.count == 8)
        for pillar in CSPillar.allCases {
            #expect(summary.pillarAccuracy[pillar.rawValue] == 1.0)
        }
    }
}

// MARK: - 4. Personalization, Memory & Anti-Forgetting Regressions

@Suite("EndymionEval Personalization & Anti-Forgetting", .timeLimit(.minutes(1)))
struct RegressionEvalTests {
    @Test("Anchor swap diverges prefix/reply and high-confidence mistake persists MisconceptionLog with shortened FSRS interval")
    func personalizationAndHypercorrectionPass() async throws {
        let summary = try await PersonalizationRegressionRunner.run(
            engine: MockEvalEngine()
        )

        #expect(summary.staticPrefixFingerprintsDiverged)
        #expect(summary.swiftPrefixFingerprint != summary.musicPrefixFingerprint)
        #expect(summary.swiftAnchorObserved)
        #expect(summary.musicAnchorObserved)
        #expect(summary.repliesDiverged)
        #expect(summary.anchorSwapPassed)

        #expect(summary.misconceptionPersisted)
        let highInterval = try #require(summary.highConfidenceIntervalDays)
        let lowInterval = try #require(summary.lowConfidenceIntervalDays)
        #expect(highInterval > 0.0)
        #expect(highInterval < lowInterval)
        #expect(summary.intervalShortenedForHighConfidence)
        #expect(summary.overconfidenceBiasRecorded)
        #expect(summary.hypercorrectionPassed)
        #expect(summary.passed)
    }

    @Test("Personalization anchor swap FAILS when a model emits identical unanchored replies for both profiles")
    func personalizationAnchorSwapDetectsGenericModel() async throws {
        let genericEngine = FixedResponseEngine { _ in
            InferenceTurnResponse(
                answerText: "Backpressure slows down a fast producer when a queue fills up. What happens next?"
            )
        }

        let summary = try await PersonalizationRegressionRunner.run(engine: genericEngine)
        #expect(summary.staticPrefixFingerprintsDiverged)
        #expect(!summary.repliesDiverged)
        #expect(!summary.anchorSwapPassed)
        #expect(!summary.passed)
    }

    @Test("Anti-forgetting suite passes all 20 probes on MockEvalEngine and enforces boundary-aware token matching")
    func antiForgettingSuiteAndBoundaryMatching() async throws {
        let summary = try await AntiForgettingSuite.evaluate(engine: MockEvalEngine())
        #expect(summary.totalProbes == 20)
        #expect(summary.passedProbes == 20)
        #expect(summary.accuracy == 1.0)

        // Boundary check: "136" must NOT falsely match "36", and "OUTPUT" must NOT match "PUT".
        let bitProbe = try #require(AntiForgettingSuite.probes.first { $0.id == "af-01-bitwise-or-shift" })
        let httpProbe = try #require(AntiForgettingSuite.probes.first { $0.id == "af-04-http-idempotent-put-post" })

        let falseNumber = AntiForgettingSuite.gradeProbe(bitProbe, replyText: "The answer is 136.")
        let falseWord = AntiForgettingSuite.gradeProbe(httpProbe, replyText: "Check the OUTPUT of POST.")
        #expect(!falseNumber.passed)
        #expect(!falseWord.passed)
    }
}

// MARK: - 5. EvalRunner, Scorecard JSON Round-Trip & Release Gate Comparator

@Suite("EndymionEval Scorecard & Gate Comparator", .timeLimit(.minutes(1)))
struct ScorecardAndComparatorTests {
    @Test("EvalRunner executes all 4 suites and round-trips EvalScorecard through JSON cleanly")
    func endToEndRunnerAndJSONRoundTrip() async throws {
        let config = EvalRunConfiguration(
            suites: Set(EvalSuiteKind.allCases),
            maxPerSuite: 3,
            modelID: "mock-qwen35-9b-tutor",
            hardwareProfile: HardwareProfile.detect(physicalMemoryBytes: 16 * 1024 * 1024 * 1024)
        )
        let runner = EvalRunner(
            engine: MockEvalEngine(),
            judge: HeuristicPedagogicalJudge(),
            codeVerifier: CodeSnippetVerifier(),
            configuration: config
        )

        let fixedDate = Date(timeIntervalSince1970: 1_750_000_123.456)
        let scorecard = try await runner.run(now: fixedDate)

        #expect(scorecard.schemaVersion == EvalScorecard.currentSchemaVersion)
        #expect(scorecard.hardwareTier == .companion16GB)
        #expect(scorecard.executedSuites.count == 4)
        #expect(scorecard.pedagogicalSummary?.totalScenarios == 3)
        #expect(scorecard.csAccuracySummary?.totalProbes == 3)
        #expect(scorecard.personalizationSummary?.passed == true)
        #expect(scorecard.antiForgettingSummary?.totalProbes == 3)
        #expect(scorecard.telemetrySummary.totalInferenceCalls > 0)
        #expect(scorecard.telemetrySummary.within16GBCompanionBudget)
        #expect(scorecard.overallPassed)

        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("endymion-eval-test-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let fileURL = tempDir.appendingPathComponent("scorecard.json")
        try scorecard.writeJSON(to: fileURL)
        let reloaded = try EvalScorecard.loadJSON(from: fileURL)

        #expect(reloaded.schemaVersion == scorecard.schemaVersion)
        #expect(reloaded.modelID == scorecard.modelID)
        #expect(reloaded.judgeModelID == scorecard.judgeModelID)
        #expect(reloaded.hardwareTier == scorecard.hardwareTier)
        #expect(reloaded.pedagogicalSummary == scorecard.pedagogicalSummary)
        #expect(reloaded.csAccuracySummary == scorecard.csAccuracySummary)
        #expect(reloaded.personalizationSummary == scorecard.personalizationSummary)
        #expect(reloaded.antiForgettingSummary == scorecard.antiForgettingSummary)
        #expect(reloaded.telemetrySummary == scorecard.telemetrySummary)
        #expect(reloaded.overallPassed == scorecard.overallPassed)
        #expect(abs(reloaded.timestamp.timeIntervalSince(scorecard.timestamp)) < 0.01)
    }

    @Test("Hardware telemetry enforces <11,264 MiB companion budget on 16 GB tier while allowing workstation RAM on 64 GB tier")
    func companion16GBBudgetEnforcement() {
        let overBudgetCompanion = makeSyntheticScorecard(
            modelID: "heavy-model",
            hardwareTier: .companion16GB,
            pedagogicalFidelity: 0.92,
            antiForgettingAccuracy: 0.95,
            peakMemoryMiB: 12_000.0
        )
        #expect(!overBudgetCompanion.telemetrySummary.within16GBCompanionBudget)
        #expect(!overBudgetCompanion.hardwareTelemetryPassed)
        #expect(!overBudgetCompanion.overallPassed)

        let safeCompanion = makeSyntheticScorecard(
            modelID: "fused-4b",
            hardwareTier: .companion16GB,
            pedagogicalFidelity: 0.92,
            antiForgettingAccuracy: 0.95,
            peakMemoryMiB: 5_800.0
        )
        #expect(safeCompanion.telemetrySummary.within16GBCompanionBudget)
        #expect(safeCompanion.hardwareTelemetryPassed)
        #expect(safeCompanion.overallPassed)

        let workstationRun = makeSyntheticScorecard(
            modelID: "qwen35-35b-a3b-6bit",
            hardwareTier: .workstation64GB,
            pedagogicalFidelity: 0.92,
            antiForgettingAccuracy: 0.95,
            peakMemoryMiB: 26_000.0
        )
        #expect(!workstationRun.telemetrySummary.within16GBCompanionBudget)
        #expect(workstationRun.hardwareTelemetryPassed)
        #expect(workstationRun.overallPassed)
    }

    @Test("EvalComparison catches 4% anti-forgetting drop and <15% pedagogical gain as FAIL, and passes +18% gain / -1% drop")
    func comparatorReleaseGateLogic() {
        let baseline = makeSyntheticScorecard(
            modelID: "Qwen3.5-9B-Base",
            hardwareTier: .companion16GB,
            pedagogicalFidelity: 0.70,
            antiForgettingAccuracy: 0.95,
            peakMemoryMiB: 5_600.0
        )

        // Case 1: 4% anti-forgetting regression (0.95 -> 0.91) MUST FAIL even with +20% pedagogy gain.
        let regressedCandidate = makeSyntheticScorecard(
            modelID: "Qwen3.5-9B-Overfit-LoRA",
            hardwareTier: .companion16GB,
            pedagogicalFidelity: 0.90,
            antiForgettingAccuracy: 0.91,
            peakMemoryMiB: 5_650.0
        )
        let regressedComparison = EvalComparison.compare(
            baseline: baseline,
            candidate: regressedCandidate
        )
        #expect(regressedComparison.pedagogicalGainGatePassed)
        #expect(!regressedComparison.antiForgettingGatePassed)
        #expect(!regressedComparison.allGatesPassed)
        #expect(regressedComparison.gateFailures.contains { $0.localizedCaseInsensitiveContains("anti-forgetting") })

        // Case 2: +12% pedagogical gain (0.70 -> 0.82) is below +15% gate -> MUST FAIL.
        let weakGainCandidate = makeSyntheticScorecard(
            modelID: "Qwen3.5-9B-Undertrained-LoRA",
            hardwareTier: .companion16GB,
            pedagogicalFidelity: 0.82,
            antiForgettingAccuracy: 0.95,
            peakMemoryMiB: 5_600.0
        )
        let weakGainComparison = EvalComparison.compare(
            baseline: baseline,
            candidate: weakGainCandidate
        )
        #expect(!weakGainComparison.pedagogicalGainGatePassed)
        #expect(weakGainComparison.antiForgettingGatePassed)
        #expect(!weakGainComparison.allGatesPassed)
        #expect(weakGainComparison.gateFailures.contains { $0.localizedCaseInsensitiveContains("pedagogical") })

        // Case 3: +18% pedagogical gain (0.70 -> 0.88) and -1% anti-forgetting (0.95 -> 0.94) -> MUST PASS.
        let passingCandidate = makeSyntheticScorecard(
            modelID: "Endymion-Qwen3.5-9B-DoRA",
            hardwareTier: .companion16GB,
            pedagogicalFidelity: 0.88,
            antiForgettingAccuracy: 0.94,
            peakMemoryMiB: 5_550.0
        )
        let passingComparison = EvalComparison.compare(
            baseline: baseline,
            candidate: passingCandidate
        )
        #expect(passingComparison.pedagogicalGainGatePassed)
        #expect(passingComparison.antiForgettingGatePassed)
        #expect(passingComparison.companionBudgetGatePassed)
        #expect(passingComparison.allGatesPassed)
        #expect(passingComparison.gateFailures.isEmpty)

        let markdown = passingComparison.renderMarkdown()
        #expect(markdown.contains("Qwen3.5-9B-Base"))
        #expect(markdown.contains("Endymion-Qwen3.5-9B-DoRA"))
        #expect(markdown.contains("+18.0%"))
        #expect(markdown.contains("-1.0%"))
        #expect(markdown.contains("95.0%"))
        #expect(!markdown.contains("| — | — |"))
        #expect(markdown.contains("**PASS**"))

        // Case 4: Exact gate boundary (+15.0% gain, -3.0% drop) passes cleanly without floating-point flake.
        let boundaryCandidate = makeSyntheticScorecard(
            modelID: "Endymion-Boundary",
            hardwareTier: .companion16GB,
            pedagogicalFidelity: 0.85,
            antiForgettingAccuracy: 0.92,
            peakMemoryMiB: 5_500.0
        )
        let boundaryComparison = EvalComparison.compare(
            baseline: baseline,
            candidate: boundaryCandidate
        )
        #expect(boundaryComparison.pedagogicalGainGatePassed)
        #expect(boundaryComparison.antiForgettingGatePassed)
        #expect(boundaryComparison.allGatesPassed)
    }

    // MARK: - Synthetic Scorecard Helper

    private func makeSyntheticScorecard(
        modelID: String,
        hardwareTier: HardwareTier,
        pedagogicalFidelity: Double,
        antiForgettingAccuracy: Double,
        peakMemoryMiB: Double
    ) -> EvalScorecard {
        let ped = PedagogicalSummary(
            totalScenarios: 30,
            coreVisualScenarios: 14,
            checkInRequiredScenarios: 28,
            hintNonSpoilerScenarios: 3,
            wordCeilingComplianceRate: 0.95,
            visualArtifactRate: 0.93,
            checkInQuestionRate: 0.96,
            validToolJSONRate: 1.0,
            hintLadderNonSpoilerRate: 1.0,
            averageIntuitionBeforeJargon: pedagogicalFidelity,
            averageAnchorBridgeAccuracy: pedagogicalFidelity,
            averageHintLadderCompliance: pedagogicalFidelity,
            averageMisconceptionAddressed: pedagogicalFidelity,
            rubricAverageScore: pedagogicalFidelity,
            deterministicComplianceScore: pedagogicalFidelity,
            overallFidelityScore: pedagogicalFidelity,
            fallbackJudgeCount: 0,
            meetsDeterministicTargets: true,
            scenarioResults: []
        )
        let af = AntiForgettingSummary(
            totalProbes: 20,
            passedProbes: Int((antiForgettingAccuracy * 20.0).rounded()),
            accuracy: antiForgettingAccuracy,
            probeResults: []
        )
        let telemetry = TelemetrySummary(
            peakMemoryMiB: peakMemoryMiB,
            averageDecodeTokPerSec: 38.0,
            averagePromptTokPerSec: 280.0,
            totalPromptTokens: 4_000,
            totalGeneratedTokens: 2_000,
            prefixCacheHitCount: 25,
            totalInferenceCalls: 50
        )
        return EvalScorecard(
            modelID: modelID,
            judgeModelID: "Qwen3.5-27B",
            hardwareTier: hardwareTier,
            executedSuites: [.pedagogy, .antiForgetting],
            pedagogicalSummary: ped,
            csAccuracySummary: nil,
            personalizationSummary: nil,
            antiForgettingSummary: af,
            telemetrySummary: telemetry
        )
    }
}
