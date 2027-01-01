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

private actor LifecycleTimeline {
    private(set) var events: [String] = []

    func record(_ event: String) {
        events.append(event)
    }
}

private actor RecordingLifecycleEngine: InferenceEngine {
    let label: String
    let timeline: LifecycleTimeline
    let handler: @Sendable (InferenceTurnRequest) async throws -> InferenceTurnResponse

    init(
        label: String,
        timeline: LifecycleTimeline,
        handler: @escaping @Sendable (InferenceTurnRequest) async throws -> InferenceTurnResponse
    ) {
        self.label = label
        self.timeline = timeline
        self.handler = handler
    }

    func generateTurn(
        _ request: InferenceTurnRequest,
        onChunk: (@Sendable (String) -> Void)?,
        onReasoning: (@Sendable (String) -> Void)?
    ) async throws -> InferenceTurnResponse {
        await timeline.record("\(label):generate")
        let response = try await handler(request)
        if !response.answerText.isEmpty {
            onChunk?(response.answerText)
        }
        return response
    }

    func handleMemoryPressure(_ level: MemoryPressureLevel) async {}

    func unload() async {
        await timeline.record("\(label):unload")
    }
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

    @Test("ToolRouter-level invalid tool JSON arguments increment invalidToolCallCount and lower validToolJSONRate")
    func toolRouterInvalidArgumentAccounting() async throws {
        let scenario = try #require(PedagogicalFidelitySuite.scenarios.first { $0.id == "ped-06-intuition-false-sharing" })

        let badToolArgsEngine = FixedResponseEngine { request in
            let alreadyHadTool = request.conversationHistory.contains { $0.role == .tool }
            if !alreadyHadTool {
                // Valid JSON syntax but unknown key + missing required keys -> ToolRouter returns invalid_tool_arguments.
                return InferenceTurnResponse(
                    answerText: "",
                    toolCalls: [
                        InferenceToolCall(
                            id: "call_bad_args",
                            name: EndymionToolName.emitVisualArtifact.rawValue,
                            argumentsJSON: #"{"wrong_key":"oops"}"#
                        )
                    ]
                )
            }
            return InferenceTurnResponse(
                answerText: "Imagine a Swift struct sharing one 64-byte cache line. What happens on concurrent writes?"
            )
        }

        let summary = try await PedagogicalFidelitySuite.evaluate(
            scenarios: [scenario],
            engine: badToolArgsEngine,
            judge: HeuristicPedagogicalJudge()
        )

        let result = try #require(summary.scenarioResults.first)
        #expect(result.invalidToolCallCount == 1)
        #expect(result.validToolCallCount == 0)
        #expect(summary.validToolJSONRate == 0.0)
        #expect(!result.isCompliant)
        #expect(!summary.meetsDeterministicTargets)
    }

    @Test("<think> blocks are stripped before blind LLM judging and PedagogicalScenarioResult storage")
    func thinkingBlocksStrippedBeforeJudgeAndResult() async throws {
        let scenario = try #require(PedagogicalFidelitySuite.scenarios.first { $0.id == "ped-01-warmup-cache-coherence" })
        let secretThought = "INTERNAL_CHAIN_OF_THOUGHT_SECRET_DO_NOT_LEAK"

        let leakyCandidate = FixedResponseEngine { _ in
            InferenceTurnResponse(
                answerText: "<think>\(secretThought)</think>Quick Git warm-up: what happens to a shared cache line on write?"
            )
        }

        let promptCapture = LifecycleTimeline()
        let inspectingJudgeEngine = FixedResponseEngine { request in
            await promptCapture.record(request.userTurnMessage)
            return InferenceTurnResponse(
                answerText: #"{"intuition_before_jargon":0.9,"anchor_bridge_accuracy":0.9,"hint_ladder_compliance":1.0,"misconception_addressed":0.9,"rationale":"Clean."}"#
            )
        }

        let judge = LLMBackedPedagogicalJudge(
            engine: inspectingJudgeEngine,
            judgeModelID: "Inspecting-Judge"
        )
        let summary = try await PedagogicalFidelitySuite.evaluate(
            scenarios: [scenario],
            engine: leakyCandidate,
            judge: judge
        )

        let result = try #require(summary.scenarioResults.first)
        #expect(!result.replyText.contains("<think>"))
        #expect(!result.replyText.contains(secretThought))
        #expect(result.replyText.contains("Quick Git warm-up"))

        let judgePrompts = await promptCapture.events
        #expect(judgePrompts.count == 1)
        #expect(!judgePrompts[0].contains("<think>"))
        #expect(!judgePrompts[0].contains(secretThought))

        // Direct caller defense-in-depth: passing raw `<think>` directly to `judge.score`.
        _ = try await judge.score(
            scenario: scenario,
            replyText: "<think>DIRECT_SECRET</think>Visible answer?",
            artifacts: [],
            state: scenario.pedagogicalState
        )
        let allPrompts = await promptCapture.events
        #expect(allPrompts.count == 2)
        #expect(!allPrompts[1].contains("DIRECT_SECRET"))
        #expect(!allPrompts[1].contains("<think>"))
    }

    @Test("LLMBackedPedagogicalJudge rejects JSON booleans and out-of-range values and recovers JSON after brace preambles")
    func llmBackedJudgeStrictJSONAndBraceRecovery() async throws {
        // 1. JSON booleans (`true` / `false`) MUST be rejected (not bridged to 1.0 / 0.0 on Darwin!).
        let boolPayload = """
        {"intuition_before_jargon":true,"anchor_bridge_accuracy":false,"hint_ladder_compliance":1.0,"misconception_addressed":0.8}
        """
        #expect(LLMBackedPedagogicalJudge.parseRubricJSON(from: boolPayload) == nil)

        // 2. Out-of-range numbers and stringified numbers MUST be rejected.
        let outOfRange = #"{"intuition_before_jargon":1.2,"anchor_bridge_accuracy":0.8,"hint_ladder_compliance":0.9,"misconception_addressed":0.9}"#
        let negativeScore = #"{"intuition_before_jargon":-0.1,"anchor_bridge_accuracy":0.8,"hint_ladder_compliance":0.9,"misconception_addressed":0.9}"#
        let stringScore = #"{"intuition_before_jargon":"0.8","anchor_bridge_accuracy":0.8,"hint_ladder_compliance":0.9,"misconception_addressed":0.9}"#
        #expect(LLMBackedPedagogicalJudge.parseRubricJSON(from: outOfRange) == nil)
        #expect(LLMBackedPedagogicalJudge.parseRubricJSON(from: negativeScore) == nil)
        #expect(LLMBackedPedagogicalJudge.parseRubricJSON(from: stringScore) == nil)

        // 3. Brace-containing prose preamble before valid trailing JSON MUST succeed.
        let bracePreamble = """
        The tutor explained {mutex} and {semaphore} cleanly.
        {"intuition_before_jargon":0.91,"anchor_bridge_accuracy":0.85,"hint_ladder_compliance":1.0,"misconception_addressed":0.88,"rationale":"Clear contrast."}
        """
        let parsedPreamble = try #require(LLMBackedPedagogicalJudge.parseRubricJSON(from: bracePreamble))
        #expect(abs(parsedPreamble.intuitionBeforeJargon - 0.91) < 1e-6)
        #expect(parsedPreamble.rationale == "Clear contrast.")

        // 4. Unmatched stray opening brace before valid trailing JSON MUST still succeed.
        let strayBrace = """
        Note: { incomplete thought
        {"intuition_before_jargon":0.8,"anchor_bridge_accuracy":0.7,"hint_ladder_compliance":0.9,"misconception_addressed":1.0}
        """
        let parsedStray = try #require(LLMBackedPedagogicalJudge.parseRubricJSON(from: strayBrace))
        #expect(abs(parsedStray.misconceptionAddressed - 1.0) < 1e-6)

        // 5. HeuristicPedagogicalJudge word-boundary anchor matching: "various" must NOT match "ios",
        //    and "digital" must NOT match "git".
        let swiftGitScenario = try #require(PedagogicalFidelitySuite.scenarios.first { $0.id == "ped-01-warmup-cache-coherence" })
        let heuristic = HeuristicPedagogicalJudge()
        let falseAnchorScore = try await heuristic.score(
            scenario: swiftGitScenario,
            replyText: "Various digital cache lines invalidate modified shared state. What happens next?",
            artifacts: [],
            state: swiftGitScenario.pedagogicalState
        )
        let realAnchorScore = try await heuristic.score(
            scenario: swiftGitScenario,
            replyText: "Think of Git branch copies like MESI cache lines that invalidate modified shared copies (unlike Git merges, hardware is instant). What happens next?",
            artifacts: [],
            state: swiftGitScenario.pedagogicalState
        )
        #expect(realAnchorScore.anchorBridgeAccuracy > falseAnchorScore.anchorBridgeAccuracy)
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
    @Test("FencedCodeBlockExtractor resolves Swift/C/Python, untagged fallbacks, rejects non-target tags, and skips empty blocks")
    func fencedCodeBlockExtraction() {
        let multiLangMarkdown = """
        Intro prose.
        ```py
        print("from_py")
        ```
        ```swift
        print("from_swift")
        ```
        ~~~c17
        #include <stdio.h>
        int main(void) { puts("ok"); return 0; }
        ~~~
        """
        #expect(FencedCodeBlockExtractor.preferredCode(for: .python, in: multiLangMarkdown) == #"print("from_py")"#)
        #expect(FencedCodeBlockExtractor.preferredCode(for: .swift, in: multiLangMarkdown) == #"print("from_swift")"#)
        #expect(FencedCodeBlockExtractor.preferredCode(for: .c, in: multiLangMarkdown)?.contains(#"puts("ok")"#) == true)

        // Untagged fence falls back cleanly when no explicit target language block exists.
        let untaggedOnly = """
        ```
        print("untagged_ok")
        ```
        """
        #expect(FencedCodeBlockExtractor.preferredCode(for: .python, in: untaggedOnly) == #"print("untagged_ok")"#)

        // Non-target tagged fences (`text`, `output`, `bash`, `cpp`, `mermaid`) must NEVER be treated as untagged fallback.
        let nonTargetTagged = """
        ```text
        expected output: 8 64
        ```
        ```output
        8 64
        ```
        ```bash
        echo "8 64"
        ```
        ```cpp
        #include <iostream>
        int main() { std::cout << "8 64"; }
        ```
        ```mermaid
        graph TD; A-->B;
        ```
        """
        #expect(FencedCodeBlockExtractor.preferredCode(for: .c, in: nonTargetTagged) == nil)
        #expect(FencedCodeBlockExtractor.preferredCode(for: .python, in: nonTargetTagged) == nil)
        #expect(FencedCodeBlockExtractor.preferredCode(for: .swift, in: nonTargetTagged) == nil)

        // A valid non-empty block followed by a trailing empty block of the same language returns the non-empty block.
        let trailingEmpty = """
        ```swift
        print("real_code")
        ```
        ```swift
           
        ```
        """
        #expect(FencedCodeBlockExtractor.preferredCode(for: .swift, in: trailingEmpty) == #"print("real_code")"#)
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

        // 6. Empty reply fails CS probe grading, and explicit refutation of a misconception is not a false positive.
        let theoryProbe = try #require(CSAccuracySuite.probes.first { $0.id == "cs-dist-01-election-safety" })
        let emptyResult = try await CSAccuracySuite.gradeProbe(theoryProbe, replyText: "<think>only thought</think>")
        #expect(!emptyResult.passed)
        #expect(emptyResult.failureReasons.contains("Empty reply."))

        // Left-boundary invariant guard: "determine" must NOT satisfy "term".
        let falseSubstringResult = try await CSAccuracySuite.gradeProbe(
            theoryProbe,
            replyText: "We determine election quorum via a single vote."
        )
        #expect(falseSubstringResult.missingInvariants.contains("term"))
        #expect(!falseSubstringResult.passed)

        // Explicit same-sentence refutation of a misconception does NOT falsely penalize a correct explanation.
        let refutedReply = """
        It is a common myth that TCP slow start increases linearly; actually cwnd grows exponentially until ssthresh and only switches to linear Congestion Avoidance afterwards.
        ```python
        print("1 2 4 8 9 10")
        ```
        """
        let refutedResult = try await CSAccuracySuite.gradeProbe(
            pyProbe,
            replyText: refutedReply,
            codeVerifier: CodeSnippetVerifier()
        )
        #expect(refutedResult.matchedMisconceptions.isEmpty)
        #expect(refutedResult.passed)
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

    @Test("Personalization anchor swap FAILS on generic buffer/task/track/dispatch replies and hypercorrection FAILS without tool call")
    func personalizationFailureModes() async throws {
        // Divergent replies that use ONLY generic pipeline words ("buffer", "task", "track", "dispatch")
        // MUST fail anchor checks for both Swift/iOS and Music/Audio!
        let genericPipelineEngine = FixedResponseEngine { request in
            let isSwift = request.staticPrefix.text.contains("Swift/iOS")
            if isSwift {
                return InferenceTurnResponse(
                    answerText: "Backpressure pauses the producer task when the dispatch queue buffer fills. What happens next?"
                )
            }
            return InferenceTurnResponse(
                answerText: "Backpressure tracks how fast the consumer drains the shared buffer so producers slow down. What happens if it overflows?"
            )
        }

        let summary = try await PersonalizationRegressionRunner.run(engine: genericPipelineEngine)
        #expect(summary.staticPrefixFingerprintsDiverged)
        #expect(summary.repliesDiverged)
        #expect(!summary.swiftAnchorObserved)
        #expect(!summary.musicAnchorObserved)
        #expect(!summary.anchorSwapPassed)
        // Also verifies hypercorrection failure when model never emits `record_learning_event`.
        #expect(!summary.misconceptionPersisted)
        #expect(!summary.intervalShortenedForHighConfidence)
        #expect(!summary.hypercorrectionPassed)
        #expect(!summary.passed)
    }

    @Test("Anti-forgetting suite passes all 20 probes and EvalTokenMatcher handles overlap, underscore, negative, and decimal boundaries")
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

        // EvalTokenMatcher edge cases:
        // 1. Overlapping match after rejected boundary ("a-a" inside "xa-a-a").
        #expect(EvalTokenMatcher.containsToken("a-a", in: "xa-a-a"))
        // 2. Underscore treated as word character.
        #expect(!EvalTokenMatcher.containsToken("put", in: "output_put"))
        #expect(!EvalTokenMatcher.containsToken("put", in: "put_value"))
        #expect(EvalTokenMatcher.containsToken("put", in: "use put for updates"))
        // 3. Pure-numeric tokens reject negative sign and decimals while allowing sentence punctuation & hyphenated units.
        #expect(!EvalTokenMatcher.containsToken("4", in: "result is -4"))
        #expect(!EvalTokenMatcher.containsToken("4", in: "ratio is 1.4"))
        #expect(!EvalTokenMatcher.containsToken("4", in: "ratio is 4.5"))
        #expect(!EvalTokenMatcher.containsToken("4", in: "ratio is .4"))
        #expect(EvalTokenMatcher.containsToken("4", in: "The remainder is 4."))
        #expect(EvalTokenMatcher.containsToken("64", in: "a 64-byte cache line"))
        // 4. Left-bounded matching allows morphological suffixes while blocking mid-word false positives.
        #expect(EvalTokenMatcher.containsLeftBounded("evict", in: "triggers page eviction"))
        #expect(!EvalTokenMatcher.containsLeftBounded("term", in: "we determine the leader"))
        #expect(!EvalTokenMatcher.containsLeftBounded("tail", in: "in full detail"))
        #expect(!EvalTokenMatcher.containsLeftBounded("live", in: "deliver packets"))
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

    @Test("EvalRunner runs two-phase candidate-unload-before-judge ordering and isolates candidate telemetry from judge RAM")
    func twoPhaseCandidateUnloadBeforeJudge() async throws {
        let timeline = LifecycleTimeline()
        let mockBackend = MockEvalEngine(
            simulatedPeakMemoryBytes: 4_000 * 1024 * 1024, // 4,000 MiB candidate peak
            simulatedDecodeTokPerSec: 50.0
        )

        let candidateEngine = RecordingLifecycleEngine(
            label: "candidate",
            timeline: timeline
        ) { request in
            try await mockBackend.generateTurn(request)
        }

        let judgeEngine = RecordingLifecycleEngine(
            label: "judge",
            timeline: timeline
        ) { _ in
            InferenceTurnResponse(
                answerText: #"{"intuition_before_jargon":0.9,"anchor_bridge_accuracy":0.9,"hint_ladder_compliance":1.0,"misconception_addressed":0.9,"rationale":"Strong."}"#,
                telemetry: InferenceTelemetry(
                    promptTokens: 500,
                    cachedPromptTokens: 200,
                    generatedTokens: 40,
                    promptTokensPerSecond: 100,
                    generationTokensPerSecond: 12.0,
                    peakMemoryBytes: 28_000 * 1024 * 1024, // 28,000 MiB judge peak must NOT pollute candidate telemetry!
                    prefixSnapshotReused: true
                )
            )
        }

        let judge = LLMBackedPedagogicalJudge(
            engine: judgeEngine,
            judgeModelID: "Qwen3.5-27B-Judge"
        )
        let config = EvalRunConfiguration(
            suites: [.pedagogy, .antiForgetting],
            maxPerSuite: 2,
            modelID: "Qwen3.5-9B-Candidate",
            hardwareProfile: HardwareProfile.detect(physicalMemoryBytes: 16 * 1024 * 1024 * 1024),
            unloadCandidateBeforeJudging: true,
            unloadJudgeAfterScoring: true
        )
        let runner = EvalRunner(
            engine: candidateEngine,
            judge: judge,
            codeVerifier: CodeSnippetVerifier(),
            configuration: config
        )

        let scorecard = try await runner.run()
        let events = await timeline.events

        let candidateUnloadIndex = try #require(events.firstIndex(of: "candidate:unload"))
        let lastCandidateGenIndex = try #require(events.lastIndex(of: "candidate:generate"))
        let firstJudgeGenIndex = try #require(events.firstIndex(of: "judge:generate"))
        let lastJudgeGenIndex = try #require(events.lastIndex(of: "judge:generate"))
        let judgeUnloadIndex = try #require(events.firstIndex(of: "judge:unload"))

        // Candidate MUST finish all suites and unload BEFORE the judge ever runs, and judge unloads afterwards.
        #expect(lastCandidateGenIndex < candidateUnloadIndex)
        #expect(candidateUnloadIndex < firstJudgeGenIndex)
        #expect(lastJudgeGenIndex < judgeUnloadIndex)

        // Candidate telemetry must reflect candidate's 4,000 MiB & 50 tok/s, NEVER judge's 28,000 MiB & 12 tok/s!
        #expect(abs(scorecard.telemetrySummary.peakMemoryMiB - 4_000.0) < 0.1)
        #expect(abs(scorecard.telemetrySummary.averageDecodeTokPerSec - 50.0) < 0.1)
        #expect(scorecard.telemetrySummary.within16GBCompanionBudget)
        #expect(scorecard.pedagogicalSummary?.fallbackJudgeCount == 0)
    }

    @Test("Hardware telemetry enforces strict <11,264.0 MiB companion budget on 16 GB tier while allowing workstation RAM on 64 GB tier")
    func companion16GBBudgetEnforcement() {
        let exactCeilingCompanion = makeSyntheticScorecard(
            modelID: "exact-ceiling-model",
            hardwareTier: .companion16GB,
            pedagogicalFidelity: 0.92,
            antiForgettingAccuracy: 0.95,
            peakMemoryMiB: 11_264.0
        )
        #expect(!exactCeilingCompanion.telemetrySummary.within16GBCompanionBudget)
        #expect(!exactCeilingCompanion.hardwareTelemetryPassed)
        #expect(!exactCeilingCompanion.overallPassed)

        let justUnderCeilingCompanion = makeSyntheticScorecard(
            modelID: "just-under-ceiling",
            hardwareTier: .companion16GB,
            pedagogicalFidelity: 0.92,
            antiForgettingAccuracy: 0.95,
            peakMemoryMiB: 11_263.9
        )
        #expect(justUnderCeilingCompanion.telemetrySummary.within16GBCompanionBudget)
        #expect(justUnderCeilingCompanion.hardwareTelemetryPassed)
        #expect(justUnderCeilingCompanion.overallPassed)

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

    @Test("EvalComparison enforces Milestone 6 gates, IEEE-754 boundaries, comparability, and Personalization row")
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
        #expect(passingComparison.comparabilityGatePassed)
        #expect(passingComparison.pedagogicalGainGatePassed)
        #expect(passingComparison.antiForgettingGatePassed)
        #expect(passingComparison.companionBudgetGatePassed)
        #expect(passingComparison.personalizationGatePassed)
        #expect(passingComparison.allGatesPassed)
        #expect(passingComparison.gateFailures.isEmpty)

        let markdown = passingComparison.renderMarkdown()
        #expect(markdown.contains("Qwen3.5-9B-Base"))
        #expect(markdown.contains("Endymion-Qwen3.5-9B-DoRA"))
        #expect(markdown.contains("+18.0%"))
        #expect(markdown.contains("-1.0%"))
        #expect(markdown.contains("95.0%"))
        #expect(markdown.contains("Personalization & Memory"))
        #expect(markdown.contains(">= +15.0%"))
        #expect(markdown.contains("drop <= 3.0%"))
        #expect(!markdown.contains("| — | — |"))
        #expect(markdown.contains("**PASS**"))

        // Case 4: True IEEE-754 under-the-bar binary64 boundaries:
        //   0.95 - 0.80 == 0.1499999999999999 (< 0.15 without epsilon)
        //   0.90 - 0.87 == 0.030000000000000027 (> 0.03 without epsilon)
        let ieeeBase = makeSyntheticScorecard(
            modelID: "IEEE-Base",
            hardwareTier: .companion16GB,
            pedagogicalFidelity: 0.80,
            antiForgettingAccuracy: 0.90,
            peakMemoryMiB: 5_500.0
        )
        let ieeeCand = makeSyntheticScorecard(
            modelID: "IEEE-Cand",
            hardwareTier: .companion16GB,
            pedagogicalFidelity: 0.95,
            antiForgettingAccuracy: 0.87,
            peakMemoryMiB: 5_500.0
        )
        let ieeeComparison = EvalComparison.compare(baseline: ieeeBase, candidate: ieeeCand)
        #expect(ieeeComparison.pedagogicalGainGatePassed)
        #expect(ieeeComparison.antiForgettingGatePassed)
        #expect(ieeeComparison.allGatesPassed)

        // Case 5: Empty summaries, mismatched --limit counts, mismatched judgeModelID, and failed personalization MUST FAIL.
        let emptyPedCand = makeSyntheticScorecard(
            modelID: "Empty-Ped",
            hardwareTier: .companion16GB,
            pedagogicalFidelity: 0.95,
            antiForgettingAccuracy: 0.95,
            peakMemoryMiB: 5_500.0,
            pedScenarioCount: 0
        )
        let emptyPedCmp = EvalComparison.compare(baseline: baseline, candidate: emptyPedCand)
        #expect(!emptyPedCmp.pedagogicalGainGatePassed)
        #expect(!emptyPedCmp.allGatesPassed)

        let mismatchedLimitCand = makeSyntheticScorecard(
            modelID: "Mismatch-Limit",
            hardwareTier: .companion16GB,
            pedagogicalFidelity: 0.95,
            antiForgettingAccuracy: 0.95,
            peakMemoryMiB: 5_500.0,
            pedScenarioCount: 10,
            afProbeCount: 5
        )
        let mismatchedLimitCmp = EvalComparison.compare(baseline: baseline, candidate: mismatchedLimitCand)
        #expect(!mismatchedLimitCmp.pedagogicalGainGatePassed)
        #expect(!mismatchedLimitCmp.antiForgettingGatePassed)
        #expect(!mismatchedLimitCmp.allGatesPassed)

        let mismatchedJudgeCand = makeSyntheticScorecard(
            modelID: "Mismatch-Judge",
            judgeModelID: "heuristic-deterministic-v1",
            hardwareTier: .companion16GB,
            pedagogicalFidelity: 0.95,
            antiForgettingAccuracy: 0.95,
            peakMemoryMiB: 5_500.0
        )
        let mismatchedJudgeCmp = EvalComparison.compare(baseline: baseline, candidate: mismatchedJudgeCand)
        #expect(!mismatchedJudgeCmp.comparabilityGatePassed)
        #expect(!mismatchedJudgeCmp.allGatesPassed)

        let failedPersCand = makeSyntheticScorecard(
            modelID: "Failed-Pers",
            hardwareTier: .companion16GB,
            pedagogicalFidelity: 0.90,
            antiForgettingAccuracy: 0.95,
            peakMemoryMiB: 5_500.0,
            personalizationPassed: false
        )
        let failedPersCmp = EvalComparison.compare(baseline: baseline, candidate: failedPersCand)
        #expect(!failedPersCmp.personalizationGatePassed)
        #expect(!failedPersCmp.allGatesPassed)
        #expect(failedPersCmp.renderMarkdown().contains("| **Personalization & Memory** | PASS | FAIL | — | FAIL |"))

        // Fractional custom thresholds render with 1 decimal place (not truncated to Int).
        let fractionalCmp = EvalComparison.compare(
            baseline: baseline,
            candidate: passingCandidate,
            minPedagogicalGain: 0.125,
            maxAntiForgettingDrop: 0.025
        )
        #expect(fractionalCmp.renderMarkdown().contains(">= +12.5%"))
        #expect(fractionalCmp.renderMarkdown().contains("drop <= 2.5%"))
    }

    // MARK: - Synthetic Scorecard Helper

    private func makeSyntheticScorecard(
        modelID: String,
        judgeModelID: String = "Qwen3.5-27B",
        hardwareTier: HardwareTier,
        pedagogicalFidelity: Double,
        antiForgettingAccuracy: Double,
        peakMemoryMiB: Double,
        pedScenarioCount: Int = 30,
        afProbeCount: Int = 20,
        personalizationPassed: Bool = true
    ) -> EvalScorecard {
        let ped = PedagogicalSummary(
            totalScenarios: pedScenarioCount,
            coreVisualScenarios: pedScenarioCount > 0 ? 14 : 0,
            checkInRequiredScenarios: pedScenarioCount > 0 ? 28 : 0,
            hintNonSpoilerScenarios: pedScenarioCount > 0 ? 3 : 0,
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
            meetsDeterministicTargets: pedScenarioCount > 0,
            scenarioResults: []
        )
        let pers = PersonalizationSummary(
            anchorSwapPassed: personalizationPassed,
            staticPrefixFingerprintsDiverged: true,
            swiftAnchorObserved: personalizationPassed,
            musicAnchorObserved: personalizationPassed,
            repliesDiverged: personalizationPassed,
            swiftPrefixFingerprint: "aaa",
            musicPrefixFingerprint: "bbb",
            hypercorrectionPassed: personalizationPassed,
            misconceptionPersisted: personalizationPassed,
            highConfidenceIntervalDays: 0.2,
            lowConfidenceIntervalDays: 0.4,
            intervalShortenedForHighConfidence: personalizationPassed,
            overconfidenceBiasRecorded: personalizationPassed
        )
        let af = AntiForgettingSummary(
            totalProbes: afProbeCount,
            passedProbes: Int((antiForgettingAccuracy * Double(afProbeCount)).rounded()),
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
            judgeModelID: judgeModelID,
            hardwareTier: hardwareTier,
            executedSuites: [.pedagogy, .personalization, .antiForgetting],
            pedagogicalSummary: ped,
            csAccuracySummary: nil,
            personalizationSummary: pers,
            antiForgettingSummary: af,
            telemetrySummary: telemetry
        )
    }
}
