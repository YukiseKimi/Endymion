import EndymionCore
import EndymionEval
import EndymionInference
import EndymionMemory
import EndymionRAG
import EndymionTools
import Foundation

private enum EvalCLIAction {
    case help
    case runMock(MockRunOptions)
    case runLive(LiveRunOptions)
    case compare(CompareOptions)
}

private struct MockRunOptions {
    var suites: Set<EvalSuiteKind> = Set(EvalSuiteKind.allCases)
    var limit: Int? = nil
    var outPath: String? = nil
}

private struct LiveRunOptions {
    var modelID: String
    var judgeModelID: String? = nil
    var suites: Set<EvalSuiteKind> = Set(EvalSuiteKind.allCases)
    var limit: Int? = nil
    var outPath: String? = nil
    var maxTokens: Int = 768
}

private struct CompareOptions {
    var baselinePath: String
    var candidatePath: String
    var minPedagogicalGain: Double = 0.15
    var maxAntiForgettingDrop: Double = 0.03
}

private enum EvalCLIError: LocalizedError {
    case missingValue(String)
    case invalidMode(String)
    case missingModelForLiveMode
    case invalidSuite(String)
    case invalidPositiveInteger(flag: String, value: String)
    case invalidUnitFloat(flag: String, value: String)
    case unknownFlag(String)
    case missingCompareArguments
    case mutuallyExclusiveFlags(String)
    case missingRequiredAction

    var errorDescription: String? {
        switch self {
        case .missingValue(let flag):
            return "Flag '\(flag)' requires a value."
        case .invalidMode(let mode):
            return "Unknown mode '\(mode)'. Expected 'mock' or 'live'."
        case .missingModelForLiveMode:
            return "Live mode requires '--model <hf-id>'."
        case .invalidSuite(let value):
            return "Unknown suite '\(value)'. Expected one of: all, pedagogy, cs, personalization, antiforgetting."
        case .invalidPositiveInteger(let flag, let value):
            return "Invalid positive integer for '\(flag)': '\(value)'."
        case .invalidUnitFloat(let flag, let value):
            return "Invalid number in [0, 1] for '\(flag)': '\(value)'."
        case .unknownFlag(let flag):
            return "Unknown argument '\(flag)'. Run 'endymion-eval --help' for usage."
        case .missingCompareArguments:
            return "'--compare' requires two paths: '--compare <baseline.json> <candidate.json>'."
        case .mutuallyExclusiveFlags(let detail):
            return "Mutually exclusive flags: \(detail)"
        case .missingRequiredAction:
            return "Specify '--mode mock', '--model <hf-id>' (or '--mode live --model <hf-id>'), or '--compare <baseline.json> <candidate.json>'. Run 'endymion-eval --help' for usage."
        }
    }
}

private final class DownloadProgressLogger: @unchecked Sendable {
    private let lock = NSLock()
    private let label: String
    private var lastPercent = -1

    init(label: String) {
        self.label = label
    }

    func report(_ fraction: Double) {
        let percent = min(100, max(0, Int((fraction * 100.0).rounded())))
        let shouldPrint = lock.withLock { () -> Bool in
            guard percent >= lastPercent + 10 || (percent == 100 && lastPercent < 100) else {
                return false
            }
            lastPercent = percent
            return true
        }
        if shouldPrint {
            fputs("[endymion-eval] Downloading \(label): \(percent)%\n", stderr)
            fflush(stderr)
        }
    }
}

private enum EndymionEvalCLIRunner {
    static func run() async {
        do {
            let action = try parse(arguments: Array(CommandLine.arguments.dropFirst()))
            switch action {
            case .help:
                printUsage()
                exit(0)

            case .runMock(let options):
                let passed = try await executeMock(options: options)
                exit(passed ? 0 : 1)

            case .runLive(let options):
                let passed = try await executeLive(options: options)
                exit(passed ? 0 : 1)

            case .compare(let options):
                let passed = try executeCompare(options: options)
                exit(passed ? 0 : 1)
            }
        } catch {
            fputs("Error: \(error.localizedDescription)\n", stderr)
            exit(1)
        }
    }

    private static func parse(arguments: [String]) throws -> EvalCLIAction {
        guard !arguments.isEmpty else {
            return .help
        }

        if arguments.contains("--help") || arguments.contains("-h") || arguments.first == "help" {
            return .help
        }

        var mode: String? = nil
        var modelID: String? = nil
        var judgeID: String? = nil
        var suites: Set<EvalSuiteKind>? = nil
        var limit: Int? = nil
        var outPath: String? = nil
        var maxTokens = 768
        var hasMaxTokens = false
        var compareBaseline: String? = nil
        var compareCandidate: String? = nil
        var minGain = 0.15
        var maxDrop = 0.03

        var index = 0
        while index < arguments.count {
            let arg = arguments[index]
            switch arg {
            case "--mode":
                index += 1
                guard index < arguments.count else { throw EvalCLIError.missingValue(arg) }
                mode = arguments[index].lowercased()

            case "--model":
                index += 1
                guard index < arguments.count else { throw EvalCLIError.missingValue(arg) }
                modelID = arguments[index]

            case "--judge":
                index += 1
                guard index < arguments.count else { throw EvalCLIError.missingValue(arg) }
                judgeID = arguments[index]

            case "--suite":
                index += 1
                guard index < arguments.count else { throw EvalCLIError.missingValue(arg) }
                let parsed = try parseSuiteSpec(arguments[index])
                if suites == nil {
                    suites = parsed
                } else {
                    suites?.formUnion(parsed)
                }

            case "--limit":
                index += 1
                guard index < arguments.count else { throw EvalCLIError.missingValue(arg) }
                guard let parsed = Int(arguments[index]), parsed > 0 else {
                    throw EvalCLIError.invalidPositiveInteger(flag: arg, value: arguments[index])
                }
                limit = parsed

            case "--max-tokens":
                index += 1
                guard index < arguments.count else { throw EvalCLIError.missingValue(arg) }
                guard let parsed = Int(arguments[index]), parsed > 0 else {
                    throw EvalCLIError.invalidPositiveInteger(flag: arg, value: arguments[index])
                }
                maxTokens = parsed
                hasMaxTokens = true

            case "--out":
                index += 1
                guard index < arguments.count else { throw EvalCLIError.missingValue(arg) }
                outPath = arguments[index]

            case "--compare":
                guard index + 2 < arguments.count,
                      !arguments[index + 1].hasPrefix("-"),
                      !arguments[index + 2].hasPrefix("-")
                else {
                    throw EvalCLIError.missingCompareArguments
                }
                compareBaseline = arguments[index + 1]
                compareCandidate = arguments[index + 2]
                index += 2

            case "--min-pedagogical-gain":
                index += 1
                guard index < arguments.count else { throw EvalCLIError.missingValue(arg) }
                guard let parsed = Double(arguments[index]), parsed.isFinite, parsed >= 0.0, parsed <= 1.0 else {
                    throw EvalCLIError.invalidUnitFloat(flag: arg, value: arguments[index])
                }
                minGain = parsed

            case "--max-anti-forgetting-drop":
                index += 1
                guard index < arguments.count else { throw EvalCLIError.missingValue(arg) }
                guard let parsed = Double(arguments[index]), parsed.isFinite, parsed >= 0.0, parsed <= 1.0 else {
                    throw EvalCLIError.invalidUnitFloat(flag: arg, value: arguments[index])
                }
                maxDrop = parsed

            default:
                throw EvalCLIError.unknownFlag(arg)
            }
            index += 1
        }

        if let baseline = compareBaseline, let candidate = compareCandidate {
            if mode != nil || modelID != nil || judgeID != nil || suites != nil || limit != nil || outPath != nil || hasMaxTokens {
                throw EvalCLIError.mutuallyExclusiveFlags(
                    "'--compare' cannot be combined with '--mode', '--model', '--judge', '--suite', '--limit', '--max-tokens', or '--out'."
                )
            }
            return .compare(
                CompareOptions(
                    baselinePath: baseline,
                    candidatePath: candidate,
                    minPedagogicalGain: minGain,
                    maxAntiForgettingDrop: maxDrop
                )
            )
        }

        let resolvedSuites = suites ?? Set(EvalSuiteKind.allCases)
        let effectiveMode: String?
        if let explicitMode = mode {
            effectiveMode = explicitMode
        } else if modelID != nil {
            // Infer live mode when `--model <hf-id>` is passed directly (e.g. `endymion-eval --model X --judge Y`).
            effectiveMode = "live"
        } else {
            effectiveMode = nil
        }

        switch effectiveMode {
        case "mock":
            if modelID != nil || judgeID != nil {
                throw EvalCLIError.mutuallyExclusiveFlags(
                    "'--mode mock' cannot be combined with '--model' or '--judge'."
                )
            }
            return .runMock(
                MockRunOptions(
                    suites: resolvedSuites,
                    limit: limit,
                    outPath: outPath
                )
            )
        case "live":
            guard let modelID, !modelID.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                throw EvalCLIError.missingModelForLiveMode
            }
            return .runLive(
                LiveRunOptions(
                    modelID: modelID,
                    judgeModelID: judgeID,
                    suites: resolvedSuites,
                    limit: limit,
                    outPath: outPath,
                    maxTokens: maxTokens
                )
            )
        case let other?:
            throw EvalCLIError.invalidMode(other)
        case nil:
            throw EvalCLIError.missingRequiredAction
        }
    }

    private static func parseSuiteSpec(_ raw: String) throws -> Set<EvalSuiteKind> {
        var result = Set<EvalSuiteKind>()
        for part in raw.split(separator: ",") {
            let token = part.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            guard !token.isEmpty else { continue }
            switch token {
            case "all":
                result.formUnion(EvalSuiteKind.allCases)
            case "pedagogy", "pedagogical":
                result.insert(.pedagogy)
            case "cs", "cs_accuracy", "cs-accuracy":
                result.insert(.csAccuracy)
            case "personalization", "memory":
                result.insert(.personalization)
            case "antiforgetting", "anti_forgetting", "anti-forgetting":
                result.insert(.antiForgetting)
            default:
                throw EvalCLIError.invalidSuite(token)
            }
        }
        guard !result.isEmpty else {
            throw EvalCLIError.invalidSuite(raw)
        }
        return result
    }

    private static func executeMock(options: MockRunOptions) async throws -> Bool {
        let profile = HardwareProfile.detect()
        let engine = MockEvalEngine()
        let judge = HeuristicPedagogicalJudge()

        fputs("[endymion-eval] Running deterministic MOCK evaluation on \(profile.tier.rawValue)\n", stderr)
        fflush(stderr)

        let config = EvalRunConfiguration(
            suites: options.suites,
            maxPerSuite: options.limit,
            modelID: "mock-endymion-tutor",
            hardwareProfile: profile,
            progressHandler: { line in
                fputs("[endymion-eval] \(line)\n", stderr)
                fflush(stderr)
            }
        )

        let runner = EvalRunner(
            engine: engine,
            judge: judge,
            codeVerifier: CodeSnippetVerifier(),
            configuration: config
        )

        let scorecard = try await runner.run()
        print(scorecard.renderSummary())

        if let outPath = options.outPath {
            let url = resolveURL(outPath)
            try scorecard.writeJSON(to: url)
            fputs("[endymion-eval] Wrote scorecard JSON to \(url.path)\n", stderr)
        }

        return scorecard.overallPassed
    }

    private static func executeLive(options: LiveRunOptions) async throws -> Bool {
        let profile = HardwareProfile.detect()
        let cachePolicy = HybridCachePolicy.forProfile(profile)
        let watchdog = MemoryPressureWatchdog(cacheClearer: MemoryPressureWatchdog.mlxCacheClearer)

        let tempCacheDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("endymion-eval-prefix-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tempCacheDir) }

        let modelProgress = DownloadProgressLogger(label: options.modelID)
        let engine = Qwen35Engine(
            modelID: options.modelID,
            hardwareProfile: profile,
            cachePolicy: cachePolicy,
            snapshotStore: PrefixSnapshotStore(directory: tempCacheDir),
            watchdog: watchdog,
            onDownloadProgress: { fraction in
                modelProgress.report(fraction)
            }
        )
        await engine.attachMemoryPressureWatchdog()

        let judge: any PedagogicalJudge
        if let judgeModelID = options.judgeModelID {
            if judgeModelID == options.modelID {
                judge = LLMBackedPedagogicalJudge(engine: engine, judgeModelID: judgeModelID)
            } else {
                let judgeProgress = DownloadProgressLogger(label: judgeModelID)
                let judgeEngine = Qwen35Engine(
                    modelID: judgeModelID,
                    hardwareProfile: profile,
                    cachePolicy: cachePolicy,
                    snapshotStore: PrefixSnapshotStore(directory: tempCacheDir),
                    watchdog: watchdog,
                    onDownloadProgress: { fraction in
                        judgeProgress.report(fraction)
                    }
                )
                await judgeEngine.attachMemoryPressureWatchdog()
                judge = LLMBackedPedagogicalJudge(engine: judgeEngine, judgeModelID: judgeModelID)
            }
        } else {
            judge = HeuristicPedagogicalJudge()
        }

        let sharesEngineWithJudge = (options.judgeModelID == options.modelID)

        fputs("[endymion-eval] Running LIVE evaluation: model=\(options.modelID), judge=\(judge.judgeModelID), tier=\(profile.tier.rawValue), two_phase_unload=\(!sharesEngineWithJudge)\n", stderr)
        fflush(stderr)

        let config = EvalRunConfiguration(
            suites: options.suites,
            maxPerSuite: options.limit,
            modelID: options.modelID,
            hardwareProfile: profile,
            maxTokensPerTurn: options.maxTokens,
            temperature: 0.2,
            unloadCandidateBeforeJudging: !sharesEngineWithJudge,
            unloadJudgeAfterScoring: true,
            progressHandler: { line in
                fputs("[endymion-eval] \(line)\n", stderr)
                fflush(stderr)
            }
        )

        let runner = EvalRunner(
            engine: engine,
            judge: judge,
            codeVerifier: CodeSnippetVerifier(),
            configuration: config
        )

        let scorecard: EvalScorecard
        do {
            scorecard = try await runner.run()
        } catch {
            await engine.unload()
            await judge.unload()
            throw error
        }
        await engine.unload()
        await judge.unload()

        print(scorecard.renderSummary())

        if let outPath = options.outPath {
            let url = resolveURL(outPath)
            try scorecard.writeJSON(to: url)
            fputs("[endymion-eval] Wrote scorecard JSON to \(url.path)\n", stderr)
        }

        return scorecard.overallPassed
    }

    private static func executeCompare(options: CompareOptions) throws -> Bool {
        let baseline = try EvalScorecard.loadJSON(from: resolveURL(options.baselinePath))
        let candidate = try EvalScorecard.loadJSON(from: resolveURL(options.candidatePath))

        let comparison = EvalComparison.compare(
            baseline: baseline,
            candidate: candidate,
            minPedagogicalGain: options.minPedagogicalGain,
            maxAntiForgettingDrop: options.maxAntiForgettingDrop
        )

        print(comparison.renderMarkdown())
        return comparison.allGatesPassed
    }

    private static func resolveURL(_ rawPath: String) -> URL {
        let expanded = NSString(string: rawPath).expandingTildeInPath
        if expanded.hasPrefix("/") {
            return URL(fileURLWithPath: expanded)
        }
        return URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
            .appendingPathComponent(expanded)
    }

    private static func printUsage() {
        print("""
        endymion-eval — Endymion Automated Pedagogical, CS & Regression Harness

        Usage:
          endymion-eval --mode mock [--suite <spec>] [--limit <n>] [--out <path.json>]
          endymion-eval [--mode live] --model <hf-id> [--judge <hf-id>] [--suite <spec>] [--limit <n>] [--out <path.json>]
          endymion-eval --compare <baseline.json> <candidate.json> [--min-pedagogical-gain <float>] [--max-anti-forgetting-drop <float>]
          endymion-eval --help

        Options:
          --mode <mock|live>                 Execution backend ('mock' runs deterministic CI smoke + live code sandbox)
          --model <hf-id>                    Hugging Face MLX model ID for live evaluation
          --judge <hf-id>                    Optional Hugging Face MLX model ID for blind LLM rubric judging
          --suite <spec>                     Comma-separated or repeated: all, pedagogy, cs, personalization, antiforgetting
          --limit <n>                        Cap scenarios/probes per suite for quick smoke runs
          --max-tokens <n>                   Max generated tokens per turn in live mode (default: 768)
          --out <path.json>                  Write JSON EvalScorecard to disk
          --compare <base.json> <cand.json>  Print side-by-side Markdown diff & enforce Milestone 6 release gates
          --min-pedagogical-gain <0..1>      Minimum pedagogical fidelity gain (default: 0.15)
          --max-anti-forgetting-drop <0..1>  Maximum allowed anti-forgetting drop (default: 0.03)
        """)
    }
}

await EndymionEvalCLIRunner.run()
