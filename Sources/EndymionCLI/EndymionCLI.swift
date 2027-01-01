import EndymionCore
import EndymionInference
import EndymionMemory
import EndymionPedagogy
import EndymionTools
import Foundation

private struct ToolSmokeOptions: Sendable {
    static let defaultModelID = "mlx-community/Qwen3.5-9B-MLX-4bit"

    var modelID: String = ToolSmokeOptions.defaultModelID
    var cacheDirectory: URL? = nil
    var maxTokens: Int = 512
}

private struct BenchmarkOptions: Sendable {
    var configuration: BenchmarkConfiguration = BenchmarkConfiguration()
    var outPath: String? = nil
}

private enum CLICommand {
    case help
    case hardware
    case smoke(SmokeRunRequest)
    case toolSmoke(ToolSmokeOptions)
    case benchmark(BenchmarkOptions)
}

private enum CLIParseError: LocalizedError {
    case unknownCommand(String)
    case missingValue(String)
    case invalidInteger(flag: String, value: String)
    case invalidFloat(flag: String, value: String)
    case unknownFlag(String)

    var errorDescription: String? {
        switch self {
        case .unknownCommand(let command):
            return "Unknown command '\(command)'. Run 'endymion-cli --help' for usage."
        case .missingValue(let flag):
            return "Flag '\(flag)' requires a value."
        case .invalidInteger(let flag, let value):
            return "Invalid integer for '\(flag)': '\(value)'."
        case .invalidFloat(let flag, let value):
            return "Invalid non-negative number for '\(flag)': '\(value)'."
        case .unknownFlag(let flag):
            return "Unknown flag '\(flag)'. Run 'endymion-cli --help' for usage."
        }
    }
}

private enum ToolSmokeValidationError: LocalizedError {
    case failedGates([String])

    var errorDescription: String? {
        switch self {
        case .failedGates(let failures):
            return "tool-smoke verification failed:\n" + failures.map { "  - \($0)" }.joined(separator: "\n")
        }
    }
}

private final class ProgressReporter: @unchecked Sendable {
    private let lock = NSLock()
    private var lastReportedPercent = -1

    func report(_ fraction: Double) {
        let percent = min(100, max(0, Int((fraction * 100.0).rounded())))
        let shouldPrint = lock.withLock { () -> Bool in
            if percent < lastReportedPercent {
                // New download started (e.g., comparison model in `benchmark`); reset progress floor.
                lastReportedPercent = percent
                return true
            }
            guard percent >= lastReportedPercent + 10 || (percent == 100 && lastReportedPercent < 100) else {
                return false
            }
            lastReportedPercent = percent
            return true
        }
        if shouldPrint {
            fputs("[endymion] Downloading model: \(percent)%\n", stderr)
            fflush(stderr)
        }
    }
}

@main
struct EndymionCLIMain {
    static func main() async {
        do {
            let command = try parse(arguments: Array(CommandLine.arguments.dropFirst()))
            switch command {
            case .help:
                printUsage()
            case .hardware:
                try runHardwareCheck()
            case .smoke(let request):
                try await runSmoke(request: request)
            case .toolSmoke(let options):
                try await runToolSmoke(options: options)
            case .benchmark(let options):
                try await runBenchmark(options: options)
            }
        } catch {
            fputs("Error: \(error.localizedDescription)\n", stderr)
            exit(1)
        }
    }

    private static func parse(arguments: [String]) throws -> CLICommand {
        guard let first = arguments.first else {
            return .help
        }

        switch first {
        case "-h", "--help", "help":
            return .help
        case "hardware":
            return .hardware
        case "smoke":
            return .smoke(try parseSmokeFlags(Array(arguments.dropFirst())))
        case "tool-smoke", "--tool-smoke":
            return .toolSmoke(try parseToolSmokeFlags(Array(arguments.dropFirst())))
        case "benchmark":
            return .benchmark(try parseBenchmarkFlags(Array(arguments.dropFirst())))
        default:
            throw CLIParseError.unknownCommand(first)
        }
    }

    private static func parseSmokeFlags(_ args: [String]) throws -> SmokeRunRequest {
        var request = SmokeRunRequest()
        var index = 0

        while index < args.count {
            let flag = args[index]
            switch flag {
            case "--model":
                index += 1
                guard index < args.count else { throw CLIParseError.missingValue(flag) }
                request.modelID = args[index]
            case "--prompt":
                index += 1
                guard index < args.count else { throw CLIParseError.missingValue(flag) }
                request.prompt = args[index]
            case "--max-tokens":
                index += 1
                guard index < args.count else { throw CLIParseError.missingValue(flag) }
                guard let parsed = Int(args[index]), parsed > 0 else {
                    throw CLIParseError.invalidInteger(flag: flag, value: args[index])
                }
                request.maxTokens = parsed
            case "--temperature", "--temp":
                index += 1
                guard index < args.count else { throw CLIParseError.missingValue(flag) }
                guard let parsed = Float(args[index]), parsed.isFinite, parsed >= 0 else {
                    throw CLIParseError.invalidFloat(flag: flag, value: args[index])
                }
                request.temperature = parsed
            case "--enable-thinking":
                request.disableThinking = false
            case "--disable-thinking":
                request.disableThinking = true
            default:
                throw CLIParseError.unknownFlag(flag)
            }
            index += 1
        }

        return request
    }

    private static func parseToolSmokeFlags(_ args: [String]) throws -> ToolSmokeOptions {
        var options = ToolSmokeOptions()
        var index = 0

        while index < args.count {
            let flag = args[index]
            switch flag {
            case "--model":
                index += 1
                guard index < args.count else { throw CLIParseError.missingValue(flag) }
                options.modelID = args[index]
            case "--cache-dir":
                index += 1
                guard index < args.count else { throw CLIParseError.missingValue(flag) }
                let expanded = NSString(string: args[index]).expandingTildeInPath
                options.cacheDirectory = URL(fileURLWithPath: expanded, isDirectory: true)
            case "--max-tokens":
                index += 1
                guard index < args.count else { throw CLIParseError.missingValue(flag) }
                guard let parsed = Int(args[index]), parsed > 0 else {
                    throw CLIParseError.invalidInteger(flag: flag, value: args[index])
                }
                options.maxTokens = parsed
            default:
                throw CLIParseError.unknownFlag(flag)
            }
            index += 1
        }

        return options
    }

    private static func parseBenchmarkFlags(_ args: [String]) throws -> BenchmarkOptions {
        var options = BenchmarkOptions()
        var index = 0

        while index < args.count {
            let flag = args[index]
            switch flag {
            case "--model":
                index += 1
                guard index < args.count else { throw CLIParseError.missingValue(flag) }
                let value = args[index].trimmingCharacters(in: .whitespacesAndNewlines)
                guard !value.isEmpty else { throw CLIParseError.missingValue(flag) }
                options.configuration.primaryModelReference = value
            case "--compare-model":
                index += 1
                guard index < args.count else { throw CLIParseError.missingValue(flag) }
                let value = args[index].trimmingCharacters(in: .whitespacesAndNewlines)
                guard !value.isEmpty else { throw CLIParseError.missingValue(flag) }
                options.configuration.compareModelReference = value
            case "--runs":
                index += 1
                guard index < args.count else { throw CLIParseError.missingValue(flag) }
                guard let parsed = Int(args[index]), parsed > 0 else {
                    throw CLIParseError.invalidInteger(flag: flag, value: args[index])
                }
                options.configuration.runs = parsed
            case "--max-tokens":
                index += 1
                guard index < args.count else { throw CLIParseError.missingValue(flag) }
                guard let parsed = Int(args[index]), parsed > 0 else {
                    throw CLIParseError.invalidInteger(flag: flag, value: args[index])
                }
                options.configuration.maxTokens = parsed
            case "--prompt":
                index += 1
                guard index < args.count else { throw CLIParseError.missingValue(flag) }
                options.configuration.prompt = args[index]
            case "--out":
                index += 1
                guard index < args.count else { throw CLIParseError.missingValue(flag) }
                let value = args[index].trimmingCharacters(in: .whitespacesAndNewlines)
                guard !value.isEmpty else { throw CLIParseError.missingValue(flag) }
                options.outPath = value
            case "--temperature", "--temp":
                index += 1
                guard index < args.count else { throw CLIParseError.missingValue(flag) }
                guard let parsed = Float(args[index]), parsed.isFinite, parsed >= 0 else {
                    throw CLIParseError.invalidFloat(flag: flag, value: args[index])
                }
                options.configuration.temperature = parsed
            case "--enable-thinking":
                options.configuration.disableThinking = false
            case "--disable-thinking":
                options.configuration.disableThinking = true
            default:
                throw CLIParseError.unknownFlag(flag)
            }
            index += 1
        }

        return options
    }

    private static func printUsage() {
        print("""
        Endymion CLI — Local Personalized Cognitive Tutor

        Usage:
          endymion-cli hardware
          endymion-cli smoke [options]
          endymion-cli tool-smoke [options]
          endymion-cli benchmark [options]

        Smoke options:
          --model <id|path>          Hugging Face MLX model ID or local checkpoint directory (default: \(HardwareProfile.smokeModelID))
          --prompt <text>            Prompt to run for the smoke test
          --max-tokens <int>         Maximum tokens to generate (default: 160)
          --temperature <float>      Sampling temperature >= 0.0 (use 0.0 for greedy parity checks; default: 0.2)
          --enable-thinking          Allow Qwen 3.5 <think> reasoning tokens
          --disable-thinking         Disable <think> tokens for fast smoke verification (default)

        Tool-smoke options:
          --model <id|path>          Hugging Face MLX model ID or local checkpoint directory (default: \(ToolSmokeOptions.defaultModelID))
          --cache-dir <path>         Directory for `.safetensors` prefix snapshots (default: ephemeral temp dir)
          --max-tokens <int>         Maximum visible tokens per turn (default: 512)

        Benchmark options:
          --model <id|local-dir>     Primary Hugging Face MLX model ID or local checkpoint directory (default: \(HardwareProfile.smokeModelID))
          --compare-model <id|dir>   Optional second model or fused checkpoint for side-by-side comparison
          --runs <int>               Measured iterations per model (default: 3)
          --max-tokens <int>         Maximum tokens generated per run (default: 160)
          --prompt <text>            Custom benchmark prompt
          --temperature <float>      Sampling temperature >= 0.0 (default: 0.0 for reproducible throughput)
          --enable-thinking          Allow Qwen 3.5 <think> reasoning tokens during benchmark runs
          --disable-thinking         Disable <think> tokens for reproducible throughput (default)
          --out <json-path>          Write structured BenchmarkReport JSON to disk
        """)
    }

    private static func runHardwareCheck() throws {
        let profile = HardwareProfile.detect()
        let cachePolicy = HybridCachePolicy.forProfile(profile)
        let db = try EndymionDatabase.inMemory()
        let dbHealthy = try db.verifyConnection()

        print("""
        === Endymion Hardware Profile ===
        Tier:              \(profile.tier.rawValue)
        Physical RAM:      \(String(format: "%.1f GiB", profile.physicalMemoryGiB))
        MLX Cache Cap:     \(profile.mlxCacheLimitMiB) MiB
        Hybrid KV Bits:    \(cachePolicy.attentionKVBits.map { "\($0)-bit attention KV / FP16 recurrent" } ?? "FP16 full precision")
        Interactive Model: \(profile.defaultInteractiveModelID)
        Deep CS Model:     \(profile.defaultDeepModelID)
        Target Context:    \(profile.targetContextTokens) tokens
        Thinking Cap:      \(profile.maxThinkingTokens) tokens
        SQLite (GRDB):     \(dbHealthy ? "OK (foreign keys enabled)" : "FAILED")
        """)
    }

    private static func runSmoke(request: SmokeRunRequest) async throws {
        let profile = HardwareProfile.detect()
        fputs("[endymion] Hardware tier: \(profile.tier.rawValue) (\(String(format: "%.1f GiB", profile.physicalMemoryGiB)), MLX cache cap \(profile.mlxCacheLimitMiB) MiB)\n", stderr)
        fputs("[endymion] Loading model: \(request.modelID)\n", stderr)
        fflush(stderr)

        let progressReporter = ProgressReporter()
        let report = try await SmokeGenerator.run(
            request: request,
            hardwareProfile: profile,
            onDownloadProgress: { fraction in
                progressReporter.report(fraction)
            },
            onChunk: { chunk in
                print(chunk, terminator: "")
                fflush(stdout)
            }
        )

        print("\n")
        if !report.reasoningText.isEmpty {
            print("[endymion] Reasoning captured: \(report.reasoningText.count) chars")
        }
        print("""
        === Endymion Smoke Telemetry ===
        Model:             \(report.modelID)
        Load Time:         \(String(format: "%.2f s", report.loadDurationSeconds))
        Generate Time:     \(String(format: "%.2f s", report.generateDurationSeconds))
        Prompt:            \(report.promptTokens) tokens (\(String(format: "%.1f tok/s", report.promptTokensPerSecond)))
        Generation:        \(report.generatedTokens) tokens (\(String(format: "%.1f tok/s", report.generationTokensPerSecond)))
        Model Weights:     \(String(format: "%.1f MiB", report.modelWeightMiB))
        Active Metal Mem:  \(String(format: "%.1f MiB", report.activeMemoryMiB))
        Cache Metal Mem:   \(String(format: "%.1f MiB", report.cacheMemoryMiB))
        Peak Metal Mem:    \(String(format: "%.1f MiB", report.peakMemoryMiB))
        """)
    }

    private static func runToolSmoke(options: ToolSmokeOptions) async throws {
        let profile = HardwareProfile.detect()
        let cachePolicy = HybridCachePolicy.forProfile(profile)

        let ownsTempCacheDir = options.cacheDirectory == nil
        let cacheDir = options.cacheDirectory ?? FileManager.default.temporaryDirectory
            .appendingPathComponent("endymion-tool-smoke-\(UUID().uuidString)", isDirectory: true)
        defer {
            if ownsTempCacheDir {
                try? FileManager.default.removeItem(at: cacheDir)
            }
        }

        fputs("[endymion] Hardware tier: \(profile.tier.rawValue) (\(String(format: "%.1f GiB", profile.physicalMemoryGiB)), MLX cache cap \(profile.mlxCacheLimitMiB) MiB)\n", stderr)
        fputs("[endymion] Hybrid cache: \(cachePolicy.attentionKVBits.map { "\($0)-bit attention KV / FP16 Gated DeltaNet recurrent" } ?? "FP16")\n", stderr)
        fputs("[endymion] Model: \(options.modelID)\n", stderr)
        fputs("[endymion] Prefix snapshot dir: \(cacheDir.path)\n", stderr)
        fflush(stderr)

        let database = try EndymionDatabase.inMemory()
        let memoryStore = MemoryStore(database: database)
        let learnerProfile = LearnerProfile(
            id: LearnerProfile.defaultID,
            anchorDomains: ["Swift/iOS", "Systems Programming"],
            abstractionDirection: .bottomUp,
            pacingMode: .socratic,
            depthTarget: .engineeringImplementation,
            cognitiveBudget: .deepFocus
        )
        try memoryStore.saveProfile(learnerProfile)

        let verifier = CodeSnippetVerifier()
        let docsFetcher = WebDocsFetcher(policy: .offline)
        let searcher = FTSStudySourceSearcher(memoryStore: memoryStore)
        let toolRouter = ToolRouter(
            memoryStore: memoryStore,
            codeVerifier: verifier,
            webDocsFetcher: docsFetcher,
            studySourceSearcher: searcher
        )
        let snapshotStore = PrefixSnapshotStore(directory: cacheDir)
        let watchdog = MemoryPressureWatchdog(cacheClearer: MemoryPressureWatchdog.mlxCacheClearer)
        let progressReporter = ProgressReporter()

        let engine = Qwen35Engine(
            modelID: options.modelID,
            hardwareProfile: profile,
            cachePolicy: cachePolicy,
            snapshotStore: snapshotStore,
            watchdog: watchdog,
            onDownloadProgress: { fraction in
                progressReporter.report(fraction)
            }
        )
        await engine.attachMemoryPressureWatchdog()

        let orchestratorConfig = TutorOrchestratorConfiguration(
            maxToolRounds: 6,
            maxToolRetries: 2,
            allowOnlineDocs: false,
            maxTokensPerTurn: options.maxTokens,
            temperature: 0.2,
            hardwareProfile: profile
        )

        let session1 = TutorSession(
            topicGoal: "CPU Cache False Sharing",
            modelID: options.modelID
        )
        let orchestrator = try TutorOrchestrator(
            session: session1,
            initialConceptID: "cpu-cache-false-sharing",
            memoryStore: memoryStore,
            toolRouter: toolRouter,
            engine: engine,
            watchdog: watchdog,
            configuration: orchestratorConfig
        )

        let turnPrompts: [(label: String, text: String, confidence: Int?)] = [
            (
                "Turn 1 (Profile + Intuition)",
                "Teach me CPU cache false sharing. First call `read_learner_profile`, then give a concise plain-English intuition and ask me one prediction check question.",
                nil
            ),
            (
                "Turn 2 (Sandboxed Code Verify + Visual Artifact)",
                "Now call `verify_code_snippet` in C using `struct Counters { int64_t a; int64_t b; };` and `printf(\"%zu\\n\", offsetof(struct Counters, b));` (with `expected_output: \"8\"`), emit one `emit_visual_artifact` showing a 64-byte cache line layout, and ask me a quick check question.",
                nil
            ),
            (
                "Turn 3 (Check Answer + Record Event)",
                "Because both counters sit inside the same 64-byte cache line, MESI coherence bounces ownership back and forth between cores without corrupting data. Please call `record_learning_event` for `cpu-cache-false-sharing` and wrap up concisely.",
                2
            )
        ]

        var peakMemoryBytes = 0
        var allExecutedTools: [ExecutedToolCall] = []

        for (index, prompt) in turnPrompts.enumerated() {
            print("\n--- Session 1 · \(prompt.label) ---")
            let result = try await orchestrator.handleUserMessage(
                prompt.text,
                learnerConfidence: prompt.confidence,
                onChunk: { chunk in
                    print(chunk, terminator: "")
                    fflush(stdout)
                }
            )
            print("")
            peakMemoryBytes = max(peakMemoryBytes, result.telemetry.peakMemoryBytes)
            allExecutedTools.append(contentsOf: result.executedToolCalls)

            let toolSummary = result.executedToolCalls.isEmpty
                ? "none"
                : result.executedToolCalls.map { "\($0.call.name)(\($0.outcome.succeeded ? "ok" : "err"))" }.joined(separator: ", ")
            print(
                "[turn \(index + 1)] phase=\(result.pedagogicalState.phase.rawValue) "
                    + "tools=[\(toolSummary)] artifacts=\(result.visualArtifacts.count) "
                    + "prefix_cache=\(result.telemetry.prefixSnapshotReused ? "HIT" : "COLD_BUILD") "
                    + "cached_tokens=\(result.telemetry.cachedPromptTokens) "
                    + "gen_tokens=\(result.telemetry.generatedTokens)"
            )
            for executed in result.executedToolCalls where executed.call.name == EndymionToolName.verifyCodeSnippet.rawValue {
                print("[verify_code_snippet] \(executed.outcome.payloadJSON)")
            }
        }

        await orchestrator.flushBookkeeping()

        // Verify warm `.safetensors` prefix-snapshot reuse on a brand-new session with an empty in-RAM cache!
        // Use a profile matching Session 1's exact initial LearnerProfile so any analogy logged in Turn 3
        // cannot alter Session 2's StaticPrefix fingerprint and cause a spurious cache miss.
        print("\n--- Session 2 (Fresh Session Disk Prefix-Snapshot Reuse Check) ---")
        await engine.clearInMemoryPrefixCache()
        let warmCheckProfileID = "tool-smoke-warm-check"
        var warmCheckProfile = learnerProfile
        warmCheckProfile.id = warmCheckProfileID
        try memoryStore.saveProfile(warmCheckProfile)

        let session2 = TutorSession(
            profileID: warmCheckProfileID,
            topicGoal: "CPU Cache False Sharing (Warm Reload Check)",
            modelID: options.modelID
        )
        let freshOrchestrator = try TutorOrchestrator(
            session: session2,
            initialConceptID: "cpu-cache-false-sharing",
            memoryStore: memoryStore,
            toolRouter: toolRouter,
            engine: engine,
            watchdog: watchdog,
            configuration: orchestratorConfig
        )
        let warmResult = try await freshOrchestrator.handleUserMessage(
            "Give me one 1-sentence refresher question about why padding counters to 64 bytes prevents false sharing.",
            onChunk: { chunk in
                print(chunk, terminator: "")
                fflush(stdout)
            }
        )
        print("")
        await freshOrchestrator.flushBookkeeping()
        peakMemoryBytes = max(peakMemoryBytes, warmResult.telemetry.peakMemoryBytes)

        let persistedTurns = try memoryStore.turns(forSession: session1.id)
        let updatedConcept = try memoryStore.fetchConcept(id: "cpu-cache-false-sharing")
        let persistedSnapshots = try snapshotStore.listSnapshots()
        let peakMiB = Double(peakMemoryBytes) / Double(1 << 20)
        let succeededTools = allExecutedTools.filter(\.outcome.succeeded)
        let hasPassingCodeVerification = succeededTools.contains { executed in
            guard executed.call.name == EndymionToolName.verifyCodeSnippet.rawValue,
                  let data = executed.outcome.payloadJSON.data(using: .utf8),
                  let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
            else {
                return false
            }
            return (json["succeeded"] as? Bool) == true
        }

        print("""

        === Endymion Tool-Smoke Summary ===
        Model:                   \(options.modelID)
        Total Tool Calls:        \(allExecutedTools.count) (\(succeededTools.count) succeeded)
        Tools Invoked:           \(allExecutedTools.map(\.call.name).joined(separator: ", "))
        Verified Code Snippet:   \(hasPassingCodeVerification ? "PASS" : "MISSING/FAIL")
        Session 1 Saved Turns:   \(persistedTurns.count)
        Concept Phase / Bias:    \(updatedConcept?.currentPhase ?? "n/a") / \(String(format: "%.3f", updatedConcept?.calibrationBias ?? 0.0))
        Disk Prefix Snapshots:   \(persistedSnapshots.count)
        Fresh Session Cache Hit: \(warmResult.telemetry.prefixSnapshotReused ? "HIT (\(warmResult.telemetry.cachedPromptTokens) cached prompt tokens)" : "MISS")
        Peak Metal Memory:       \(String(format: "%.1f MiB", peakMiB))
        """)

        var gateFailures: [String] = []
        if succeededTools.isEmpty {
            gateFailures.append("No valid tool calls succeeded during Turns 1–3.")
        }
        if !hasPassingCodeVerification {
            gateFailures.append("No passing `verify_code_snippet` execution occurred during Turns 1–3.")
        }
        if persistedSnapshots.isEmpty {
            gateFailures.append("No `.safetensors` prefix snapshot was persisted to '\(cacheDir.path)'.")
        }
        if !warmResult.telemetry.prefixSnapshotReused {
            gateFailures.append("Fresh Session 2 did not reuse the persisted `.safetensors` prefix snapshot.")
        }
        if !gateFailures.isEmpty {
            throw ToolSmokeValidationError.failedGates(gateFailures)
        }
    }

    private static func runBenchmark(options: BenchmarkOptions) async throws {
        let profile = HardwareProfile.detect()
        fputs(
            "[endymion] Benchmark tier: \(profile.tier.rawValue) (\(String(format: "%.1f GiB", profile.physicalMemoryGiB)), MLX cache cap \(profile.mlxCacheLimitMiB) MiB)\n",
            stderr
        )
        fputs("[endymion] Primary model: \(options.configuration.primaryModelReference) (\(options.configuration.runs) run(s))\n", stderr)
        if let compare = options.configuration.compareModelReference {
            fputs("[endymion] Compare model: \(compare) (\(options.configuration.runs) run(s))\n", stderr)
        }
        fflush(stderr)

        let progressReporter = ProgressReporter()
        let report = try await BenchmarkRunner.run(
            configuration: options.configuration,
            hardwareProfile: profile,
            onDownloadProgress: { fraction in
                progressReporter.report(fraction)
            },
            onProgress: { line in
                fputs("[endymion] \(line)\n", stderr)
                fflush(stderr)
            }
        )

        print(report.renderMarkdown())

        if let outPath = options.outPath {
            let expanded = NSString(string: outPath).expandingTildeInPath
            let outURL: URL
            if expanded.hasPrefix("/") {
                outURL = URL(fileURLWithPath: expanded)
            } else {
                outURL = URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
                    .appendingPathComponent(expanded)
            }
            try report.writeJSON(to: outURL)
            fputs("[endymion] Wrote benchmark report JSON to \(outURL.path)\n", stderr)
            fflush(stderr)
        }
    }
}
