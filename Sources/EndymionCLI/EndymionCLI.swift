import Foundation
import EndymionInference
import EndymionMemory

private enum CLICommand {
    case help
    case hardware
    case smoke(SmokeRunRequest)
}

private enum CLIParseError: LocalizedError {
    case unknownCommand(String)
    case missingValue(String)
    case invalidInteger(flag: String, value: String)
    case unknownFlag(String)

    var errorDescription: String? {
        switch self {
        case .unknownCommand(let command):
            return "Unknown command '\(command)'. Run 'endymion-cli --help' for usage."
        case .missingValue(let flag):
            return "Flag '\(flag)' requires a value."
        case .invalidInteger(let flag, let value):
            return "Invalid integer for '\(flag)': '\(value)'."
        case .unknownFlag(let flag):
            return "Unknown flag '\(flag)'. Run 'endymion-cli --help' for usage."
        }
    }
}

private final class ProgressReporter: @unchecked Sendable {
    private let lock = NSLock()
    private var lastReportedPercent = -1

    func report(_ fraction: Double) {
        let percent = min(100, max(0, Int((fraction * 100.0).rounded())))
        let shouldPrint = lock.withLock { () -> Bool in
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

    private static func printUsage() {
        print("""
        Endymion CLI — Local Personalized Cognitive Tutor

        Usage:
          endymion-cli hardware
          endymion-cli smoke [options]

        Smoke options:
          --model <hf-id>       Hugging Face MLX model ID (default: \(HardwareProfile.smokeModelID))
          --prompt <text>       Prompt to run for the smoke test
          --max-tokens <int>    Maximum tokens to generate (default: 160)
          --enable-thinking     Allow Qwen 3.5 <think> reasoning tokens
          --disable-thinking    Disable <think> tokens for fast smoke verification (default)
        """)
    }

    private static func runHardwareCheck() throws {
        let profile = HardwareProfile.detect()
        let db = try EndymionDatabase.inMemory()
        let dbHealthy = try db.verifyConnection()

        print("""
        === Endymion Hardware Profile ===
        Tier:              \(profile.tier.rawValue)
        Physical RAM:      \(String(format: "%.1f GiB", profile.physicalMemoryGiB))
        MLX Cache Cap:     \(profile.mlxCacheLimitMiB) MiB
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
}
