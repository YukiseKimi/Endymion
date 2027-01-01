import Foundation
import MLX

/// Configuration for a cross-Mac throughput and memory benchmark run.
public struct BenchmarkConfiguration: Sendable, Equatable {
    public static let defaultPrompt =
        "In 3 concise sentences, explain how write-ahead logging (WAL) preserves crash atomicity in a database engine, and name the invariant it guarantees."

    public var primaryModelReference: String
    public var compareModelReference: String?
    public var runs: Int
    public var maxTokens: Int
    public var prompt: String
    public var temperature: Float
    public var disableThinking: Bool

    public init(
        primaryModelReference: String = HardwareProfile.smokeModelID,
        compareModelReference: String? = nil,
        runs: Int = 3,
        maxTokens: Int = 160,
        prompt: String = BenchmarkConfiguration.defaultPrompt,
        temperature: Float = 0.0,
        disableThinking: Bool = true
    ) {
        self.primaryModelReference = primaryModelReference
        self.compareModelReference = compareModelReference
        self.runs = max(1, runs)
        self.maxTokens = max(1, maxTokens)
        self.prompt = prompt
        self.temperature = temperature
        self.disableThinking = disableThinking
    }
}

/// Single-iteration measurement produced by `SmokeGenerator` (or a test double) for benchmark aggregation.
public struct BenchmarkSample: Sendable, Equatable {
    public let loadDurationSeconds: Double
    public let promptTokensPerSecond: Double
    public let generationTokensPerSecond: Double
    public let peakMemoryMiB: Double

    public init(
        loadDurationSeconds: Double,
        promptTokensPerSecond: Double,
        generationTokensPerSecond: Double,
        peakMemoryMiB: Double
    ) {
        self.loadDurationSeconds = loadDurationSeconds.isFinite ? max(0, loadDurationSeconds) : 0
        self.promptTokensPerSecond = promptTokensPerSecond.isFinite ? max(0, promptTokensPerSecond) : 0
        self.generationTokensPerSecond = generationTokensPerSecond.isFinite ? max(0, generationTokensPerSecond) : 0
        self.peakMemoryMiB = peakMemoryMiB.isFinite ? max(0, peakMemoryMiB) : 0
    }

    public init(smokeReport: SmokeRunReport) {
        self.init(
            loadDurationSeconds: smokeReport.loadDurationSeconds,
            promptTokensPerSecond: smokeReport.promptTokensPerSecond,
            generationTokensPerSecond: smokeReport.generationTokensPerSecond,
            peakMemoryMiB: smokeReport.peakMemoryMiB
        )
    }
}

/// Aggregated throughput and peak-RAM telemetry for one benchmarked model checkpoint.
public struct BenchmarkEntry: Codable, Sendable, Equatable {
    /// Strict 11 GiB (11,264 MiB) ceiling ensuring zero SSD swap on a 16 GB M4 Mac mini.
    public static let companion16GBBudgetMiB: Double = 11_264.0

    public let modelReference: String
    public let hardwareProfile: HardwareProfile
    public let runs: Int
    public let meanLoadSeconds: Double
    public let meanPromptTokensPerSecond: Double
    public let meanGenerationTokensPerSecond: Double
    public let peakMemoryMiB: Double
    public let within16GBCompanionBudget: Bool

    public init(
        modelReference: String,
        hardwareProfile: HardwareProfile,
        runs: Int,
        meanLoadSeconds: Double,
        meanPromptTokensPerSecond: Double,
        meanGenerationTokensPerSecond: Double,
        peakMemoryMiB: Double
    ) {
        let sanitizedRuns = max(0, runs)
        let sanitizedPeak = peakMemoryMiB.isFinite ? max(0, peakMemoryMiB) : 0
        self.modelReference = modelReference
        self.hardwareProfile = hardwareProfile
        self.runs = sanitizedRuns
        self.meanLoadSeconds = meanLoadSeconds.isFinite ? max(0, meanLoadSeconds) : 0
        self.meanPromptTokensPerSecond = meanPromptTokensPerSecond.isFinite ? max(0, meanPromptTokensPerSecond) : 0
        self.meanGenerationTokensPerSecond = meanGenerationTokensPerSecond.isFinite ? max(0, meanGenerationTokensPerSecond) : 0
        self.peakMemoryMiB = sanitizedPeak
        self.within16GBCompanionBudget = sanitizedRuns > 0
            && peakMemoryMiB.isFinite
            && sanitizedPeak < Self.companion16GBBudgetMiB
    }

    /// Aggregates one or more per-run samples into mean load/throughput metrics and max peak memory.
    public static func aggregate(
        modelReference: String,
        hardwareProfile: HardwareProfile,
        samples: [BenchmarkSample]
    ) -> BenchmarkEntry {
        guard !samples.isEmpty else {
            return BenchmarkEntry(
                modelReference: modelReference,
                hardwareProfile: hardwareProfile,
                runs: 0,
                meanLoadSeconds: 0,
                meanPromptTokensPerSecond: 0,
                meanGenerationTokensPerSecond: 0,
                peakMemoryMiB: 0
            )
        }

        let count = Double(samples.count)
        let meanLoad = samples.reduce(0.0) { $0 + $1.loadDurationSeconds } / count
        let meanPromptTPS = samples.reduce(0.0) { $0 + $1.promptTokensPerSecond } / count
        let meanGenTPS = samples.reduce(0.0) { $0 + $1.generationTokensPerSecond } / count
        let maxPeakMiB = samples.map(\.peakMemoryMiB).max() ?? 0.0

        return BenchmarkEntry(
            modelReference: modelReference,
            hardwareProfile: hardwareProfile,
            runs: samples.count,
            meanLoadSeconds: meanLoad,
            meanPromptTokensPerSecond: meanPromptTPS,
            meanGenerationTokensPerSecond: meanGenTPS,
            peakMemoryMiB: maxPeakMiB
        )
    }
}

/// Side-by-side performance delta (`comparison - primary`) between two benchmarked checkpoints.
public struct BenchmarkDelta: Codable, Sendable, Equatable {
    public let loadSecondsDelta: Double
    public let promptTokensPerSecondDelta: Double
    public let generationTokensPerSecondDelta: Double
    public let generationSpeedupFactor: Double
    public let peakMemoryMiBDelta: Double

    public init(primary: BenchmarkEntry, comparison: BenchmarkEntry) {
        self.loadSecondsDelta = comparison.meanLoadSeconds - primary.meanLoadSeconds
        self.promptTokensPerSecondDelta = comparison.meanPromptTokensPerSecond - primary.meanPromptTokensPerSecond
        self.generationTokensPerSecondDelta = comparison.meanGenerationTokensPerSecond - primary.meanGenerationTokensPerSecond
        if primary.meanGenerationTokensPerSecond > 0 {
            self.generationSpeedupFactor = comparison.meanGenerationTokensPerSecond / primary.meanGenerationTokensPerSecond
        } else {
            self.generationSpeedupFactor = 0.0
        }
        self.peakMemoryMiBDelta = comparison.peakMemoryMiB - primary.peakMemoryMiB
    }
}

/// Serializable cross-Mac benchmark report supporting single-model runs and two-model comparisons
/// (e.g., fused 4-bit export vs. base/adapter checkpoint on M1 Max 64 GB and M4 Mac mini 16 GB).
public struct BenchmarkReport: Codable, Sendable, Equatable {
    public let generatedAt: Date
    public let prompt: String
    public let maxTokens: Int
    public let primary: BenchmarkEntry
    public let comparison: BenchmarkEntry?
    public let delta: BenchmarkDelta?

    public init(
        generatedAt: Date = Date(),
        prompt: String,
        maxTokens: Int,
        primary: BenchmarkEntry,
        comparison: BenchmarkEntry? = nil
    ) {
        self.generatedAt = generatedAt
        self.prompt = prompt
        self.maxTokens = max(1, maxTokens)
        self.primary = primary
        self.comparison = comparison
        self.delta = comparison.map { BenchmarkDelta(primary: primary, comparison: $0) }
    }

    /// Renders a clean Markdown table suitable for release notes, PR comments, and terminal output.
    public func renderMarkdown() -> String {
        let profile = primary.hardwareProfile
        var lines: [String] = [
            "# Endymion Cross-Mac Benchmark Report",
            "",
            "- **Hardware Tier:** `\(profile.tier.rawValue)` (\(String(format: "%.1f GiB", profile.physicalMemoryGiB)) RAM · MLX cache cap \(profile.mlxCacheLimitMiB) MiB)",
            "- **Max Tokens:** \(maxTokens)",
            "- **16 GB Companion RAM Gate:** `< \(String(format: "%.0f", BenchmarkEntry.companion16GBBudgetMiB)) MiB` (11.0 GiB)",
            "",
            "| Role | Model | Runs | Mean Load (s) | Prompt (tok/s) | Gen (tok/s) | Peak Metal (MiB) | 16 GB Budget |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            renderEntryRow(role: "Primary", entry: primary)
        ]

        if let comparison {
            lines.append(renderEntryRow(role: "Compare", entry: comparison))
        }

        if let delta {
            lines.append("")
            lines.append("## Comparison Delta (Compare - Primary)")
            lines.append("")
            lines.append("- **Load Time Delta:** \(formatSigned(delta.loadSecondsDelta, suffix: " s"))")
            lines.append("- **Prompt Throughput Delta:** \(formatSigned(delta.promptTokensPerSecondDelta, suffix: " tok/s"))")
            lines.append(
                "- **Generation Throughput Delta:** \(formatSigned(delta.generationTokensPerSecondDelta, suffix: " tok/s")) (\(String(format: "%.2fx", delta.generationSpeedupFactor)))"
            )
            lines.append("- **Peak Metal Memory Delta:** \(formatSigned(delta.peakMemoryMiBDelta, suffix: " MiB"))")
        }

        return lines.joined(separator: "\n")
    }

    /// Encodes the benchmark report as sorted, pretty-printed ISO-8601 JSON.
    public func writeJSON(to url: URL) throws {
        let parent = url.deletingLastPathComponent()
        try FileManager.default.createDirectory(at: parent, withIntermediateDirectories: true)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
        encoder.dateEncodingStrategy = .iso8601
        let data = try encoder.encode(self)
        try data.write(to: url, options: .atomic)
    }

    private func renderEntryRow(role: String, entry: BenchmarkEntry) -> String {
        let budget = entry.within16GBCompanionBudget ? "PASS" : "FAIL"
        return "| \(role) | `\(entry.modelReference)` | \(entry.runs) | "
            + "\(String(format: "%.2f", entry.meanLoadSeconds)) | "
            + "\(String(format: "%.1f", entry.meanPromptTokensPerSecond)) | "
            + "\(String(format: "%.1f", entry.meanGenerationTokensPerSecond)) | "
            + "\(String(format: "%.1f", entry.peakMemoryMiB)) | "
            + "\(budget) |"
    }

    private func formatSigned(_ value: Double, suffix: String) -> String {
        let sign = value >= 0 ? "+" : ""
        return "\(sign)\(String(format: "%.2f", value))\(suffix)"
    }
}

/// Executes repeatable MLX load + decode throughput benchmarks with explicit Metal cache clearing
/// between runs and between compared models.
public enum BenchmarkRunner {
    public typealias SampleRunner = @Sendable (SmokeRunRequest, HardwareProfile, Int) async throws -> BenchmarkSample
    public typealias CacheClearer = @Sendable () -> Void

    /// Runs `SmokeGenerator.run` for `configuration.runs` iterations on the primary model
    /// and optional comparison model, clearing MLX Metal caches between models.
    public static func run(
        configuration: BenchmarkConfiguration,
        hardwareProfile: HardwareProfile = .detect(),
        onDownloadProgress: (@Sendable (Double) -> Void)? = nil,
        onProgress: (@Sendable (String) -> Void)? = nil
    ) async throws -> BenchmarkReport {
        try await run(
            configuration: configuration,
            hardwareProfile: hardwareProfile,
            onProgress: onProgress,
            clearCache: {
                Memory.clearCache()
                Memory.peakMemory = 0
            },
            sampleRunner: { request, profile, _ in
                let report = try await SmokeGenerator.run(
                    request: request,
                    hardwareProfile: profile,
                    onDownloadProgress: onDownloadProgress
                )
                return BenchmarkSample(smokeReport: report)
            }
        )
    }

    /// Headless-testable benchmark executor accepting custom sample and cache-clearing closures.
    public static func run(
        configuration: BenchmarkConfiguration,
        hardwareProfile: HardwareProfile = .detect(),
        onProgress: (@Sendable (String) -> Void)? = nil,
        clearCache: CacheClearer,
        sampleRunner: SampleRunner
    ) async throws -> BenchmarkReport {
        let primaryEntry = try await benchmarkModel(
            modelReference: configuration.primaryModelReference,
            configuration: configuration,
            hardwareProfile: hardwareProfile,
            onProgress: onProgress,
            clearCache: clearCache,
            sampleRunner: sampleRunner
        )

        var comparisonEntry: BenchmarkEntry? = nil
        if let compareRef = configuration.compareModelReference?
            .trimmingCharacters(in: .whitespacesAndNewlines),
           !compareRef.isEmpty
        {
            clearCache()
            onProgress?("Released MLX cache before comparison model '\(compareRef)'")
            comparisonEntry = try await benchmarkModel(
                modelReference: compareRef,
                configuration: configuration,
                hardwareProfile: hardwareProfile,
                onProgress: onProgress,
                clearCache: clearCache,
                sampleRunner: sampleRunner
            )
            clearCache()
        }

        return BenchmarkReport(
            prompt: configuration.prompt,
            maxTokens: configuration.maxTokens,
            primary: primaryEntry,
            comparison: comparisonEntry
        )
    }

    private static func benchmarkModel(
        modelReference: String,
        configuration: BenchmarkConfiguration,
        hardwareProfile: HardwareProfile,
        onProgress: (@Sendable (String) -> Void)?,
        clearCache: CacheClearer,
        sampleRunner: SampleRunner
    ) async throws -> BenchmarkEntry {
        let effectiveRuns = max(1, configuration.runs)
        let effectiveMaxTokens = max(1, configuration.maxTokens)
        let request = SmokeRunRequest(
            modelID: modelReference,
            prompt: configuration.prompt,
            maxTokens: effectiveMaxTokens,
            temperature: configuration.temperature,
            disableThinking: configuration.disableThinking
        )

        var samples: [BenchmarkSample] = []
        samples.reserveCapacity(effectiveRuns)

        defer {
            clearCache()
        }

        for runIndex in 1...effectiveRuns {
            try Task.checkCancellation()
            clearCache()
            onProgress?("[\(modelReference)] Run \(runIndex)/\(effectiveRuns)...")
            let sample = try await sampleRunner(request, hardwareProfile, runIndex)
            samples.append(sample)
            clearCache()
        }

        return BenchmarkEntry.aggregate(
            modelReference: modelReference,
            hardwareProfile: hardwareProfile,
            samples: samples
        )
    }
}
