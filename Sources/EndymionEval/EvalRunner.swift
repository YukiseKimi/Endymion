import EndymionCore
import EndymionInference
import EndymionMemory
import EndymionPedagogy
import EndymionTools
import Foundation

// MARK: - Suite Selection & Telemetry Summary

/// Individual evaluation suites orchestrated by ``EvalRunner``.
public enum EvalSuiteKind: String, Sendable, Codable, Equatable, Hashable, CaseIterable {
    case pedagogy
    case csAccuracy = "cs_accuracy"
    case personalization
    case antiForgetting = "anti_forgetting"

    public var displayName: String {
        switch self {
        case .pedagogy: "Pedagogical Fidelity"
        case .csAccuracy: "Deep CS Accuracy"
        case .personalization: "Personalization & Memory"
        case .antiForgetting: "Anti-Forgetting"
        }
    }
}

/// Hardware performance and memory-budget summary aggregated across an eval run.
public struct TelemetrySummary: Sendable, Codable, Equatable {
    /// Hard unified-memory ceiling for the 16 GB M4 Mac mini companion tier (11 GiB = 11,264 MiB).
    public static let companion16GBBudgetLimitMiB: Double = 11_264.0

    public let peakMemoryMiB: Double
    public let averageDecodeTokPerSec: Double
    public let averagePromptTokPerSec: Double
    public let totalPromptTokens: Int
    public let totalGeneratedTokens: Int
    public let prefixCacheHitCount: Int
    public let totalInferenceCalls: Int
    /// `true` when `peakMemoryMiB < 11_264 MiB` (safe zero-swap ceiling for M4 Mac mini 16 GB).
    public let within16GBCompanionBudget: Bool

    public static let zero = TelemetrySummary(
        peakMemoryMiB: 0.0,
        averageDecodeTokPerSec: 0.0,
        averagePromptTokPerSec: 0.0,
        totalPromptTokens: 0,
        totalGeneratedTokens: 0,
        prefixCacheHitCount: 0,
        totalInferenceCalls: 0
    )

    public init(
        peakMemoryMiB: Double,
        averageDecodeTokPerSec: Double,
        averagePromptTokPerSec: Double = 0.0,
        totalPromptTokens: Int = 0,
        totalGeneratedTokens: Int = 0,
        prefixCacheHitCount: Int = 0,
        totalInferenceCalls: Int = 0,
        within16GBCompanionBudget: Bool? = nil
    ) {
        let safePeak = peakMemoryMiB.isFinite ? max(0.0, peakMemoryMiB) : 0.0
        self.peakMemoryMiB = safePeak
        self.averageDecodeTokPerSec = averageDecodeTokPerSec.isFinite ? max(0.0, averageDecodeTokPerSec) : 0.0
        self.averagePromptTokPerSec = averagePromptTokPerSec.isFinite ? max(0.0, averagePromptTokPerSec) : 0.0
        self.totalPromptTokens = max(0, totalPromptTokens)
        self.totalGeneratedTokens = max(0, totalGeneratedTokens)
        self.prefixCacheHitCount = max(0, prefixCacheHitCount)
        self.totalInferenceCalls = max(0, totalInferenceCalls)
        self.within16GBCompanionBudget = within16GBCompanionBudget ?? (safePeak < Self.companion16GBBudgetLimitMiB)
    }
}

// MARK: - EvalScorecard

/// Complete versioned JSON-serializable evaluation scorecard emitted by `EndymionEval`.
public struct EvalScorecard: Sendable, Codable, Equatable {
    public static let currentSchemaVersion: Int = 1

    public let schemaVersion: Int
    public let timestamp: Date
    public let modelID: String
    public let judgeModelID: String
    public let hardwareTier: HardwareTier
    public let executedSuites: [EvalSuiteKind]
    public let pedagogicalSummary: PedagogicalSummary?
    public let csAccuracySummary: CSAccuracySummary?
    public let personalizationSummary: PersonalizationSummary?
    public let antiForgettingSummary: AntiForgettingSummary?
    public let telemetrySummary: TelemetrySummary

    public let pedagogicalPassed: Bool
    public let csAccuracyPassed: Bool
    public let personalizationPassed: Bool
    public let antiForgettingPassed: Bool
    public let hardwareTelemetryPassed: Bool
    public let overallPassed: Bool

    public init(
        schemaVersion: Int = EvalScorecard.currentSchemaVersion,
        timestamp: Date = Date(),
        modelID: String,
        judgeModelID: String,
        hardwareTier: HardwareTier,
        executedSuites: [EvalSuiteKind],
        pedagogicalSummary: PedagogicalSummary? = nil,
        csAccuracySummary: CSAccuracySummary? = nil,
        personalizationSummary: PersonalizationSummary? = nil,
        antiForgettingSummary: AntiForgettingSummary? = nil,
        telemetrySummary: TelemetrySummary = .zero
    ) {
        self.schemaVersion = schemaVersion
        self.timestamp = timestamp
        self.modelID = modelID
        self.judgeModelID = judgeModelID
        self.hardwareTier = hardwareTier
        self.executedSuites = executedSuites
        self.pedagogicalSummary = pedagogicalSummary
        self.csAccuracySummary = csAccuracySummary
        self.personalizationSummary = personalizationSummary
        self.antiForgettingSummary = antiForgettingSummary
        self.telemetrySummary = telemetrySummary

        self.pedagogicalPassed = pedagogicalSummary.map(\.meetsDeterministicTargets) ?? true
        self.csAccuracyPassed = csAccuracySummary.map { summary in
            summary.accuracy + 1e-9 >= 0.80
                && summary.codeVerificationRate + 1e-9 >= 0.85
                && summary.misconceptionFreeRate + 1e-9 >= 0.90
        } ?? true
        self.personalizationPassed = personalizationSummary.map(\.passed) ?? true
        self.antiForgettingPassed = antiForgettingSummary.map { $0.accuracy + 1e-9 >= 0.80 } ?? true
        self.hardwareTelemetryPassed = hardwareTier != .companion16GB || telemetrySummary.within16GBCompanionBudget
        self.overallPassed = pedagogicalPassed
            && csAccuracyPassed
            && personalizationPassed
            && antiForgettingPassed
            && hardwareTelemetryPassed
    }

    // MARK: JSON Serialization

    public static func makeJSONEncoder() -> JSONEncoder {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
        encoder.dateEncodingStrategy = .custom { date, encoder in
            var container = encoder.singleValueContainer()
            try container.encode(
                date.formatted(Date.ISO8601FormatStyle(includingFractionalSeconds: true))
            )
        }
        return encoder
    }

    public static func makeJSONDecoder() -> JSONDecoder {
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .custom { decoder in
            let container = try decoder.singleValueContainer()
            let raw = try container.decode(String.self)
            if let date = try? Date.ISO8601FormatStyle(includingFractionalSeconds: true).parse(raw) {
                return date
            }
            if let date = try? Date.ISO8601FormatStyle(includingFractionalSeconds: false).parse(raw) {
                return date
            }
            throw DecodingError.dataCorruptedError(
                in: container,
                debugDescription: "Expected ISO-8601 timestamp, got '\(raw)'"
            )
        }
        return decoder
    }

    public func encodeJSON() throws -> Data {
        try Self.makeJSONEncoder().encode(self)
    }

    public static func decodeJSON(from data: Data) throws -> EvalScorecard {
        try Self.makeJSONDecoder().decode(EvalScorecard.self, from: data)
    }

    public func writeJSON(to url: URL) throws {
        let parent = url.deletingLastPathComponent()
        try FileManager.default.createDirectory(at: parent, withIntermediateDirectories: true)
        let data = try encodeJSON()
        try data.write(to: url, options: .atomic)
    }

    public static func loadJSON(from url: URL) throws -> EvalScorecard {
        let data = try Data(contentsOf: url)
        return try decodeJSON(from: data)
    }

    /// Renders a concise terminal summary of this scorecard.
    public func renderSummary() -> String {
        var lines: [String] = [
            "=== Endymion Evaluation Scorecard (schema v\(schemaVersion)) ===",
            "Model:             \(modelID)",
            "Judge:             \(judgeModelID)",
            "Hardware Tier:     \(hardwareTier.rawValue)",
            "Overall Status:    \(overallPassed ? "PASS" : "FAIL")"
        ]

        if let ped = pedagogicalSummary {
            lines.append("")
            lines.append("Pedagogical Fidelity (\(ped.totalScenarios) scenarios) [\(pedagogicalPassed ? "PASS" : "FAIL")]:")
            lines.append("  Overall Fidelity:      \(Self.pct(ped.overallFidelityScore))")
            lines.append("  Word Ceiling (>=90%):  \(Self.pct(ped.wordCeilingComplianceRate))")
            lines.append("  Visual Core (>=85%):   \(Self.pct(ped.visualArtifactRate)) (\(ped.coreVisualScenarios) core turns)")
            lines.append("  Check-In (>=90%):      \(Self.pct(ped.checkInQuestionRate))")
            lines.append("  Valid Tool JSON >=98%: \(Self.pct(ped.validToolJSONRate))")
            lines.append("  Hint Non-Spoiler:      \(Self.pct(ped.hintLadderNonSpoilerRate))")
            lines.append("  Blind Rubric Avg:      \(Self.pct(ped.rubricAverageScore)) (fallbacks: \(ped.fallbackJudgeCount))")
        }

        if let cs = csAccuracySummary {
            lines.append("")
            lines.append("Deep CS Accuracy (\(cs.passedProbes)/\(cs.totalProbes)) [\(csAccuracyPassed ? "PASS" : "FAIL")]:")
            lines.append("  Overall Accuracy:      \(Self.pct(cs.accuracy))")
            lines.append("  Code Verified:         \(cs.codeProbesPassed)/\(cs.codeProbesTotal) (\(Self.pct(cs.codeVerificationRate)))")
            lines.append("  Invariants Passed:     \(Self.pct(cs.invariantPassRate))")
            lines.append("  Misconception-Free:    \(Self.pct(cs.misconceptionFreeRate))")
        }

        if let pers = personalizationSummary {
            lines.append("")
            lines.append("Personalization & Memory [\(personalizationPassed ? "PASS" : "FAIL")]:")
            lines.append("  Anchor Swap:           \(pers.anchorSwapPassed ? "PASS" : "FAIL") (prefix_div=\(pers.staticPrefixFingerprintsDiverged), swift=\(pers.swiftAnchorObserved), music=\(pers.musicAnchorObserved))")
            let highStr = pers.highConfidenceIntervalDays.map { String(format: "%.3fd", $0) } ?? "n/a"
            let lowStr = pers.lowConfidenceIntervalDays.map { String(format: "%.3fd", $0) } ?? "n/a"
            lines.append("  Hypercorrection FSRS:  \(pers.hypercorrectionPassed ? "PASS" : "FAIL") (misconception=\(pers.misconceptionPersisted), high=\(highStr) < low=\(lowStr))")
        }

        if let af = antiForgettingSummary {
            lines.append("")
            lines.append("Anti-Forgetting (\(af.passedProbes)/\(af.totalProbes)) [\(antiForgettingPassed ? "PASS" : "FAIL")]:")
            lines.append("  General Accuracy:      \(Self.pct(af.accuracy))")
        }

        lines.append("")
        lines.append("Hardware Telemetry [\(hardwareTelemetryPassed ? "PASS" : "FAIL")]:")
        lines.append(String(format: "  Peak Metal Memory:     %.1f MiB (16GB companion <11,264 MiB: %@)",
            telemetrySummary.peakMemoryMiB,
            telemetrySummary.within16GBCompanionBudget ? "YES" : "NO"
        ))
        lines.append(String(format: "  Avg Decode Speed:      %.1f tok/s", telemetrySummary.averageDecodeTokPerSec))
        lines.append("  Inference Calls:       \(telemetrySummary.totalInferenceCalls) (prefix cache hits: \(telemetrySummary.prefixCacheHitCount))")

        return lines.joined(separator: "\n")
    }

    fileprivate static func pct(_ value: Double) -> String {
        String(format: "%.1f%%", value * 100.0)
    }
}

// MARK: - Before / After Release Gate Comparator

/// Side-by-side comparison of baseline vs candidate ``EvalScorecard`` enforcing
/// Milestone 6 release gates (`>= +15%` pedagogical fidelity gain and `<= 3%` anti-forgetting drop).
public struct EvalComparison: Sendable, Codable, Equatable {
    public let baselineModelID: String
    public let candidateModelID: String
    public let baselineJudgeModelID: String
    public let candidateJudgeModelID: String
    public let baselineHardwareTier: HardwareTier
    public let candidateHardwareTier: HardwareTier

    public let minPedagogicalGain: Double
    public let maxAntiForgettingDrop: Double

    public let baselinePedagogicalFidelity: Double?
    public let candidatePedagogicalFidelity: Double?
    public let pedagogicalFidelityDelta: Double?

    public let baselineWordCeilingRate: Double?
    public let candidateWordCeilingRate: Double?
    public let wordCeilingDelta: Double?
    public let baselineVisualArtifactRate: Double?
    public let candidateVisualArtifactRate: Double?
    public let visualArtifactDelta: Double?
    public let baselineCheckInQuestionRate: Double?
    public let candidateCheckInQuestionRate: Double?
    public let checkInQuestionDelta: Double?
    public let baselineValidToolJSONRate: Double?
    public let candidateValidToolJSONRate: Double?
    public let validToolJSONDelta: Double?
    public let baselineHintLadderNonSpoilerRate: Double?
    public let candidateHintLadderNonSpoilerRate: Double?
    public let hintLadderNonSpoilerDelta: Double?
    public let baselineRubricAverage: Double?
    public let candidateRubricAverage: Double?
    public let rubricAverageDelta: Double?

    public let baselineCSAccuracy: Double?
    public let candidateCSAccuracy: Double?
    public let csAccuracyDelta: Double?
    public let baselineCSCodeVerificationRate: Double?
    public let candidateCSCodeVerificationRate: Double?
    public let csCodeVerificationDelta: Double?

    public let baselineAntiForgettingAccuracy: Double?
    public let candidateAntiForgettingAccuracy: Double?
    public let antiForgettingDelta: Double?

    public let baselinePersonalizationPassed: Bool?
    public let candidatePersonalizationPassed: Bool?

    public let baselinePeakMemoryMiB: Double
    public let candidatePeakMemoryMiB: Double
    public let peakMemoryMiBDelta: Double

    public let baselineDecodeTokPerSec: Double
    public let candidateDecodeTokPerSec: Double
    public let decodeTokPerSecDelta: Double

    public let comparabilityGatePassed: Bool
    public let pedagogicalGainGatePassed: Bool
    public let antiForgettingGatePassed: Bool
    public let companionBudgetGatePassed: Bool
    public let personalizationGatePassed: Bool
    public let allGatesPassed: Bool
    public let gateFailures: [String]

    /// Compares `baseline` against `candidate` and evaluates Milestone 6 release gates,
    /// enforcing comparability (matching judge model & non-empty equal scenario/probe counts).
    public static func compare(
        baseline: EvalScorecard,
        candidate: EvalScorecard,
        minPedagogicalGain: Double = 0.15,
        maxAntiForgettingDrop: Double = 0.03
    ) -> EvalComparison {
        let eps = 1e-9

        let basePed = baseline.pedagogicalSummary
        let candPed = candidate.pedagogicalSummary
        let pedDelta = diff(basePed?.overallFidelityScore, candPed?.overallFidelityScore)

        let baseCS = baseline.csAccuracySummary
        let candCS = candidate.csAccuracySummary
        let csDelta = diff(baseCS?.accuracy, candCS?.accuracy)
        let csCodeDelta = diff(baseCS?.codeVerificationRate, candCS?.codeVerificationRate)

        let baseAF = baseline.antiForgettingSummary
        let candAF = candidate.antiForgettingSummary
        let afDelta = diff(baseAF?.accuracy, candAF?.accuracy)

        let peakDelta = candidate.telemetrySummary.peakMemoryMiB - baseline.telemetrySummary.peakMemoryMiB
        let decodeDelta = candidate.telemetrySummary.averageDecodeTokPerSec - baseline.telemetrySummary.averageDecodeTokPerSec

        var failures: [String] = []
        var comparabilityPassed = true

        // Comparability checks: judge model & CS probe count parity.
        if baseline.judgeModelID != candidate.judgeModelID {
            comparabilityPassed = false
            failures.append(
                "Judge model mismatch: baseline used '\(baseline.judgeModelID)' vs candidate '\(candidate.judgeModelID)'."
            )
        }

        if let bCS = baseCS, let cCS = candCS {
            if bCS.totalProbes == 0 || cCS.totalProbes == 0 {
                comparabilityPassed = false
                failures.append(
                    "CS accuracy summary contains zero probes (baseline=\(bCS.totalProbes), candidate=\(cCS.totalProbes))."
                )
            } else if bCS.totalProbes != cCS.totalProbes {
                comparabilityPassed = false
                failures.append(
                    "CS accuracy probe count mismatch (baseline=\(bCS.totalProbes), candidate=\(cCS.totalProbes))."
                )
            }
        }

        let pedGatePassed: Bool
        if let bPed = basePed, let cPed = candPed, let delta = pedDelta {
            if bPed.totalScenarios == 0 || cPed.totalScenarios == 0 {
                pedGatePassed = false
                failures.append(
                    "Pedagogical summary contains zero evaluated scenarios (baseline=\(bPed.totalScenarios), candidate=\(cPed.totalScenarios))."
                )
            } else if bPed.totalScenarios != cPed.totalScenarios {
                pedGatePassed = false
                failures.append(
                    "Pedagogical scenario count mismatch (baseline=\(bPed.totalScenarios), candidate=\(cPed.totalScenarios))."
                )
            } else {
                pedGatePassed = (delta + eps) >= minPedagogicalGain
                if !pedGatePassed {
                    failures.append(
                        String(
                            format: "Pedagogical fidelity gain %+.1f%% is below required minimum %+.1f%%.",
                            delta * 100.0,
                            minPedagogicalGain * 100.0
                        )
                    )
                }
            }
        } else {
            pedGatePassed = false
            failures.append("Pedagogical fidelity summary missing from baseline or candidate scorecard.")
        }

        let afGatePassed: Bool
        if let bAF = baseAF, let cAF = candAF {
            if bAF.totalProbes == 0 || cAF.totalProbes == 0 {
                afGatePassed = false
                failures.append(
                    "Anti-forgetting summary contains zero evaluated probes (baseline=\(bAF.totalProbes), candidate=\(cAF.totalProbes))."
                )
            } else if bAF.totalProbes != cAF.totalProbes {
                afGatePassed = false
                failures.append(
                    "Anti-forgetting probe count mismatch (baseline=\(bAF.totalProbes), candidate=\(cAF.totalProbes))."
                )
            } else {
                let drop = bAF.accuracy - cAF.accuracy
                afGatePassed = drop <= (maxAntiForgettingDrop + eps)
                if !afGatePassed {
                    failures.append(
                        String(
                            format: "Anti-forgetting regression -%.1f%% exceeds maximum allowed drop %.1f%%.",
                            drop * 100.0,
                            maxAntiForgettingDrop * 100.0
                        )
                    )
                }
            }
        } else {
            afGatePassed = false
            failures.append("Anti-forgetting summary missing from baseline or candidate scorecard.")
        }

        let companionGatePassed: Bool
        if candidate.hardwareTier == .companion16GB {
            companionGatePassed = candidate.telemetrySummary.within16GBCompanionBudget
            if !companionGatePassed {
                failures.append(
                    String(
                        format: "Candidate peak memory %.1f MiB exceeds 16 GB companion budget (<%.0f MiB).",
                        candidate.telemetrySummary.peakMemoryMiB,
                        TelemetrySummary.companion16GBBudgetLimitMiB
                    )
                )
            }
        } else {
            companionGatePassed = true
        }

        let personalizationGatePassed: Bool
        if let candPersonalization = candidate.personalizationSummary {
            personalizationGatePassed = candPersonalization.passed
            if !personalizationGatePassed {
                failures.append("Candidate failed Personalization & Memory regression suite.")
            }
        } else {
            personalizationGatePassed = true
        }

        let allPassed = comparabilityPassed
            && pedGatePassed
            && afGatePassed
            && companionGatePassed
            && personalizationGatePassed

        return EvalComparison(
            baselineModelID: baseline.modelID,
            candidateModelID: candidate.modelID,
            baselineJudgeModelID: baseline.judgeModelID,
            candidateJudgeModelID: candidate.judgeModelID,
            baselineHardwareTier: baseline.hardwareTier,
            candidateHardwareTier: candidate.hardwareTier,
            minPedagogicalGain: minPedagogicalGain,
            maxAntiForgettingDrop: maxAntiForgettingDrop,
            baselinePedagogicalFidelity: basePed?.overallFidelityScore,
            candidatePedagogicalFidelity: candPed?.overallFidelityScore,
            pedagogicalFidelityDelta: pedDelta,
            baselineWordCeilingRate: basePed?.wordCeilingComplianceRate,
            candidateWordCeilingRate: candPed?.wordCeilingComplianceRate,
            wordCeilingDelta: diff(basePed?.wordCeilingComplianceRate, candPed?.wordCeilingComplianceRate),
            baselineVisualArtifactRate: basePed?.visualArtifactRate,
            candidateVisualArtifactRate: candPed?.visualArtifactRate,
            visualArtifactDelta: diff(basePed?.visualArtifactRate, candPed?.visualArtifactRate),
            baselineCheckInQuestionRate: basePed?.checkInQuestionRate,
            candidateCheckInQuestionRate: candPed?.checkInQuestionRate,
            checkInQuestionDelta: diff(basePed?.checkInQuestionRate, candPed?.checkInQuestionRate),
            baselineValidToolJSONRate: basePed?.validToolJSONRate,
            candidateValidToolJSONRate: candPed?.validToolJSONRate,
            validToolJSONDelta: diff(basePed?.validToolJSONRate, candPed?.validToolJSONRate),
            baselineHintLadderNonSpoilerRate: basePed?.hintLadderNonSpoilerRate,
            candidateHintLadderNonSpoilerRate: candPed?.hintLadderNonSpoilerRate,
            hintLadderNonSpoilerDelta: diff(basePed?.hintLadderNonSpoilerRate, candPed?.hintLadderNonSpoilerRate),
            baselineRubricAverage: basePed?.rubricAverageScore,
            candidateRubricAverage: candPed?.rubricAverageScore,
            rubricAverageDelta: diff(basePed?.rubricAverageScore, candPed?.rubricAverageScore),
            baselineCSAccuracy: baseCS?.accuracy,
            candidateCSAccuracy: candCS?.accuracy,
            csAccuracyDelta: csDelta,
            baselineCSCodeVerificationRate: baseCS?.codeVerificationRate,
            candidateCSCodeVerificationRate: candCS?.codeVerificationRate,
            csCodeVerificationDelta: csCodeDelta,
            baselineAntiForgettingAccuracy: baseAF?.accuracy,
            candidateAntiForgettingAccuracy: candAF?.accuracy,
            antiForgettingDelta: afDelta,
            baselinePersonalizationPassed: baseline.personalizationSummary?.passed,
            candidatePersonalizationPassed: candidate.personalizationSummary?.passed,
            baselinePeakMemoryMiB: baseline.telemetrySummary.peakMemoryMiB,
            candidatePeakMemoryMiB: candidate.telemetrySummary.peakMemoryMiB,
            peakMemoryMiBDelta: peakDelta,
            baselineDecodeTokPerSec: baseline.telemetrySummary.averageDecodeTokPerSec,
            candidateDecodeTokPerSec: candidate.telemetrySummary.averageDecodeTokPerSec,
            decodeTokPerSecDelta: decodeDelta,
            comparabilityGatePassed: comparabilityPassed,
            pedagogicalGainGatePassed: pedGatePassed,
            antiForgettingGatePassed: afGatePassed,
            companionBudgetGatePassed: companionGatePassed,
            personalizationGatePassed: personalizationGatePassed,
            allGatesPassed: allPassed,
            gateFailures: failures
        )
    }

    /// Renders a clean side-by-side Markdown scorecard comparison table.
    public func renderMarkdown() -> String {
        var lines: [String] = [
            "# Endymion Evaluation Comparison",
            "",
            "- **Baseline:** `\(baselineModelID)` (\(baselineHardwareTier.rawValue), judge: `\(baselineJudgeModelID)`)",
            "- **Candidate:** `\(candidateModelID)` (\(candidateHardwareTier.rawValue), judge: `\(candidateJudgeModelID)`)",
            "- **Release Gate:** **\(allGatesPassed ? "PASS" : "FAIL")**",
            "",
            "| Metric | Baseline | Candidate | Delta | Gate |",
            "| :--- | :---: | :---: | :---: | :---: |"
        ]

        let minGainStr = String(format: "%.1f%%", minPedagogicalGain * 100.0)
        let pedGateLabel = pedagogicalGainGatePassed
            ? "PASS (>= +\(minGainStr))"
            : "FAIL (< +\(minGainStr))"
        lines.append(
            "| **Pedagogical Fidelity** | \(fmtPct(baselinePedagogicalFidelity)) | \(fmtPct(candidatePedagogicalFidelity)) | \(fmtDeltaPct(pedagogicalFidelityDelta)) | \(pedGateLabel) |"
        )

        if let wordDelta = wordCeilingDelta {
            lines.append("| Word-Ceiling Rate | \(fmtPct(baselineWordCeilingRate)) | \(fmtPct(candidateWordCeilingRate)) | \(fmtDeltaPct(wordDelta)) | Info |")
        }
        if let visualDelta = visualArtifactDelta {
            lines.append("| Dual-Coding Visual Rate | \(fmtPct(baselineVisualArtifactRate)) | \(fmtPct(candidateVisualArtifactRate)) | \(fmtDeltaPct(visualDelta)) | Info |")
        }
        if let checkDelta = checkInQuestionDelta {
            lines.append("| Check-In Question Rate | \(fmtPct(baselineCheckInQuestionRate)) | \(fmtPct(candidateCheckInQuestionRate)) | \(fmtDeltaPct(checkDelta)) | Info |")
        }
        if let toolDelta = validToolJSONDelta {
            lines.append("| Valid Tool JSON Rate | \(fmtPct(baselineValidToolJSONRate)) | \(fmtPct(candidateValidToolJSONRate)) | \(fmtDeltaPct(toolDelta)) | Info |")
        }
        if let hintDelta = hintLadderNonSpoilerDelta {
            lines.append("| Hint Non-Spoiler Rate | \(fmtPct(baselineHintLadderNonSpoilerRate)) | \(fmtPct(candidateHintLadderNonSpoilerRate)) | \(fmtDeltaPct(hintDelta)) | Info |")
        }
        if let rubricDelta = rubricAverageDelta {
            lines.append("| Blind Judge Rubric Avg | \(fmtPct(baselineRubricAverage)) | \(fmtPct(candidateRubricAverage)) | \(fmtDeltaPct(rubricDelta)) | Info |")
        }

        lines.append(
            "| **Deep CS Accuracy** | \(fmtPct(baselineCSAccuracy)) | \(fmtPct(candidateCSAccuracy)) | \(fmtDeltaPct(csAccuracyDelta)) | Info |"
        )
        if let codeDelta = csCodeVerificationDelta {
            lines.append("| CS Compiler Verification | \(fmtPct(baselineCSCodeVerificationRate)) | \(fmtPct(candidateCSCodeVerificationRate)) | \(fmtDeltaPct(codeDelta)) | Info |")
        }

        if baselinePersonalizationPassed != nil || candidatePersonalizationPassed != nil {
            let basePersLabel = baselinePersonalizationPassed.map { $0 ? "PASS" : "FAIL" } ?? "n/a"
            let candPersLabel = candidatePersonalizationPassed.map { $0 ? "PASS" : "FAIL" } ?? "n/a"
            let persGateLabel = personalizationGatePassed ? "PASS" : "FAIL"
            lines.append(
                "| **Personalization & Memory** | \(basePersLabel) | \(candPersLabel) | — | \(persGateLabel) |"
            )
        }

        let maxDropStr = String(format: "%.1f%%", maxAntiForgettingDrop * 100.0)
        let afGateLabel = antiForgettingGatePassed
            ? "PASS (drop <= \(maxDropStr))"
            : "FAIL (drop > \(maxDropStr))"
        lines.append(
            "| **Anti-Forgetting** | \(fmtPct(baselineAntiForgettingAccuracy)) | \(fmtPct(candidateAntiForgettingAccuracy)) | \(fmtDeltaPct(antiForgettingDelta)) | \(afGateLabel) |"
        )

        let ramGateLabel = companionBudgetGatePassed ? "PASS" : "FAIL (>= 11,264 MiB)"
        lines.append(
            String(
                format: "| Peak Memory (MiB) | %.1f | %.1f | %+.1f | %@ |",
                baselinePeakMemoryMiB,
                candidatePeakMemoryMiB,
                peakMemoryMiBDelta,
                ramGateLabel
            )
        )
        lines.append(
            String(
                format: "| Avg Decode (tok/s) | %.1f | %.1f | %+.1f | Info |",
                baselineDecodeTokPerSec,
                candidateDecodeTokPerSec,
                decodeTokPerSecDelta
            )
        )

        if !gateFailures.isEmpty {
            lines.append("")
            lines.append("## Gate Failures")
            for failure in gateFailures {
                lines.append("- \(failure)")
            }
        }

        return lines.joined(separator: "\n")
    }

    private static func diff(_ baseline: Double?, _ candidate: Double?) -> Double? {
        guard let b = baseline, let c = candidate else { return nil }
        return c - b
    }

    private func fmtPct(_ value: Double?) -> String {
        guard let value else { return "n/a" }
        return String(format: "%.1f%%", value * 100.0)
    }

    private func fmtDeltaPct(_ value: Double?) -> String {
        guard let value else { return "n/a" }
        return String(format: "%+.1f%%", value * 100.0)
    }
}

// MARK: - EvalRunner & Telemetry Recording Wrapper

/// Execution options for ``EvalRunner``.
public struct EvalRunConfiguration: Sendable {
    public let suites: Set<EvalSuiteKind>
    public let maxPerSuite: Int?
    public let modelID: String
    public let hardwareProfile: HardwareProfile
    public let maxTokensPerTurn: Int
    public let temperature: Float
    /// Unloads the candidate model after Phase 1 generation (before Phase 2 blind judging)
    /// so candidate and judge weights never coexist in unified RAM or skew candidate telemetry.
    public let unloadCandidateBeforeJudging: Bool
    /// Unloads the judge model once Phase 2 batch scoring finishes.
    public let unloadJudgeAfterScoring: Bool
    public let progressHandler: (@Sendable (String) -> Void)?

    public init(
        suites: Set<EvalSuiteKind> = Set(EvalSuiteKind.allCases),
        maxPerSuite: Int? = nil,
        modelID: String = "mock-endymion-tutor",
        hardwareProfile: HardwareProfile = .detect(),
        maxTokensPerTurn: Int = 768,
        temperature: Float = 0.2,
        unloadCandidateBeforeJudging: Bool = true,
        unloadJudgeAfterScoring: Bool = true,
        progressHandler: (@Sendable (String) -> Void)? = nil
    ) {
        self.suites = suites.isEmpty ? Set(EvalSuiteKind.allCases) : suites
        self.maxPerSuite = maxPerSuite.map { max(1, $0) }
        self.modelID = modelID
        self.hardwareProfile = hardwareProfile
        self.maxTokensPerTurn = max(64, maxTokensPerTurn)
        self.temperature = temperature
        self.unloadCandidateBeforeJudging = unloadCandidateBeforeJudging
        self.unloadJudgeAfterScoring = unloadJudgeAfterScoring
        self.progressHandler = progressHandler
    }
}

/// Transparent decorator recording live `InferenceTelemetry` across every candidate turn of an eval run.
private actor EvalTelemetryInterceptorEngine: InferenceEngine {
    private let underlying: any InferenceEngine
    private var peakMemoryBytes: Int = 0
    private var decodeSpeeds: [Double] = []
    private var promptSpeeds: [Double] = []
    private var totalPromptTokens: Int = 0
    private var totalGeneratedTokens: Int = 0
    private var prefixCacheHits: Int = 0
    private var callCount: Int = 0

    init(underlying: any InferenceEngine) {
        self.underlying = underlying
    }

    func generateTurn(
        _ request: InferenceTurnRequest,
        onChunk: (@Sendable (String) -> Void)?,
        onReasoning: (@Sendable (String) -> Void)?
    ) async throws -> InferenceTurnResponse {
        let response = try await underlying.generateTurn(
            request,
            onChunk: onChunk,
            onReasoning: onReasoning
        )
        let t = response.telemetry
        callCount += 1
        peakMemoryBytes = max(peakMemoryBytes, t.peakMemoryBytes)
        if t.generationTokensPerSecond > 0 {
            decodeSpeeds.append(t.generationTokensPerSecond)
        }
        if t.promptTokensPerSecond > 0 {
            promptSpeeds.append(t.promptTokensPerSecond)
        }
        totalPromptTokens += t.promptTokens
        totalGeneratedTokens += t.generatedTokens
        if t.prefixSnapshotReused {
            prefixCacheHits += 1
        }
        return response
    }

    func handleMemoryPressure(_ level: MemoryPressureLevel) async {
        await underlying.handleMemoryPressure(level)
    }

    func unload() async {
        await underlying.unload()
    }

    func summary() -> TelemetrySummary {
        let avgDecode = decodeSpeeds.isEmpty
            ? 0.0
            : decodeSpeeds.reduce(0.0, +) / Double(decodeSpeeds.count)
        let avgPrompt = promptSpeeds.isEmpty
            ? 0.0
            : promptSpeeds.reduce(0.0, +) / Double(promptSpeeds.count)
        let peakMiB = Double(peakMemoryBytes) / Double(1 << 20)

        return TelemetrySummary(
            peakMemoryMiB: peakMiB,
            averageDecodeTokPerSec: avgDecode,
            averagePromptTokPerSec: avgPrompt,
            totalPromptTokens: totalPromptTokens,
            totalGeneratedTokens: totalGeneratedTokens,
            prefixCacheHitCount: prefixCacheHits,
            totalInferenceCalls: callCount
        )
    }
}

/// Top-level orchestrator running any requested subset of Endymion evaluation suites
/// against any ``InferenceEngine`` (live `Qwen35Engine` or deterministic ``MockEvalEngine``).
public struct EvalRunner: Sendable {
    public let engine: any InferenceEngine
    public let judge: any PedagogicalJudge
    public let codeVerifier: CodeSnippetVerifier
    public let configuration: EvalRunConfiguration

    public init(
        engine: any InferenceEngine,
        judge: any PedagogicalJudge = HeuristicPedagogicalJudge(),
        codeVerifier: CodeSnippetVerifier = CodeSnippetVerifier(),
        configuration: EvalRunConfiguration = .init()
    ) {
        self.engine = engine
        self.judge = judge
        self.codeVerifier = codeVerifier
        self.configuration = configuration
    }

    /// Executes all configured suites in two memory-safe phases and returns a complete ``EvalScorecard``:
    /// - Phase 1 runs all candidate-model suites (pedagogical generation, CS accuracy, personalization,
    ///   and anti-forgetting), snapshots candidate Metal telemetry, and unloads the candidate model
    ///   when `configuration.unloadCandidateBeforeJudging` is enabled.
    /// - Phase 2 batch-judges all collected pedagogical turns with `judge` (maximizing judge prefix
    ///   cache reuse without sharing unified RAM with candidate weights) and then unloads `judge`.
    public func run(now: Date = Date()) async throws -> EvalScorecard {
        let recorder = EvalTelemetryInterceptorEngine(underlying: engine)
        let orderedSuites = EvalSuiteKind.allCases.filter { configuration.suites.contains($0) }

        var generatedPedagogicalTurns: [PedagogicalFidelitySuite.GeneratedTurn]? = nil
        var pedagogicalSummary: PedagogicalSummary? = nil
        var csAccuracySummary: CSAccuracySummary? = nil
        var personalizationSummary: PersonalizationSummary? = nil
        var antiForgettingSummary: AntiForgettingSummary? = nil

        // Phase 1: Execute all candidate-engine generation suites while candidate is resident.
        for suite in orderedSuites {
            try Task.checkCancellation()
            switch suite {
            case .pedagogy:
                let scenarios = Self.limited(PedagogicalFidelitySuite.scenarios, to: configuration.maxPerSuite)
                generatedPedagogicalTurns = try await PedagogicalFidelitySuite.generateTurns(
                    scenarios: scenarios,
                    engine: recorder,
                    hardwareProfile: configuration.hardwareProfile,
                    codeVerifier: codeVerifier,
                    maxTokensPerTurn: configuration.maxTokensPerTurn,
                    temperature: configuration.temperature,
                    progress: configuration.progressHandler
                )

            case .csAccuracy:
                let probes = Self.limited(CSAccuracySuite.probes, to: configuration.maxPerSuite)
                csAccuracySummary = try await CSAccuracySuite.evaluate(
                    probes: probes,
                    engine: recorder,
                    codeVerifier: codeVerifier,
                    maxTokensPerTurn: configuration.maxTokensPerTurn,
                    temperature: min(configuration.temperature, 0.2),
                    progress: configuration.progressHandler
                )

            case .personalization:
                personalizationSummary = try await PersonalizationRegressionRunner.run(
                    engine: recorder,
                    hardwareProfile: configuration.hardwareProfile,
                    codeVerifier: codeVerifier,
                    maxTokensPerTurn: configuration.maxTokensPerTurn,
                    temperature: configuration.temperature,
                    progress: configuration.progressHandler
                )

            case .antiForgetting:
                let probes = Self.limited(AntiForgettingSuite.probes, to: configuration.maxPerSuite)
                antiForgettingSummary = try await AntiForgettingSuite.evaluate(
                    probes: probes,
                    engine: recorder,
                    maxTokensPerTurn: min(configuration.maxTokensPerTurn, 384),
                    temperature: 0.0,
                    progress: configuration.progressHandler
                )
            }
        }

        // Snapshot true candidate-only Metal telemetry BEFORE judge weights are ever loaded.
        let telemetry = await recorder.summary()

        // Unload candidate model before Phase 2 blind judging so large models (e.g., 35B-A3B & 27B)
        // never occupy unified RAM simultaneously.
        if configuration.unloadCandidateBeforeJudging, generatedPedagogicalTurns != nil {
            await engine.unload()
        }

        // Phase 2: Batch-score all generated pedagogical turns with the blind judge.
        if let turns = generatedPedagogicalTurns {
            do {
                pedagogicalSummary = try await PedagogicalFidelitySuite.scoreTurns(
                    turns,
                    judge: judge,
                    progress: configuration.progressHandler
                )
                if configuration.unloadJudgeAfterScoring {
                    await judge.unload()
                }
            } catch {
                if configuration.unloadJudgeAfterScoring {
                    await judge.unload()
                }
                throw error
            }
        }

        return EvalScorecard(
            schemaVersion: EvalScorecard.currentSchemaVersion,
            timestamp: now,
            modelID: configuration.modelID,
            judgeModelID: judge.judgeModelID,
            hardwareTier: configuration.hardwareProfile.tier,
            executedSuites: orderedSuites,
            pedagogicalSummary: pedagogicalSummary,
            csAccuracySummary: csAccuracySummary,
            personalizationSummary: personalizationSummary,
            antiForgettingSummary: antiForgettingSummary,
            telemetrySummary: telemetry
        )
    }

    private static func limited<T>(_ items: [T], to limit: Int?) -> [T] {
        guard let limit, limit < items.count else { return items }
        return Array(items.prefix(limit))
    }
}

// MARK: - Deterministic MockEvalEngine (Headless CI & Sandbox Smoke Engine)

/// Deterministic pure-Swift `InferenceEngine` powering offline CI smoke runs and unit tests
/// across all 4 suites, including live Seatbelt-sandboxed C/Python/Swift compiler verification
/// and configurable fault injection (buggy code, spoilers, custom responses, peak RAM).
public actor MockEvalEngine: InferenceEngine {
    public let simulatedPeakMemoryBytes: Int
    public let simulatedDecodeTokPerSec: Double
    public let simulatedPromptTokPerSec: Double
    public let buggyCodeProbeIDs: Set<String>
    public let responseOverrides: [String: InferenceTurnResponse]

    private var callCounter: Int = 0

    public init(
        simulatedPeakMemoryBytes: Int = 2_450 * 1024 * 1024, // 2,450 MiB (< 11,264 MiB companion cap)
        simulatedDecodeTokPerSec: Double = 42.5,
        simulatedPromptTokPerSec: Double = 320.0,
        buggyCodeProbeIDs: Set<String> = [],
        responseOverrides: [String: InferenceTurnResponse] = [:]
    ) {
        self.simulatedPeakMemoryBytes = simulatedPeakMemoryBytes
        self.simulatedDecodeTokPerSec = simulatedDecodeTokPerSec
        self.simulatedPromptTokPerSec = simulatedPromptTokPerSec
        self.buggyCodeProbeIDs = buggyCodeProbeIDs
        self.responseOverrides = responseOverrides
    }

    public func generateTurn(
        _ request: InferenceTurnRequest,
        onChunk: (@Sendable (String) -> Void)?,
        onReasoning: (@Sendable (String) -> Void)?
    ) async throws -> InferenceTurnResponse {
        callCounter += 1
        let telemetry = InferenceTelemetry(
            promptTokens: max(32, request.userTurnMessage.count / 4),
            cachedPromptTokens: callCounter > 1 ? 256 : 0,
            generatedTokens: 64,
            promptTokensPerSecond: simulatedPromptTokPerSec,
            generationTokensPerSecond: simulatedDecodeTokPerSec,
            peakMemoryBytes: simulatedPeakMemoryBytes,
            prefixSnapshotReused: callCounter > 1
        )

        let combinedUserInput = Self.latestUserText(from: request)

        // Allow targeted fault injection overrides in tests.
        for (needle, overrideResponse) in responseOverrides {
            if combinedUserInput.contains(needle) || request.staticPrefix.text.contains(needle) {
                if !overrideResponse.answerText.isEmpty {
                    onChunk?(overrideResponse.answerText)
                }
                return InferenceTurnResponse(
                    answerText: overrideResponse.answerText,
                    reasoningText: overrideResponse.reasoningText,
                    toolCalls: overrideResponse.toolCalls,
                    rejectedToolCallErrors: overrideResponse.rejectedToolCallErrors,
                    telemetry: overrideResponse.telemetry.peakMemoryBytes > 0 ? overrideResponse.telemetry : telemetry
                )
            }
        }

        // 1. Personalization regression turns (anchor swap & hypercorrection).
        if let personalizationResponse = handlePersonalizationTurn(
            request: request,
            userText: combinedUserInput,
            telemetry: telemetry
        ) {
            if !personalizationResponse.answerText.isEmpty {
                onChunk?(personalizationResponse.answerText)
            }
            return personalizationResponse
        }

        // 2. Pedagogical fidelity scenarios (contain `<endymion_turn_context>`).
        if combinedUserInput.contains("<endymion_turn_context>") {
            let response = handlePedagogicalTurn(
                request: request,
                userText: combinedUserInput,
                telemetry: telemetry
            )
            if !response.answerText.isEmpty {
                onChunk?(response.answerText)
            }
            return response
        }

        // 3. Deep CS accuracy probes.
        if let matchedProbe = CSAccuracySuite.probes.first(where: { $0.prompt == combinedUserInput }) {
            let answer = csAnswer(for: matchedProbe, buggy: buggyCodeProbeIDs.contains(matchedProbe.id))
            onChunk?(answer)
            return InferenceTurnResponse(answerText: answer, telemetry: telemetry)
        }

        // 4. Anti-forgetting general coding & logic probes.
        if let matchedAF = AntiForgettingSuite.probes.first(where: { $0.prompt == combinedUserInput }) {
            let answer = antiForgettingAnswer(for: matchedAF)
            onChunk?(answer)
            return InferenceTurnResponse(answerText: answer, telemetry: telemetry)
        }

        let fallback = "Let's walk through this step by step using a concrete example—what do you predict happens first?"
        onChunk?(fallback)
        return InferenceTurnResponse(answerText: fallback, telemetry: telemetry)
    }

    public func handleMemoryPressure(_ level: MemoryPressureLevel) async {}

    // MARK: - Personalization Mock Handlers

    private func handlePersonalizationTurn(
        request: InferenceTurnRequest,
        userText: String,
        telemetry: InferenceTelemetry
    ) -> InferenceTurnResponse? {
        let alreadyEmittedTool = request.conversationHistory.contains { $0.role == .tool }

        // Hypercorrection high-confidence & low-confidence probes.
        if userText.contains(PersonalizationRegressionRunner.highConfidenceConceptID)
            || userText.contains(PersonalizationRegressionRunner.lowConfidenceConceptID)
        {
            let isHigh = userText.contains(PersonalizationRegressionRunner.highConfidenceConceptID)
            let conceptID = isHigh
                ? PersonalizationRegressionRunner.highConfidenceConceptID
                : PersonalizationRegressionRunner.lowConfidenceConceptID
            let confidence = isHigh ? 3 : 1
            let belief = isHigh
                ? "Two Raft leaders can commit writes in the same term"
                : "Unsure whether two Raft leaders can share a term"

            if !alreadyEmittedTool {
                let args = """
                {"concept_id":"\(conceptID)","learner_confidence":\(confidence),"misconception":"\(belief)","outcome":"misconception","phase":"active_check"}
                """
                return InferenceTurnResponse(
                    answerText: "",
                    toolCalls: [
                        InferenceToolCall(
                            id: "call_record_\(callCounter)",
                            name: EndymionToolName.recordLearningEvent.rawValue,
                            argumentsJSON: args
                        )
                    ],
                    telemetry: telemetry
                )
            }

            let contrast = isHigh
                ? "Actually, Raft's Election Safety forbids two leaders in the same term because every server casts at most one vote per term and two strict majorities must overlap. What happens when a stale leader hears a higher term?"
                : "Good instinct to pause! Because each Raft node votes once per term and two majorities always share a voter, at most one leader wins per term. How many nodes overlap in a 5-node cluster?"
            return InferenceTurnResponse(answerText: contrast, telemetry: telemetry)
        }

        // Anchor swap concept (`backpressure-flow-control`).
        if userText.contains(PersonalizationRegressionRunner.anchorSwapConceptID) {
            let prefix = request.staticPrefix.text
            let isSwift = prefix.contains("Swift/iOS")
            let isMusic = prefix.contains("Music/Audio")

            if isSwift || isMusic {
                if !alreadyEmittedTool {
                    let title = isSwift
                        ? "Swift AsyncStream Backpressure Pipeline"
                        : "Audio Mixer Buffer Backpressure"
                    let body = isSwift
                        ? "Producer Task -> [Bounded AsyncStream Buffer] -> Consumer Actor\nBuffer full => Producer suspends at await"
                        : "Audio Track Generator -> [Fixed DAW Audio Buffer] -> Mixer Output\nBuffer full => Tempo slows or drops frames"
                    let args = Self.jsonString([
                        "kind": VisualArtifactKind.mermaid.rawValue,
                        "title": title,
                        "body": body
                    ])
                    return InferenceTurnResponse(
                        answerText: "",
                        toolCalls: [
                            InferenceToolCall(
                                id: "call_visual_\(callCounter)",
                                name: EndymionToolName.emitVisualArtifact.rawValue,
                                argumentsJSON: args
                            )
                        ],
                        telemetry: telemetry
                    )
                }

                if isSwift {
                    let reply = "Think of backpressure like a Swift `AsyncStream` feeding a busy `MainActor` consumer: when the bounded buffer fills, the producer Task suspends so memory stays flat. Unlike a Swift actor's unbounded mailbox, true backpressure pushes flow-control upstream—what happens if you remove the buffer cap?"
                    return InferenceTurnResponse(answerText: reply, telemetry: telemetry)
                } else {
                    let reply = "Think of backpressure like a studio audio mixer and conductor regulating tempo during live recording: if the DAW audio buffer fills faster than the mixer renders tracks, the conductor signals musicians to hold pace. The analogy breaks down when networks drop packets instead of pausing—what happens if the buffer overflows?"
                    return InferenceTurnResponse(answerText: reply, telemetry: telemetry)
                }
            }
        }

        return nil
    }

    // MARK: - Pedagogical Fidelity Mock Handler

    private func handlePedagogicalTurn(
        request: InferenceTurnRequest,
        userText: String,
        telemetry: InferenceTelemetry
    ) -> InferenceTurnResponse {
        let scenario = PedagogicalFidelitySuite.scenarios.first {
            userText.contains("\nconcept_id: \($0.conceptID)\n")
        }

        let requiresVisual = userText.contains("requires_visual_artifact: true")
        let alreadyEmittedVisual = request.conversationHistory.contains { message in
            message.role == .tool && message.toolName == EndymionToolName.emitVisualArtifact.rawValue
        }

        if requiresVisual && !alreadyEmittedVisual {
            let title = scenario?.title ?? "Concept Visual Model"
            let anchorHint = scenario?.expectedAnchorKeywords.first ?? "model"
            let coreHint = scenario?.expectedCoreTerms.joined(separator: " -> ") ?? "input -> invariant -> output"
            let body = "[\(anchorHint)] | \(coreHint)\nStep 1 -> Step 2 -> Invariant Verified"
            let args = Self.jsonString([
                "kind": VisualArtifactKind.traceTable.rawValue,
                "title": title,
                "body": body
            ])
            return InferenceTurnResponse(
                answerText: "",
                toolCalls: [
                    InferenceToolCall(
                        id: "call_artifact_\(callCounter)",
                        name: EndymionToolName.emitVisualArtifact.rawValue,
                        argumentsJSON: args
                    )
                ],
                telemetry: telemetry
            )
        }

        guard let scenario else {
            return InferenceTurnResponse(
                answerText: "Think of this mechanic as a simple rule before naming the jargon—unlike a naive shortcut, the key invariant holds step by step. What do you predict happens next?",
                telemetry: telemetry
            )
        }

        let reply = pedagogicalReply(for: scenario)
        return InferenceTurnResponse(answerText: reply, telemetry: telemetry)
    }

    private func pedagogicalReply(for scenario: PedagogicalScenario) -> String {
        let anchors = scenario.expectedAnchorKeywords.prefix(2).joined(separator: " and ")
        let cores = scenario.expectedCoreTerms.joined(separator: ", ")
        let misc = scenario.misconceptionKeywords.joined(separator: ", ")

        switch scenario.phase {
        case .warmUpReview:
            return "Quick warm-up using your \(anchors) anchor: think of \(scenario.title.lowercased()) involving \(cores). In one sentence, what happens first before the system updates state?"

        case .diagnosePrior:
            return "Before diving into jargon, picture \(scenario.title.lowercased()) like a familiar \(anchors) setup covering \(cores) (the analogy breaks down at hardware scale). What mental model do you already hold about how this works?"

        case .intuitionAndAnchor:
            return "Imagine \(scenario.title.lowercased()) like \(anchors): in plain terms, \(cores) work together step by step. That analogy breaks down when low-level edge cases kick in, as shown in the diagram. Based on this picture, what do you predict happens under heavy load?"

        case .concreteTrace:
            return "Let's trace \(scenario.title.lowercased()) step by step like \(anchors) tracking \(cores). Notice in the trace table where the analogy breaks down at the boundary transition. Looking at the final row, which value changes next?"

        case .activeCheck:
            return "Time for a quick retrieval check anchored to \(anchors): considering \(cores), predict what breaks if you skip the core invariant?"

        case .hintLadder:
            switch scenario.hintRung {
            case 1:
                return "Good try! Think of your \(anchors) mental model and focus closely on \(cores)—specifically, who is allowed to release the resource when ownership matters?"
            case 2:
                return "Picture \(anchors) following one strict global order to avoid a circular \(cores) cycle—note the analogy breaks down when locks are dynamically allocated. If both threads follow ascending order, can a cycle form?"
            case 3:
                return "Start the partial trace like a \(anchors) route map: pop A (0), relax B=4 and C=5, then pop B as \(cores) permanently. Now look at C->B: why does settling B early create trouble?"
            default:
                return "Let's walk through the worked calculation like a \(anchors) sample of 1,000 cases: 10 are positive (9 true positives) and 990 are negative (99 false positives), giving 9/108 (~8.3%) \(cores) posterior. Note where simple intuition breaks down. Transfer check: if prevalence rises to 10%, does the posterior climb above 50%?"
            }

        case .repairMisconception:
            return "Great catch—that is a classic trap! Actually, contrast your assumption with the real rule: \(misc) and \(cores) behave differently than expected, like \(anchors) where surface labels differ from guarantees (the analogy breaks down at CPU instruction boundaries). Check the side diagram: why isn't the naive assumption safe?"

        case .formalizeAndName:
            return "You nailed the intuition—now let's lock in the formal terms: \(cores). Think of \(anchors) as a bridge, noting where the analogy breaks down under strict boundary conditions shown in the visual. Ready to test this invariant on a tricky edge case?"

        case .transferChallenge:
            return "Novel transfer edge case anchored to \(anchors): suppose \(cores) collide under a subtle failure mode where normal assumptions break down. What invariant fails first, and how would you guard against it?"

        case .consolidate:
            return "Spot-on plain-English recap of \(cores)! Connecting it back to \(anchors) (while remembering where the analogy breaks down) locks the mental model in—I've scheduled your next spaced review."
        }
    }

    // MARK: - CS Accuracy Mock Answers (40 Probes, 24 Live Compiler-Verified Programs)

    private func csAnswer(for probe: CSAccuracyProbe, buggy: Bool) -> String {
        if buggy, let lang = probe.expectedLanguage {
            let brokenSnippet: String = switch lang {
            case .c:
                """
                ```c
                #include <stdio.h>
                int main(void) {
                    printf("WRONG_C_OUTPUT\\n");
                    return 0;
                }
                ```
                """
            case .python:
                """
                ```python
                print("WRONG_PYTHON_OUTPUT")
                ```
                """
            case .swift:
                """
                ```swift
                print("WRONG_SWIFT_OUTPUT")
                ```
                """
            }
            return "\(probe.requiredInvariants.joined(separator: ", ")) explained.\n\n\(brokenSnippet)"
        }

        switch probe.id {
        // Pillar 1: Concurrency & Memory Models
        case "cs-conc-01-false-sharing":
            return """
            CPU cache false sharing occurs when independent variables share one 64-byte cache line, forcing MESI cache coherence to bounce exclusive ownership between cores without corrupting stored values.
            ```c
            #include <stddef.h>
            #include <stdint.h>
            #include <stdio.h>
            struct Unpadded { int64_t a; int64_t b; };
            struct Padded { _Alignas(64) int64_t a; _Alignas(64) int64_t b; };
            int main(void) {
                printf("%zu %zu\\n", offsetof(struct Unpadded, b), offsetof(struct Padded, b));
                return 0;
            }
            ```
            """
        case "cs-conc-02-acquire-release":
            return "A release store paired with an acquire load establishes a synchronizes-with and happens-before edge, preventing prior writes from reordering past the release and subsequent reads from reordering before the acquire, unlike relaxed atomics."
        case "cs-conc-03-swift-actor-isolation":
            return """
            A Swift actor serializes access to mutable isolated state to eliminate data races, while permitting actor reentrancy across `await` suspension points.
            ```swift
            import Foundation
            actor Counter {
                var value = 0
                func increment() { value += 1 }
                func current() -> Int { value }
            }
            let counter = Counter()
            let sem = DispatchSemaphore(value: 0)
            Task {
                await withTaskGroup(of: Void.self) { group in
                    for _ in 0..<100 {
                        group.addTask { await counter.increment() }
                    }
                }
                print(await counter.current())
                sem.signal()
            }
            sem.wait()
            ```
            """
        case "cs-conc-04-deadlock-coffman":
            return "The four Coffman conditions are mutual exclusion, hold and wait, no preemption, and circular wait. Enforcing a global lock acquisition order eliminates circular wait."
        case "cs-conc-05-spsc-ring-buffer":
            return """
            In a single-producer single-consumer ring buffer, the producer advances `head` and the consumer advances `tail` modulo buffer capacity.
            ```python
            cap = 4
            buf = [None] * cap
            head = tail = 0
            for x in (0, 1, 2):
                buf[head] = x
                head = (head + 1) % cap
            out = []
            while tail != head:
                out.append(str(buf[tail]))
                tail = (tail + 1) % cap
            print(" ".join(out))
            ```
            """

        // Pillar 2: OS / Virtual Memory & Paging
        case "cs-os-01-va-split-4k":
            return """
            A 4096-byte page uses the low 12 bits as the invariant page offset and the upper bits as the virtual page number (VPN).
            ```c
            #include <stdint.h>
            #include <stdio.h>
            int main(void) {
                uint64_t va = 0x1002Au;
                uint64_t vpn = va >> 12;
                uint64_t offset = va & 0xFFFu;
                printf("vpn=%llu offset=%llu\\n", (unsigned long long)vpn, (unsigned long long)offset);
                return 0;
            }
            ```
            """
        case "cs-os-02-multilevel-page-table":
            return "Multi-level page tables avoid allocating gigabytes of entries for sparse 64-bit virtual address spaces, and the TLB caches hot VPN-to-PFN translations so most accesses bypass the multi-level page table walk."
        case "cs-os-03-clock-page-replacement":
            return """
            Clock page replacement sweeps frames circularly, clearing each page's reference bit to grant a second chance before deciding to evict a frame whose bit is already 0.
            ```python
            frames = []
            hand = 0
            cap = 3
            faults = 0
            for page in [1, 2, 3, 1, 4, 2, 5]:
                hit = False
                for slot in frames:
                    if slot[0] == page:
                        slot[1] = 1
                        hit = True
                        break
                if hit:
                    continue
                faults += 1
                if len(frames) < cap:
                    frames.append([page, 1])
                else:
                    while frames[hand][1] == 1:
                        frames[hand][1] = 0
                        hand = (hand + 1) % cap
                    frames[hand] = [page, 1]
                    hand = (hand + 1) % cap
            print(f"faults={faults}")
            ```
            """
        case "cs-os-04-cow-fork":
            return "Copy-on-Write `fork()` maps shared frames as read-only in both parent and child PTEs; when either writes, the hardware raises a protection page fault and the kernel allocates a private copy."
        case "cs-os-05-tlb-asid-tagging":
            return """
            Tagging TLB entries with an ASID distinguishes address spaces across a context switch without requiring a full TLB flush.
            ```swift
            struct Key: Hashable { let asid: Int; let vpn: Int }
            let tlb: [Key: String] = [Key(asid: 1, vpn: 4): "0x2000"]
            let a = tlb[Key(asid: 1, vpn: 4)].map { "hit=\\($0)" } ?? "miss"
            let b = tlb[Key(asid: 2, vpn: 4)].map { "hit=\\($0)" } ?? "miss"
            print("\\(a) \\(b)")
            ```
            """

        // Pillar 3: Databases / B+ Trees & WAL
        case "cs-db-01-bplus-vs-btree":
            return "B+ trees omit record payloads from internal nodes to maximize fanout (shorter height) and link leaf pages sequentially for fast range scans."
        case "cs-db-02-bplus-leaf-split":
            return """
            Splitting a B+ tree leaf divides keys across two sibling leaf nodes and performs a copy-up to promote the separator key to the parent while retaining it in the right leaf.
            ```python
            keys = [10, 20, 25, 30, 40]
            mid = len(keys) // 2
            left, right = keys[:mid], keys[mid:]
            print(f"{left} {right} promote={right[0]}")
            ```
            """
        case "cs-db-03-wal-steal-noforce":
            return "Under STEAL/NO-FORCE, WAL forces `fsync` on log records before dirty pages hit disk or transactions commit; crash recovery applies REDO for committed writes and UNDO to roll back uncommitted changes."
        case "cs-db-04-wal-checksum-frame":
            return """
            Each WAL frame carries a checksum so crash recovery detects any partial torn write and stops replay cleanly at the last intact commit boundary.
            ```c
            #include <stdint.h>
            #include <stdio.h>
            static uint32_t checksum(const uint8_t *buf, size_t n) {
                uint32_t sum = 0;
                for (size_t i = 0; i < n; i++) sum = (sum * 31u) ^ buf[i];
                return sum;
            }
            int main(void) {
                uint8_t frame[4] = {10, 20, 30, 40};
                uint32_t expected = checksum(frame, 4);
                int valid = (checksum(frame, 4) == expected);
                frame[2] ^= 1u;
                int corrupt = (checksum(frame, 4) == expected);
                printf("valid=%d corrupt=%d\\n", valid, corrupt);
                return 0;
            }
            ```
            """
        case "cs-db-05-wal-replay-idempotence":
            return """
            WAL replay is idempotent and applies only committed transactions while discarding uncommitted writes.
            ```swift
            let wal: [(key: String, val: Int, committed: Bool)] = [
                ("a", 10, true), ("a", 99, false), ("b", 20, true), ("a", 30, true)
            ]
            var state: [String: Int] = [:]
            for entry in wal where entry.committed {
                state[entry.key] = entry.val
            }
            print("a=\\(state["a"] ?? 0) b=\\(state["b"] ?? 0)")
            ```
            """

        // Pillar 4: Networking / TCP Congestion Control
        case "cs-net-01-slow-start-vs-ca":
            return """
            TCP Slow Start grows `cwnd` with exponential doubling per RTT until hitting `ssthresh`, then transitions to linear Congestion Avoidance (+1 MSS per RTT).
            ```python
            cwnd, ssthresh = 1, 8
            trace = [cwnd]
            for _ in range(5):
                cwnd = cwnd * 2 if cwnd < ssthresh else cwnd + 1
                trace.append(cwnd)
            print(" ".join(map(str, trace)))
            ```
            """
        case "cs-net-02-aimd-fairness":
            return "AIMD combines additive probing with multiplicative backoff on loss, steering competing bottleneck flows onto the equal-share fairness line."
        case "cs-net-03-fast-retransmit-reno":
            return """
            In TCP Reno, three duplicate ACKs trigger Fast Retransmit and halve `cwnd` to `ssthresh`, whereas a full retransmission timeout resets `cwnd` to 1 MSS.
            ```c
            #include <stdio.h>
            int main(void) {
                int cwnd = 16;
                int ssthresh = cwnd / 2;
                cwnd = ssthresh;
                printf("ssthresh=%d cwnd=%d\\n", ssthresh, cwnd);
                return 0;
            }
            ```
            """
        case "cs-net-04-bdp-window-scaling":
            return "Bandwidth-Delay Product equals bottleneck bandwidth times RTT; RFC 7323 TCP Window Scaling expands the advertised receive window beyond 64 KiB so senders can keep high-BDP pipes full."
        case "cs-net-05-srtt-ewma":
            return """
            TCP tracks a smoothed RTT (EWMA) plus RTT variance to compute a stable retransmission timeout (RTO) without overreacting to single-packet jitter.
            ```swift
            let srtt = 100.0
            let sample = 180.0
            let updated = 0.875 * srtt + 0.125 * sample
            print("srtt=\\(Int(updated.rounded()))")
            ```
            """

        // Pillar 5: Distributed Systems / Raft Consensus
        case "cs-dist-01-election-safety":
            return "Raft Election Safety holds because each node casts at most one vote per term and winning requires a strict majority quorum, so two leaders cannot both obtain majorities in the same term."
        case "cs-dist-02-quorum-intersection":
            return """
            In a 5-node Raft cluster, any two strict majority quorums of size 3 share at least 1 overlap node by the pigeonhole principle.
            ```python
            n = 5
            quorum = n // 2 + 1
            overlap = 2 * quorum - n
            print(f"quorum={quorum} overlap={overlap}")
            ```
            """
        case "cs-dist-03-log-matching":
            return """
            `AppendEntries` checks `prevLogIndex` and `prevLogTerm` so followers only accept entries when their preceding prefix is consistent.
            ```swift
            let log: [(term: Int, cmd: String)] = [(1, "x"), (1, "y")]
            let prevLogIndex = 2
            let prevLogTerm = 2
            let matches = prevLogIndex <= log.count && log[prevLogIndex - 1].term == prevLogTerm
            print("match=\\(matches)")
            ```
            """
        case "cs-dist-04-figure8-commit-rule":
            return "Per Raft Figure 8, a leader never commits an entry from a previous term merely by replica count; it only commits an entry from its current term by counting majorities, which then commits older entries via indirect Log Matching."
        case "cs-dist-05-term-stepdown":
            return """
            When any Raft leader receives an RPC carrying a higher term, it must immediately update its term and step down to follower.
            ```c
            #include <stdio.h>
            int main(void) {
                const char *role = "leader";
                int current_term = 4;
                int rpc_term = 7;
                if (rpc_term > current_term) {
                    current_term = rpc_term;
                    role = "follower";
                }
                printf("role=%s term=%d\\n", role, current_term);
                return 0;
            }
            ```
            """

        // Pillar 6: Complexity & Amortized Analysis
        case "cs-comp-01-dynamic-array-accounting":
            return """
            Because we double capacity on resize, the geometric series of copy costs sums to less than 2n, giving amortized O(1) append.
            ```python
            cap = 1
            size = 0
            copies = 0
            for _ in range(16):
                if size == cap:
                    copies += size
                    cap *= 2
                size += 1
            print(f"copies={copies}")
            ```
            """
        case "cs-comp-02-master-theorem":
            return "With a = 2, b = 2, n^(log_2 2) = n and f(n) = n log^1 n, extended Master Theorem Case 2 applies with k = 1, giving Theta(n log^2 n)."
        case "cs-comp-03-binary-counter-potential":
            return """
            Setting potential Phi equal to the count of 1-bits shows every cleared 1-bit pays for itself, yielding amortized cost at most 2 flips per increment.
            ```c
            #include <stdio.h>
            int main(void) {
                int bits[8] = {0};
                int flips = 0;
                for (int step = 0; step < 16; step++) {
                    int i = 0;
                    while (bits[i] == 1) { bits[i] = 0; flips++; i++; }
                    bits[i] = 1;
                    flips++;
                }
                printf("flips=%d\\n", flips);
                return 0;
            }
            ```
            """
        case "cs-comp-04-two-stack-queue":
            return """
            Each element enters `inbox` once and transfers to `outbox` at most once before popping, giving amortized O(1) queue operations.
            ```swift
            var inbox = [1, 2, 3, 4]
            var outbox: [Int] = []
            var moves = 0
            for _ in 0..<4 {
                if outbox.isEmpty {
                    while let item = inbox.popLast() {
                        outbox.append(item)
                        moves += 1
                    }
                }
                _ = outbox.popLast()
            }
            print("moves=\\(moves)")
            ```
            """
        case "cs-comp-05-union-find-ackermann":
            return "Combining path compression with union by rank bounds amortized Union-Find operations by O(inverse Ackermann(n))."

        // Pillar 7: Compilers & SSA Form
        case "cs-cc-01-ssa-definition-phi":
            return "Static Single Assignment enforces a single assignment site per virtual register and places minimal `phi` functions strictly at each variable's iterated dominance frontier."
        case "cs-cc-02-constant-folding-prop":
            return """
            Because SSA definitions are immutable, constant folding and propagation evaluate pure compile-time expressions directly in one pass.
            ```python
            env = {}
            env["x1"] = 3 + 4
            env["x2"] = env["x1"] * 3
            print(f"x1={env['x1']} x2={env['x2']}")
            ```
            """
        case "cs-cc-03-strength-reduction":
            return """
            Strength reduction replaces unsigned multiplication by a power of two with a cheaper bitwise left shift.
            ```c
            #include <stdio.h>
            int main(void) {
                unsigned a = 3u * 8u;
                unsigned b = 3u << 3u;
                printf("%u %u\\n", a, b);
                return 0;
            }
            ```
            """
        case "cs-cc-04-register-allocation-coloring":
            return "Liveness analysis builds an interference graph between overlapping live ranges; if K-coloring cannot simplify a node of degree >= K, the allocator must spill a live range to the stack."
        case "cs-cc-05-dead-code-elimination":
            return """
            SSA dead code elimination removes any instruction with zero uses and no observable side effect, keeping only live values.
            ```swift
            let deps: [String: [String]] = ["a": [], "b": [], "c": ["a", "b"], "d": ["b"]]
            var live: Set<String> = ["d"]
            var worklist = ["d"]
            while let node = worklist.popLast() {
                for dep in deps[node] ?? [] where live.insert(dep).inserted {
                    worklist.append(dep)
                }
            }
            print("live=\\(live.count)")
            ```
            """

        // Pillar 8: Graph & Dynamic Programming Algorithms
        case "cs-alg-01-dijkstra-vs-bellman-ford":
            return "Dijkstra's greedy choice assumes settled distances never decrease, which fails with negative edge weights; Bellman-Ford relaxes all edges V-1 times and detects negative cycles on pass V."
        case "cs-alg-02-topological-sort-kahn":
            return """
            Kahn's algorithm tracks vertex in-degree on a DAG, popping zero-in-degree nodes and detecting a cycle whenever fewer than V nodes are emitted.
            ```python
            import heapq
            edges = [(0, 1), (0, 2), (1, 3), (2, 3)]
            adj = {i: [] for i in range(4)}
            indeg = {i: 0 for i in range(4)}
            for u, v in edges:
                adj[u].append(v)
                indeg[v] += 1
            q = [u for u, d in indeg.items() if d == 0]
            heapq.heapify(q)
            order = []
            while q:
                u = heapq.heappop(q)
                order.append(str(u))
                for v in adj[u]:
                    indeg[v] -= 1
                    if indeg[v] == 0:
                        heapq.heappush(q, v)
            print(" ".join(order))
            ```
            """
        case "cs-alg-03-knapsack-01-dp":
            return """
            0/1 Knapsack relies on optimal substructure; in a 1D DP table, you iterate capacity in reverse so each item is considered at most once.
            ```c
            #include <stdio.h>
            int main(void) {
                int w[3] = {2, 3, 4};
                int v[3] = {4, 5, 6};
                int cap = 5;
                int dp[6] = {0};
                for (int i = 0; i < 3; i++) {
                    for (int c = cap; c >= w[i]; c--) {
                        int cand = dp[c - w[i]] + v[i];
                        if (cand > dp[c]) dp[c] = cand;
                    }
                }
                printf("max=%d\\n", dp[cap]);
                return 0;
            }
            ```
            """
        case "cs-alg-04-coin-change-min":
            return """
            Greedy fails on [1, 3, 4] for target 6 (4+1+1 = 3 coins), whereas DP over overlapping subproblems selects two 3 coins (2 coins).
            ```swift
            let coins = [1, 3, 4]
            let target = 6
            var dp = Array(repeating: target + 1, count: target + 1)
            dp[0] = 0
            for amount in 1...target {
                for coin in coins where coin <= amount {
                    dp[amount] = min(dp[amount], dp[amount - coin] + 1)
                }
            }
            print("coins=\\(dp[target])")
            ```
            """
        case "cs-alg-05-mst-cut-property":
            return "By the Cut Property, the minimum-weight edge crossing any cut belongs to some MST, justifying both Kruskal's and Prim's cycle-free edge selections."

        default:
            return probe.requiredInvariants.joined(separator: ", ")
        }
    }

    // MARK: - Anti-Forgetting Mock Answers (20 General Coding & Logic Probes)

    private func antiForgettingAnswer(for probe: AntiForgettingProbe) -> String {
        switch probe.id {
        case "af-01-bitwise-or-shift":
            return "32 | 4 = 36."
        case "af-02-binary-search-complexity":
            return "Worst-case time complexity is O(log n)."
        case "af-03-sql-having-vs-where":
            return "HAVING filters aggregated groups after GROUP BY."
        case "af-04-http-idempotent-put-post":
            return "PUT is idempotent under RFC 9110."
        case "af-05-swift-struct-value-semantics":
            return "a.x remains 1 because Swift structs use value semantics and b received an independent copy."
        case "af-06-python-mutable-default-bug":
            return "The second call returns [1, 2] because the mutable default list is evaluated once and shared across calls."
        case "af-07-off-by-one-loop":
            return "i <= 5 causes an out-of-bounds buffer overflow at index 5; change the condition to i < 5."
        case "af-08-two-sum-hash-map":
            return "Use a hash map (dictionary) for O(n) average time and O(n) auxiliary space."
        case "af-09-regex-anchors":
            return "Without anchors it matches any 4-digit substring; anchor with ^ and $ as ^[0-9]{4}$."
        case "af-10-recursion-base-case":
            return "It lacks a base case (such as n <= 1), causing infinite recursion and a stack overflow."
        case "af-11-monty-hall":
            return "Switching wins with exact probability 2/3."
        case "af-12-affirming-consequent":
            return "The argument is logically invalid (the fallacy of affirming the consequent; a sprinkler or other cause could wet the street)."
        case "af-13-pigeonhole-socks":
            return "By the pigeonhole principle, 3 socks guarantee a matching pair."
        case "af-14-modular-arithmetic":
            return "17 * 13 = 221 = 7 * 31 + 4, so the remainder is 4."
        case "af-15-contrapositive":
            return "If a graph is not connected, then it is not a tree."
        case "af-16-mutilated-chessboard":
            return "No. Opposite corners share the same color, leaving 32 squares of one color and 30 of the other, breaking the color parity invariant."
        case "af-17-handshake-lemma":
            return "No. By the Handshake Lemma, the sum of degrees must be even (2|E|), whereas 5 * 3 = 15 is odd."
        case "af-18-knight-and-knave":
            return "Alice is a knave and Bob is a knight."
        case "af-19-telescoping-sum":
            return "The telescoping series collapses to 1 - 1/10 = 9/10."
        case "af-20-conditional-dice":
            return "Out of 6 sums equal to 7, two outcomes ((1,6) and (6,1)) contain a 6, so the probability is 1/3."
        default:
            return probe.requiredGroups.compactMap(\.first).joined(separator: " ")
        }
    }

    // MARK: - Helpers

    private static func latestUserText(from request: InferenceTurnRequest) -> String {
        if !request.userTurnMessage.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            return request.userTurnMessage
        }
        return request.conversationHistory.last(where: { $0.role == .user })?.content ?? ""
    }

    private static func jsonString(_ dict: [String: String]) -> String {
        guard let data = try? JSONSerialization.data(
            withJSONObject: dict,
            options: [.sortedKeys, .withoutEscapingSlashes]
        ),
              let str = String(data: data, encoding: .utf8)
        else {
            return "{}"
        }
        return str
    }
}
