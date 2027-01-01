import Foundation

/// Hardware-tier token ceiling for Qwen 3.5 `<think>` reasoning blocks,
/// decoupled from `EndymionInference` so `EndymionPedagogy` remains pure Swift.
public enum HardwareThinkingCeiling: String, Sendable, Equatable, Hashable, Codable, CaseIterable {
    /// 16 GB class (e.g., M4 Mac mini 16 GB): strictly capped at 256 tokens to preserve latency & RAM.
    case companion16GB
    /// 24–48 GB class Apple Silicon: capped at 512 tokens.
    case midMemory
    /// 64 GB+ class (e.g., M1 Max 64 GB): deep CS derivations up to 1,024 tokens.
    case workstation64GB

    /// Maximum permitted `<think>` tokens for this hardware class.
    public var maxTokens: Int {
        switch self {
        case .companion16GB: 256
        case .midMemory: 512
        case .workstation64GB: 1_024
        }
    }
}

/// Phase-gated decision controlling whether Qwen 3.5 should emit internal `<think>`
/// reasoning on the current turn and its strict token ceiling.
public struct ThinkingDirective: Sendable, Equatable, Codable {
    public let enabled: Bool
    public let maxTokens: Int
    public let reason: String

    public init(enabled: Bool, maxTokens: Int, reason: String) {
        self.enabled = enabled
        self.maxTokens = enabled ? max(maxTokens, 1) : 0
        self.reason = reason
    }

    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.init(
            enabled: try container.decode(Bool.self, forKey: .enabled),
            maxTokens: try container.decode(Int.self, forKey: .maxTokens),
            reason: try container.decode(String.self, forKey: .reason)
        )
    }

    public static func disabled(reason: String) -> ThinkingDirective {
        ThinkingDirective(enabled: false, maxTokens: 0, reason: reason)
    }
}

/// Phase-gated `<think>` budget controller preventing small/bandwidth-bound Macs
/// from burning latency on trivial turns while unlocking deeper reasoning for
/// diagnosis, misconception repair, derivations, and transfer challenges.
public enum ThinkingBudgetController {
    /// Computes the ``ThinkingDirective`` for `state` under the host hardware ceiling.
    public static func directive(
        for state: PedagogicalState,
        ceiling: HardwareThinkingCeiling,
        depthTarget: DepthTarget = .engineeringImplementation
    ) -> ThinkingDirective {
        directive(
            phase: state.phase,
            hintRung: state.hintRung,
            ceiling: ceiling,
            depthTarget: depthTarget
        )
    }

    /// Computes the ``ThinkingDirective`` directly from phase and optional hint rung.
    public static func directive(
        phase: PedagogicalPhase,
        hintRung: Int = HintLadder.inactiveRung,
        ceiling: HardwareThinkingCeiling,
        depthTarget: DepthTarget = .engineeringImplementation
    ) -> ThinkingDirective {
        let normalizedHintRung: Int = if phase == .hintLadder {
            min(
                max(hintRung, HintRung.rung1ConceptualNudge.rawValue),
                HintRung.rung4WorkedSolutionAndTransfer.rawValue
            )
        } else {
            HintLadder.inactiveRung
        }

        // Universally disabled turns across every hardware tier:
        switch phase {
        case .warmUpReview:
            return .disabled(reason: "Warm-up FSRS recall should feel instant without internal thinking.")
        case .consolidate:
            return .disabled(reason: "Consolidation recap summarizes mastered points without deep deliberation.")
        case .hintLadder where normalizedHintRung <= HintRung.rung1ConceptualNudge.rawValue:
            return .disabled(reason: "Hint ladder rung 1 conceptual nudge is lightweight and latency-sensitive.")
        default:
            break
        }

        switch ceiling {
        case .companion16GB:
            return companionDirective(phase: phase, ceiling: ceiling, depthTarget: depthTarget)
        case .midMemory:
            return midMemoryDirective(phase: phase, hintRung: normalizedHintRung, ceiling: ceiling)
        case .workstation64GB:
            return workstationDirective(
                phase: phase,
                hintRung: normalizedHintRung,
                ceiling: ceiling,
                depthTarget: depthTarget
            )
        }
    }

    // MARK: - Tier-Specific Policies

    private static func companionDirective(
        phase: PedagogicalPhase,
        ceiling: HardwareThinkingCeiling,
        depthTarget: DepthTarget
    ) -> ThinkingDirective {
        switch phase {
        case .diagnosePrior:
            let tokens = min(depthTarget == .csRigorAndProofs ? 256 : 192, ceiling.maxTokens)
            return ThinkingDirective(
                enabled: true,
                maxTokens: tokens,
                reason: "Diagnosing prior mental model on 16 GB companion (strict <= 256 cap)."
            )
        case .repairMisconception:
            return ThinkingDirective(
                enabled: true,
                maxTokens: min(256, ceiling.maxTokens),
                reason: "Crafting a targeted misconception contrast on 16 GB companion (strict <= 256 cap)."
            )
        case .transferChallenge:
            return ThinkingDirective(
                enabled: true,
                maxTokens: min(256, ceiling.maxTokens),
                reason: "Designing a verified transfer edge case on 16 GB companion (strict <= 256 cap)."
            )
        default:
            return .disabled(
                reason: "16 GB companion disables <think> on \(phase.rawValue) to preserve decode speed."
            )
        }
    }

    private static func midMemoryDirective(
        phase: PedagogicalPhase,
        hintRung: Int,
        ceiling: HardwareThinkingCeiling
    ) -> ThinkingDirective {
        switch phase {
        case .diagnosePrior:
            return ThinkingDirective(
                enabled: true,
                maxTokens: min(256, ceiling.maxTokens),
                reason: "Diagnosing prior schema on mid-memory Mac."
            )
        case .concreteTrace:
            return ThinkingDirective(
                enabled: true,
                maxTokens: min(384, ceiling.maxTokens),
                reason: "Verifying concrete trace invariants on mid-memory Mac."
            )
        case .repairMisconception:
            return ThinkingDirective(
                enabled: true,
                maxTokens: min(512, ceiling.maxTokens),
                reason: "Planning precise misconception contrast on mid-memory Mac."
            )
        case .formalizeAndName:
            return ThinkingDirective(
                enabled: true,
                maxTokens: min(384, ceiling.maxTokens),
                reason: "Checking formal definitions and boundary conditions on mid-memory Mac."
            )
        case .transferChallenge:
            return ThinkingDirective(
                enabled: true,
                maxTokens: min(512, ceiling.maxTokens),
                reason: "Synthesizing novel transfer challenge on mid-memory Mac."
            )
        case .hintLadder:
            let tokens = hintRung >= HintRung.rung4WorkedSolutionAndTransfer.rawValue ? 384 : 256
            return ThinkingDirective(
                enabled: true,
                maxTokens: min(tokens, ceiling.maxTokens),
                reason: "Scaffolding hint ladder rung \(hintRung) without spoiling earlier rungs."
            )
        default:
            return .disabled(
                reason: "Mid-memory tier skips <think> on lightweight \(phase.rawValue) turn."
            )
        }
    }

    private static func workstationDirective(
        phase: PedagogicalPhase,
        hintRung: Int,
        ceiling: HardwareThinkingCeiling,
        depthTarget: DepthTarget
    ) -> ThinkingDirective {
        let isRigor = depthTarget == .csRigorAndProofs
        switch phase {
        case .diagnosePrior:
            return ThinkingDirective(
                enabled: true,
                maxTokens: min(512, ceiling.maxTokens),
                reason: "Deep prior-knowledge diagnosis on 64 GB workstation."
            )
        case .concreteTrace:
            let tokens = isRigor ? 768 : 512
            return ThinkingDirective(
                enabled: true,
                maxTokens: min(tokens, ceiling.maxTokens),
                reason: "Step-by-step concrete trace verification on 64 GB workstation."
            )
        case .repairMisconception:
            let tokens = isRigor ? 1_024 : 768
            return ThinkingDirective(
                enabled: true,
                maxTokens: min(tokens, ceiling.maxTokens),
                reason: "Deep root-cause misconception repair and contrast design on 64 GB workstation."
            )
        case .formalizeAndName:
            let tokens = isRigor ? 1_024 : 768
            return ThinkingDirective(
                enabled: true,
                maxTokens: min(tokens, ceiling.maxTokens),
                reason: "Formal CS definition, invariants, and proof rigor on 64 GB workstation."
            )
        case .transferChallenge:
            return ThinkingDirective(
                enabled: true,
                maxTokens: min(1_024, ceiling.maxTokens),
                reason: "High-rigor novel transfer challenge construction on 64 GB workstation."
            )
        case .hintLadder:
            let tokens = hintRung >= HintRung.rung4WorkedSolutionAndTransfer.rawValue ? 768 : 512
            return ThinkingDirective(
                enabled: true,
                maxTokens: min(tokens, ceiling.maxTokens),
                reason: "Structured hint ladder rung \(hintRung) planning on 64 GB workstation."
            )
        default:
            return .disabled(
                reason: "Workstation skips <think> on fast interactive \(phase.rawValue) turn."
            )
        }
    }
}
