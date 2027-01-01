import EndymionInference
import Foundation

/// Selectable Qwen 3.5 model presets spanning M4 Mac mini 16 GB and M1 Max 64 GB hardware tiers.
public enum ModelPreset: String, CaseIterable, Identifiable, Sendable, Codable, Equatable, Hashable {
    case companionFast4B = "companion_fast_4b"
    case companionDeep9B = "companion_deep_9b"
    case workstationMoE = "workstation_moe_35b_a3b"
    case workstationDeep27B = "workstation_deep_27b"

    public var id: String { rawValue }

    /// Hugging Face MLX checkpoint identifier passed to ``Qwen35Engine``.
    public var modelID: String {
        switch self {
        case .companionFast4B:
            return "mlx-community/Qwen3.5-4B-MLX-4bit"
        case .companionDeep9B:
            return "mlx-community/Qwen3.5-9B-MLX-4bit"
        case .workstationMoE:
            return "mlx-community/Qwen3.5-35B-A3B-6bit"
        case .workstationDeep27B:
            return "mlx-community/Qwen3.5-27B-6bit"
        }
    }

    /// Compact toolbar label.
    public var shortLabel: String {
        switch self {
        case .companionFast4B: "Fast 4B"
        case .companionDeep9B: "Deep 9B"
        case .workstationMoE: "MoE 35B-A3B"
        case .workstationDeep27B: "Deep 27B"
        }
    }

    /// Descriptive display name including quantization and hardware guidance.
    public var displayName: String {
        switch self {
        case .companionFast4B: "Fast 4B (4-bit · ~2.5 GB)"
        case .companionDeep9B: "Deep 9B (4-bit · ~5.5 GB)"
        case .workstationMoE: "Fast MoE 35B-A3B (6-bit · ~26 GB)"
        case .workstationDeep27B: "Deep CS 27B (6-bit · ~20 GB)"
        }
    }

    /// Approximate download footprint label shown before a preset is cached locally.
    public var estimatedDownloadSizeLabel: String {
        switch self {
        case .companionFast4B: "~2.5 GB"
        case .companionDeep9B: "~5.5 GB"
        case .workstationMoE: "~26 GB"
        case .workstationDeep27B: "~20 GB"
        }
    }

    /// Minimum physical unified memory in GiB recommended for smooth zero-swap inference.
    public var minimumRecommendedGiB: Double {
        switch self {
        case .companionFast4B: 16.0
        case .companionDeep9B: 16.0
        case .workstationMoE: 48.0
        case .workstationDeep27B: 32.0
        }
    }

    /// Returns whether this preset fits comfortably within `hardwareProfile`'s RAM budget.
    public func fitsHardware(_ hardwareProfile: HardwareProfile) -> Bool {
        hardwareProfile.physicalMemoryGiB >= minimumRecommendedGiB - 0.5
    }

    /// Selects the hardware-matched default preset at startup.
    public static func recommended(for hardwareProfile: HardwareProfile) -> ModelPreset {
        switch hardwareProfile.tier {
        case .workstation64GB:
            return .workstationMoE
        case .midMemory:
            return .companionDeep9B
        case .companion16GB:
            return .companionFast4B
        }
    }
}
