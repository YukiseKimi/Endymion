import Foundation

/// Hardware tier automatically selected from physical unified memory so Endymion
/// stays within safe Metal budgets on both 64 GB M1 Max and 16 GB M4 Mac mini.
public enum HardwareTier: String, Sendable, Equatable, Codable {
    /// 16 GB class (e.g., M4 Mac mini 16 GB): strict cache cap to prevent swap.
    case companion16GB
    /// 24–48 GB class (e.g., 32 GB / 36 GB / 48 GB Apple Silicon).
    case midMemory
    /// 64 GB+ class (e.g., M1 Max 64 GB): deep study, fast MoE, and training.
    case workstation64GB
}

/// Pre-tuned runtime limits and default model identifiers for the host Mac.
public struct HardwareProfile: Sendable, Equatable, Codable {
    public let tier: HardwareTier
    public let physicalMemoryBytes: UInt64
    public let mlxCacheLimitBytes: Int
    public let defaultInteractiveModelID: String
    public let defaultDeepModelID: String
    public let targetContextTokens: Int
    public let maxThinkingTokens: Int

    public init(
        tier: HardwareTier,
        physicalMemoryBytes: UInt64,
        mlxCacheLimitBytes: Int,
        defaultInteractiveModelID: String,
        defaultDeepModelID: String,
        targetContextTokens: Int,
        maxThinkingTokens: Int
    ) {
        self.tier = tier
        self.physicalMemoryBytes = physicalMemoryBytes
        self.mlxCacheLimitBytes = mlxCacheLimitBytes
        self.defaultInteractiveModelID = defaultInteractiveModelID
        self.defaultDeepModelID = defaultDeepModelID
        self.targetContextTokens = targetContextTokens
        self.maxThinkingTokens = maxThinkingTokens
    }

    public static let smokeModelID = "mlx-community/Qwen3.5-4B-MLX-4bit"

    public var physicalMemoryGiB: Double {
        Double(physicalMemoryBytes) / Double(1 << 30)
    }

    public var mlxCacheLimitMiB: Int {
        mlxCacheLimitBytes / (1 << 20)
    }

    /// Resolves the appropriate profile for a given physical memory size in bytes.
    public static func detect(
        physicalMemoryBytes: UInt64 = ProcessInfo.processInfo.physicalMemory
    ) -> HardwareProfile {
        let gib = Double(physicalMemoryBytes) / Double(1 << 30)
        if gib >= 56.0 {
            return HardwareProfile(
                tier: .workstation64GB,
                physicalMemoryBytes: physicalMemoryBytes,
                mlxCacheLimitBytes: 8 * 1024 * 1024 * 1024, // 8 GiB
                defaultInteractiveModelID: "mlx-community/Qwen3.5-35B-A3B-6bit",
                defaultDeepModelID: "mlx-community/Qwen3.5-27B-6bit",
                targetContextTokens: 16_384,
                maxThinkingTokens: 1_024
            )
        } else if gib >= 24.0 {
            return HardwareProfile(
                tier: .midMemory,
                physicalMemoryBytes: physicalMemoryBytes,
                mlxCacheLimitBytes: 2 * 1024 * 1024 * 1024, // 2 GiB
                defaultInteractiveModelID: "mlx-community/Qwen3.5-9B-MLX-4bit",
                defaultDeepModelID: "mlx-community/Qwen3.5-27B-4bit",
                targetContextTokens: 8_192,
                maxThinkingTokens: 512
            )
        } else {
            return HardwareProfile(
                tier: .companion16GB,
                physicalMemoryBytes: physicalMemoryBytes,
                mlxCacheLimitBytes: 512 * 1024 * 1024, // 512 MiB strict cap
                defaultInteractiveModelID: Self.smokeModelID,
                defaultDeepModelID: "mlx-community/Qwen3.5-9B-MLX-4bit",
                targetContextTokens: 4_096,
                maxThinkingTokens: 256
            )
        }
    }
}
