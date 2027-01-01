import Testing
@testable import EndymionInference

@Suite("HardwareProfile Detection", .timeLimit(.minutes(1)))
struct HardwareProfileTests {
    @Test("64 GB M1 Max selects workstation tier with 8 GiB cache cap and MoE default")
    func workstation64GBProfile() {
        let bytes64GiB: UInt64 = 64 * 1024 * 1024 * 1024
        let profile = HardwareProfile.detect(physicalMemoryBytes: bytes64GiB)

        #expect(profile.tier == .workstation64GB)
        #expect(profile.mlxCacheLimitMiB == 8_192)
        #expect(profile.defaultInteractiveModelID.contains("35B-A3B"))
        #expect(profile.targetContextTokens >= 16_384)
    }

    @Test("16 GB M4 Mac mini selects companion tier with strict 512 MiB cap to prevent swap")
    func companion16GBProfile() {
        let bytes16GiB: UInt64 = 16 * 1024 * 1024 * 1024
        let profile = HardwareProfile.detect(physicalMemoryBytes: bytes16GiB)

        #expect(profile.tier == .companion16GB)
        #expect(profile.mlxCacheLimitMiB <= 512)
        #expect(profile.defaultInteractiveModelID == HardwareProfile.smokeModelID)
        #expect(profile.maxThinkingTokens <= 256)
    }

    @Test("32 GB Apple Silicon selects mid-memory tier")
    func midMemory32GBProfile() {
        let bytes32GiB: UInt64 = 32 * 1024 * 1024 * 1024
        let profile = HardwareProfile.detect(physicalMemoryBytes: bytes32GiB)

        #expect(profile.tier == .midMemory)
        #expect(profile.mlxCacheLimitMiB == 2_048)
        #expect(profile.defaultInteractiveModelID.contains("9B"))
    }
}
