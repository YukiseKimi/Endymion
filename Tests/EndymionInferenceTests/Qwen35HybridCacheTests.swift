import Foundation
import MLXLMCommon
import Testing
@testable import EndymionInference

@Suite("Qwen35 Hybrid Cache & Prefix Snapshots", .timeLimit(.minutes(1)))
struct Qwen35HybridCacheTests {
    // MARK: - HybridCachePolicy

    @Test("16 GB companion selects 4-bit attention KV while 64 GB workstation selects 8-bit attention KV")
    func hardwareTierAsymmetricQuantizationSettings() throws {
        let profile16GB = HardwareProfile.detect(physicalMemoryBytes: 16 * 1024 * 1024 * 1024)
        let profile64GB = HardwareProfile.detect(physicalMemoryBytes: 64 * 1024 * 1024 * 1024)

        let policy16GB = HybridCachePolicy.forProfile(profile16GB)
        let policy64GB = HybridCachePolicy.forProfile(profile64GB)

        #expect(policy16GB.tier == .companion16GB)
        #expect(policy16GB.attentionKVBits == 4)
        #expect(policy16GB.preserveRecurrentStatesInFullPrecision == true)
        #expect(policy16GB.targetContextTokens == 4_096)

        #expect(policy64GB.tier == .workstation64GB)
        #expect(policy64GB.attentionKVBits == 8)
        #expect(policy64GB.preserveRecurrentStatesInFullPrecision == true)
        #expect(policy64GB.targetContextTokens >= 16_384)

        let config16GB = try policy16GB.makeKVCacheConfiguration()
        let config64GB = try policy64GB.makeKVCacheConfiguration()

        // Capacity must stay nil so mlx-swift-lm keeps full-attention layers as quantizable KVCacheSimple.
        #expect(config16GB.capacity == nil)
        #expect(config64GB.capacity == nil)
        #expect(config16GB.strategy.identifier == .affine)
        #expect(config64GB.strategy.identifier == .affine)
        #expect(config16GB.compatibility == .allowPartial)
        #expect(config64GB.compatibility == .allowPartial)
    }

    @Test("Hybrid 3:1 Qwen 3.5 cache topology keeps all MambaCache/ArraysCache recurrent layers unquantized")
    func hybridTopologyLeavesRecurrentLayersInFullPrecision() throws {
        let profile16GB = HardwareProfile.detect(physicalMemoryBytes: 16 * 1024 * 1024 * 1024)
        let policy = HybridCachePolicy.forProfile(profile16GB)

        // Simulated 8-layer Qwen 3.5 3:1 hybrid stack (zero Metal GPU tensors allocated).
        var cache: [any KVCache] = [
            MambaCache(),
            MambaCache(),
            MambaCache(),
            KVCacheSimple(),
            MambaCache(),
            ArraysCache(size: 2),
            MambaCache(),
            KVCacheSimple()
        ]

        let audit = try policy.auditTopology(cache: cache)
        #expect(audit.totalLayerCount == 8)
        #expect(audit.recurrentLayerCount == 6)
        #expect(audit.attentionLayerCount == 2)
        #expect(audit.activeOrPendingQuantizedAttentionLayers == 2)
        #expect(audit.allRecurrentLayersFullPrecision == true)
        #expect(audit.isHybrid == true)

        // Applying policy must never convert any MambaCache or ArraysCache layer.
        _ = try policy.applyToAttentionLayersOnly(cache: &cache)
        #expect(cache[0] is MambaCache)
        #expect(cache[1] is MambaCache)
        #expect(cache[2] is MambaCache)
        #expect(cache[4] is MambaCache)
        #expect(cache[5] is ArraysCache)
        #expect(cache[6] is MambaCache)
    }

    @Test("Invalid affine KV bit width is rejected with typed HybridCacheError")
    func invalidAffineBitWidthThrows() {
        let invalidPolicy = HybridCachePolicy(
            tier: .companion16GB,
            attentionKVQuantization: .affine(bits: 7, groupSize: 64, compressionStart: 0),
            targetContextTokens: 4_096
        )

        #expect(throws: HybridCacheError.unsupportedAttentionBitWidth(7)) {
            _ = try invalidPolicy.makeKVCacheConfiguration()
        }
    }

    // MARK: - PrefixSnapshotStore

    @Test("PrefixSnapshotStore atomic save, matching load, and overwrite leave no temp artifacts")
    func prefixSnapshotStoreRoundTripAndAtomicOverwrite() throws {
        let tempDir = makeIsolatedTempDir()
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let store = PrefixSnapshotStore(directory: tempDir)
        let modelID = "mlx-community/Qwen3.5-9B-MLX-4bit"
        let fingerprint = InferenceStaticPrefix(text: "System prompt v1").fingerprintHex

        // Clean cache miss returns nil.
        let initialMiss = try store.loadMetadata(modelID: modelID, fingerprintHex: fingerprint)
        #expect(initialMiss == nil)

        let metadataV1 = PrefixSnapshotMetadata(
            modelID: modelID,
            fingerprintHex: fingerprint,
            tokenCount: 512,
            createdAt: Date(timeIntervalSince1970: 1_750_000_000),
            attentionKVBits: 4,
            prefixTokenIDs: [101, 202, 303]
        )
        let weightsURL = try store.saveRawArtifact(
            weightsData: Data("mock-safetensors-v1".utf8),
            metadata: metadataV1
        )
        #expect(FileManager.default.fileExists(atPath: weightsURL.path))

        let loadedV1 = try #require(
            try store.loadMetadata(
                modelID: modelID,
                fingerprintHex: fingerprint,
                expectedAttentionKVBits: .exact(4)
            )
        )
        #expect(loadedV1.modelID == modelID)
        #expect(loadedV1.fingerprintHex == fingerprint)
        #expect(loadedV1.tokenCount == 512)
        #expect(loadedV1.attentionKVBits == 4)
        #expect(loadedV1.prefixTokenIDs == [101, 202, 303])

        // Atomic overwrite replaces weights & metadata cleanly without leaving `.tmp-*` files.
        let metadataV2 = PrefixSnapshotMetadata(
            modelID: modelID,
            fingerprintHex: fingerprint,
            tokenCount: 520,
            createdAt: Date(timeIntervalSince1970: 1_750_000_100),
            attentionKVBits: 8
        )
        _ = try store.saveRawArtifact(
            weightsData: Data("mock-safetensors-v2".utf8),
            metadata: metadataV2
        )
        let loadedV2 = try #require(
            try store.loadMetadata(
                modelID: modelID,
                fingerprintHex: fingerprint,
                expectedAttentionKVBits: .exact(8)
            )
        )
        #expect(loadedV2.tokenCount == 520)

        let files = try FileManager.default.contentsOfDirectory(atPath: tempDir.path)
        #expect(files.allSatisfy { !$0.hasPrefix(".tmp-") })
    }

    @Test("PrefixSnapshotStore refuses to reuse snapshots on fingerprint, modelID, or KV-bit mismatch")
    func prefixSnapshotStoreRejectsMismatchedMetadata() throws {
        let tempDir = makeIsolatedTempDir()
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let store = PrefixSnapshotStore(directory: tempDir)
        let modelID = "mlx-community/Qwen3.5-4B-MLX-4bit"
        let fingerprint = InferenceStaticPrefix(text: "Pinned system prompt").fingerprintHex

        let validMeta = PrefixSnapshotMetadata(
            modelID: modelID,
            fingerprintHex: fingerprint,
            tokenCount: 400,
            attentionKVBits: 4
        )
        _ = try store.saveRawArtifact(weightsData: Data([0x01, 0x02, 0x03]), metadata: validMeta)

        // 1. Different KV bit expectation must be rejected.
        #expect(throws: PrefixSnapshotError.kvQuantizationMismatch(expected: 8, actual: 4)) {
            _ = try store.loadMetadata(
                modelID: modelID,
                fingerprintHex: fingerprint,
                expectedAttentionKVBits: .exact(8)
            )
        }

        // 2. Tamper sidecar fingerprintHex -> must throw fingerprintMismatch.
        let metaURL = store.metadataURL(modelID: modelID, fingerprintHex: fingerprint)
        let tamperedFingerprintJSON = """
            {"attention_kv_bits":4,"created_at":"2026-01-01T00:00:00.000Z","fingerprint_hex":"deadbeef","model_id":"\(modelID)","token_count":400}
            """
        try Data(tamperedFingerprintJSON.utf8).write(to: metaURL, options: .atomic)

        #expect(throws: PrefixSnapshotError.fingerprintMismatch(expected: fingerprint, actual: "deadbeef")) {
            _ = try store.loadMetadata(modelID: modelID, fingerprintHex: fingerprint)
        }

        // 3. Tamper sidecar modelID -> must throw modelIDMismatch.
        let tamperedModelJSON = """
            {"attention_kv_bits":4,"created_at":"2026-01-01T00:00:00.000Z","fingerprint_hex":"\(fingerprint)","model_id":"mlx-community/OtherModel","token_count":400}
            """
        try Data(tamperedModelJSON.utf8).write(to: metaURL, options: .atomic)

        #expect(throws: PrefixSnapshotError.modelIDMismatch(expected: modelID, actual: "mlx-community/OtherModel")) {
            _ = try store.loadMetadata(modelID: modelID, fingerprintHex: fingerprint)
        }
    }

    @Test("PrefixSnapshotStore rejects corrupt sidecar JSON and missing weights files, and prunes stale snapshots")
    func prefixSnapshotStoreRejectsCorruptionAndPrunes() throws {
        let tempDir = makeIsolatedTempDir()
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let store = PrefixSnapshotStore(directory: tempDir)
        let modelID = "mlx-community/Qwen3.5-9B-MLX-4bit"
        let fpCorrupt = InferenceStaticPrefix(text: "Corrupt").fingerprintHex
        let fpOld = InferenceStaticPrefix(text: "Old").fingerprintHex
        let fpFresh = InferenceStaticPrefix(text: "Fresh").fingerprintHex

        _ = try store.saveRawArtifact(
            weightsData: Data([0xAA]),
            metadata: PrefixSnapshotMetadata(
                modelID: modelID,
                fingerprintHex: fpCorrupt,
                tokenCount: 128,
                createdAt: Date()
            )
        )
        let corruptMetaURL = store.metadataURL(modelID: modelID, fingerprintHex: fpCorrupt)
        try Data("{ not valid json".utf8).write(to: corruptMetaURL, options: .atomic)

        var caughtCorrupt = false
        do {
            _ = try store.loadMetadata(modelID: modelID, fingerprintHex: fpCorrupt)
        } catch PrefixSnapshotError.corruptMetadata {
            caughtCorrupt = true
        }
        #expect(caughtCorrupt)

        // Missing weights file while sidecar exists must fail closed.
        let weightsCorruptURL = store.weightsURL(modelID: modelID, fingerprintHex: fpCorrupt)
        try FileManager.default.removeItem(at: weightsCorruptURL)
        try Data(
            """
            {"created_at":"2026-01-01T00:00:00.000Z","fingerprint_hex":"\(fpCorrupt)","model_id":"\(modelID)","token_count":128}
            """.utf8
        ).write(to: corruptMetaURL, options: .atomic)

        var caughtMissingWeights = false
        do {
            _ = try store.loadMetadata(modelID: modelID, fingerprintHex: fpCorrupt)
        } catch PrefixSnapshotError.missingWeightsFile {
            caughtMissingWeights = true
        }
        #expect(caughtMissingWeights)

        // Prune old snapshots while keeping fresh ones.
        let oldDate = Date(timeIntervalSince1970: 1_700_000_000)
        let freshDate = Date(timeIntervalSince1970: 1_800_000_000)
        let cutoff = Date(timeIntervalSince1970: 1_750_000_000)

        _ = try store.saveRawArtifact(
            weightsData: Data([0x01]),
            metadata: PrefixSnapshotMetadata(modelID: modelID, fingerprintHex: fpOld, tokenCount: 100, createdAt: oldDate)
        )
        _ = try store.saveRawArtifact(
            weightsData: Data([0x02]),
            metadata: PrefixSnapshotMetadata(modelID: modelID, fingerprintHex: fpFresh, tokenCount: 200, createdAt: freshDate)
        )

        let removed = try store.pruneSnapshots(olderThan: cutoff)
        #expect(removed == 1)
        #expect(try store.loadMetadata(modelID: modelID, fingerprintHex: fpOld) == nil)
        #expect(try store.loadMetadata(modelID: modelID, fingerprintHex: fpFresh)?.tokenCount == 200)

        try store.removeAllSnapshots()
        #expect(try store.listSnapshots().isEmpty)
    }

    @Test("PrefixTokenBoundary computes exact longest common prefix across disjoint probe token sequences")
    func prefixTokenBoundaryLongestCommonPrefix() {
        let probeA = [1, 2, 3, 4, 100, 101]
        let probeB = [1, 2, 3, 4, 200, 201, 202]
        let probeC = [1, 2, 3, 4, 300]

        #expect(PrefixTokenBoundary.longestCommonPrefix([probeA, probeB, probeC]) == [1, 2, 3, 4])
        #expect(PrefixTokenBoundary.longestCommonPrefix([[9, 8], [1, 2]]) == [])
        #expect(PrefixTokenBoundary.longestCommonPrefix([]) == [])
    }

    @Test("Zero-Metal auditTopology validates realized QuantizedKVCache bits/groupSize and rejects mismatches")
    func auditTopologyValidatesRealizedQuantizedKVCache() throws {
        let policy4Bit = HybridCachePolicy(
            tier: .companion16GB,
            attentionKVQuantization: .affine(bits: 4, groupSize: 64, compressionStart: 0),
            targetContextTokens: 4_096
        )
        let policy8Bit = HybridCachePolicy(
            tier: .workstation64GB,
            attentionKVQuantization: .affine(bits: 8, groupSize: 64, compressionStart: 0),
            targetContextTokens: 16_384
        )
        let policyGroup32 = HybridCachePolicy(
            tier: .companion16GB,
            attentionKVQuantization: .affine(bits: 4, groupSize: 32, compressionStart: 0),
            targetContextTokens: 4_096
        )
        let policyFullPrecision = HybridCachePolicy(
            tier: .workstation64GB,
            attentionKVQuantization: .fullPrecision,
            targetContextTokens: 16_384
        )

        let realized4BitHybrid: [any KVCache] = [
            MambaCache(),
            QuantizedKVCache(groupSize: 64, bits: 4)
        ]

        let audit = try policy4Bit.auditTopology(cache: realized4BitHybrid)
        #expect(audit.totalLayerCount == 2)
        #expect(audit.recurrentLayerCount == 1)
        #expect(audit.attentionLayerCount == 1)
        #expect(audit.activeOrPendingQuantizedAttentionLayers == 1)
        #expect(audit.allRecurrentLayersFullPrecision == true)
        #expect(audit.isHybrid == true)

        #expect(throws: HybridCacheError.attentionQuantizationMismatch(
            layerIndex: 1,
            expectedBits: 8,
            expectedGroupSize: 64,
            actualBits: 4,
            actualGroupSize: 64
        )) {
            _ = try policy8Bit.auditTopology(cache: realized4BitHybrid)
        }

        #expect(throws: HybridCacheError.attentionQuantizationMismatch(
            layerIndex: 1,
            expectedBits: 4,
            expectedGroupSize: 32,
            actualBits: 4,
            actualGroupSize: 64
        )) {
            _ = try policyGroup32.auditTopology(cache: realized4BitHybrid)
        }

        #expect(throws: HybridCacheError.attentionQuantizationMismatch(
            layerIndex: 1,
            expectedBits: nil,
            expectedGroupSize: nil,
            actualBits: 4,
            actualGroupSize: 64
        )) {
            _ = try policyFullPrecision.auditTopology(cache: realized4BitHybrid)
        }

        // validateLoadedPrefixCache rejects wrong layer count and wrong attention token offset.
        #expect(throws: HybridCacheError.layerCountMismatch(expected: 4, actual: 2)) {
            _ = try policy4Bit.validateLoadedPrefixCache(
                realized4BitHybrid,
                expectedLayerCount: 4,
                expectedTokenCount: 0
            )
        }
        #expect(throws: HybridCacheError.attentionOffsetMismatch(layerIndex: 1, expected: 128, actual: 0)) {
            _ = try policy4Bit.validateLoadedPrefixCache(
                realized4BitHybrid,
                expectedLayerCount: 2,
                expectedTokenCount: 128
            )
        }
    }

    @Test("PrefixSnapshotStore distinguishes .fullPrecision (.exact(nil)) from 4-bit snapshots and validates groupSize")
    func prefixSnapshotStoreRejectsFullPrecisionVsFourBitAndGroupSizeMismatch() throws {
        let tempDir = makeIsolatedTempDir()
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let store = PrefixSnapshotStore(directory: tempDir)
        let modelID = "mlx-community/Qwen3.5-9B-MLX-4bit"
        let fpFourBit = InferenceStaticPrefix(text: "4-bit snapshot").fingerprintHex
        let fpFullPrecision = InferenceStaticPrefix(text: "FP16 snapshot").fingerprintHex

        _ = try store.saveRawArtifact(
            weightsData: Data([0x04]),
            metadata: PrefixSnapshotMetadata(
                modelID: modelID,
                fingerprintHex: fpFourBit,
                tokenCount: 256,
                attentionKVBits: 4,
                kvGroupSize: 64
            )
        )
        _ = try store.saveRawArtifact(
            weightsData: Data([0x10]),
            metadata: PrefixSnapshotMetadata(
                modelID: modelID,
                fingerprintHex: fpFullPrecision,
                tokenCount: 256,
                attentionKVBits: nil,
                kvGroupSize: 64
            )
        )

        // Requesting .fullPrecision (.exact(nil)) MUST reject a 4-bit snapshot.
        #expect(throws: PrefixSnapshotError.kvQuantizationMismatch(expected: nil, actual: 4)) {
            _ = try store.loadMetadata(
                modelID: modelID,
                fingerprintHex: fpFourBit,
                expectedAttentionKVBits: .exact(nil)
            )
        }

        // Requesting 4-bit (.exact(4)) MUST reject a .fullPrecision snapshot.
        #expect(throws: PrefixSnapshotError.kvQuantizationMismatch(expected: 4, actual: nil)) {
            _ = try store.loadMetadata(
                modelID: modelID,
                fingerprintHex: fpFullPrecision,
                expectedAttentionKVBits: .exact(4)
            )
        }

        // Requesting mismatched groupSize MUST fail closed.
        #expect(throws: PrefixSnapshotError.kvGroupSizeMismatch(expected: 32, actual: 64)) {
            _ = try store.loadMetadata(
                modelID: modelID,
                fingerprintHex: fpFourBit,
                expectedAttentionKVBits: .exact(4),
                expectedKVGroupSize: 32
            )
        }

        // Matching .fullPrecision (.exact(nil)) succeeds.
        let loadedFP16 = try #require(
            try store.loadMetadata(
                modelID: modelID,
                fingerprintHex: fpFullPrecision,
                expectedAttentionKVBits: .exact(nil),
                expectedKVGroupSize: 64
            )
        )
        #expect(loadedFP16.attentionKVBits == nil)
        #expect(loadedFP16.kvGroupSize == 64)
    }

    private func makeIsolatedTempDir() -> URL {
        FileManager.default.temporaryDirectory
            .appendingPathComponent("endymion-prefix-store-tests-\(UUID().uuidString)", isDirectory: true)
    }
}
