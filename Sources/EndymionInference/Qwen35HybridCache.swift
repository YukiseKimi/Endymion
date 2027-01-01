import CryptoKit
import Foundation
import MLX
import MLXLMCommon

// MARK: - Asymmetric Hybrid Cache Policy (Qwen 3.5 Gated DeltaNet + Full Attention)

/// Quantization setting applied strictly to full-attention KV layers.
///
/// Qwen 3.5 uses a 3:1 hybrid architecture where 3/4 layers are Gated DeltaNet recurrent
/// states (`MambaCache` / `ArraysCache`) and 1/4 are full softmax attention (`KVCacheSimple`).
/// Quantizing recurrent states degrades math/CS reasoning, so Endymion quantizes ONLY the
/// full-attention KV layers and leaves every recurrent state in FP16/BF16.
public enum AttentionKVQuantization: Sendable, Equatable, Hashable, Codable {
    case fullPrecision
    case affine(bits: Int, groupSize: Int = 64, compressionStart: Int = 0)

    public var bits: Int? {
        switch self {
        case .fullPrecision: nil
        case .affine(let bits, _, _): bits
        }
    }

    public var groupSize: Int {
        switch self {
        case .fullPrecision: 64
        case .affine(_, let groupSize, _): groupSize
        }
    }

    public var compressionStart: Int {
        switch self {
        case .fullPrecision: 0
        case .affine(_, _, let compressionStart): compressionStart
        }
    }
}

/// Errors raised when hybrid cache invariants or configuration validation fail.
public enum HybridCacheError: Error, LocalizedError, Sendable, Equatable {
    case recurrentStateQuantized(layerIndex: Int)
    case unsupportedAttentionBitWidth(Int)
    case attentionQuantizationMismatch(
        layerIndex: Int,
        expectedBits: Int?,
        expectedGroupSize: Int?,
        actualBits: Int?,
        actualGroupSize: Int?
    )
    case layerCountMismatch(expected: Int, actual: Int)
    case attentionOffsetMismatch(layerIndex: Int, expected: Int, actual: Int)

    public var errorDescription: String? {
        switch self {
        case .recurrentStateQuantized(let layerIndex):
            return "Hybrid cache invariant violated: recurrent Gated DeltaNet layer \(layerIndex) must never be quantized."
        case .unsupportedAttentionBitWidth(let bits):
            return "Unsupported full-attention KV quantization bit width: \(bits)."
        case .attentionQuantizationMismatch(let layerIndex, let expectedBits, let expectedGroupSize, let actualBits, let actualGroupSize):
            return "Attention layer \(layerIndex) quantization mismatch: expected bits=\(String(describing: expectedBits)) groupSize=\(String(describing: expectedGroupSize)), found bits=\(String(describing: actualBits)) groupSize=\(String(describing: actualGroupSize))."
        case .layerCountMismatch(let expected, let actual):
            return "Loaded cache layer count mismatch: expected \(expected), found \(actual)."
        case .attentionOffsetMismatch(let layerIndex, let expected, let actual):
            return "Attention layer \(layerIndex) token offset mismatch: expected \(expected), found \(actual)."
        }
    }
}

/// Audit summary proving asymmetric Qwen 3.5 hybrid cache invariants over a realized or planned cache.
public struct HybridCacheTopologyAudit: Sendable, Equatable {
    public let totalLayerCount: Int
    public let recurrentLayerCount: Int
    public let attentionLayerCount: Int
    public let activeOrPendingQuantizedAttentionLayers: Int
    public let allRecurrentLayersFullPrecision: Bool

    public init(
        totalLayerCount: Int,
        recurrentLayerCount: Int,
        attentionLayerCount: Int,
        activeOrPendingQuantizedAttentionLayers: Int,
        allRecurrentLayersFullPrecision: Bool
    ) {
        self.totalLayerCount = totalLayerCount
        self.recurrentLayerCount = recurrentLayerCount
        self.attentionLayerCount = attentionLayerCount
        self.activeOrPendingQuantizedAttentionLayers = activeOrPendingQuantizedAttentionLayers
        self.allRecurrentLayersFullPrecision = allRecurrentLayersFullPrecision
    }

    public var isHybrid: Bool {
        recurrentLayerCount > 0 && attentionLayerCount > 0
    }
}

/// Selects hardware-aware asymmetric quantization for Qwen 3.5's hybrid cache.
///
/// - **16 GB companion (M4 Mac mini):** 4-bit affine quantization on full-attention KV layers;
///   Gated DeltaNet recurrent states stay in FP16/BF16.
/// - **24–48 GB mid-memory & 64 GB workstation (M1 Max):** 8-bit affine quantization on
///   full-attention KV layers; Gated DeltaNet recurrent states stay in FP16/BF16.
///
/// Important `mlx-swift-lm` invariant: `KVCacheConfiguration.capacity` is deliberately left
/// `nil` whenever affine quantization is enabled because setting a rotating `capacity` forces
/// `RotatingKVCache`, which `mlx-swift-lm` does not affine-quantize (`KVCacheTree.supports`
/// returns `false` for `.rotating` under `.affine`). Context length is bounded at the
/// orchestrator/watchdog layer instead.
public struct HybridCachePolicy: Sendable, Equatable, Codable {
    public let tier: HardwareTier
    public let attentionKVQuantization: AttentionKVQuantization
    /// Always `true` for Qwen 3.5: Gated DeltaNet (`MambaCache` / `ArraysCache`) stays FP16/BF16.
    public let preserveRecurrentStatesInFullPrecision: Bool
    public let targetContextTokens: Int

    public init(
        tier: HardwareTier,
        attentionKVQuantization: AttentionKVQuantization,
        targetContextTokens: Int
    ) {
        self.tier = tier
        self.attentionKVQuantization = attentionKVQuantization
        self.preserveRecurrentStatesInFullPrecision = true
        self.targetContextTokens = max(512, targetContextTokens)
    }

    /// Resolves the tuned asymmetric hybrid cache policy for a detected ``HardwareProfile``.
    public static func forProfile(_ profile: HardwareProfile) -> HybridCachePolicy {
        switch profile.tier {
        case .companion16GB:
            return HybridCachePolicy(
                tier: .companion16GB,
                attentionKVQuantization: .affine(bits: 4, groupSize: 64, compressionStart: 0),
                targetContextTokens: profile.targetContextTokens
            )
        case .midMemory:
            return HybridCachePolicy(
                tier: .midMemory,
                attentionKVQuantization: .affine(bits: 8, groupSize: 64, compressionStart: 0),
                targetContextTokens: profile.targetContextTokens
            )
        case .workstation64GB:
            return HybridCachePolicy(
                tier: .workstation64GB,
                attentionKVQuantization: .affine(bits: 8, groupSize: 64, compressionStart: 0),
                targetContextTokens: profile.targetContextTokens
            )
        }
    }

    public var attentionKVBits: Int? {
        attentionKVQuantization.bits
    }

    public var kvGroupSize: Int {
        attentionKVQuantization.groupSize
    }

    public var quantizedKVStart: Int {
        attentionKVQuantization.compressionStart
    }

    /// Stable canonical tag capturing attention KV quantization precision, group size, and start step.
    public var quantizationTag: String {
        switch attentionKVQuantization {
        case .fullPrecision:
            return "fp16"
        case .affine(let bits, let groupSize, let compressionStart):
            return "affine-\(bits)b-g\(groupSize)-s\(compressionStart)"
        }
    }

    /// Builds the `mlx-swift-lm` ``KVCacheConfiguration`` that quantizes ONLY full-attention
    /// `KVCacheSimple` layers while leaving `MambaCache` / `ArraysCache` recurrent states untouched.
    public func makeKVCacheConfiguration() throws -> KVCacheConfiguration {
        let strategy: KVCacheConfiguration.Strategy
        switch attentionKVQuantization {
        case .fullPrecision:
            strategy = .fullPrecision
        case .affine(let bits, let groupSize, let compressionStart):
            do {
                let affine = try AffineKVCacheConfiguration(
                    bits: bits,
                    groupSize: groupSize,
                    compressionStart: compressionStart
                )
                strategy = .affine(affine)
            } catch KVCacheConfigurationError.invalidAffineBits(let badBits) {
                throw HybridCacheError.unsupportedAttentionBitWidth(badBits)
            }
        }

        // Leave `capacity: nil` so full-attention layers allocate `KVCacheSimple` (quantizable)
        // rather than `RotatingKVCache`, and use `.allowPartial` so 3:1 hybrid models whose
        // recurrent `MambaCache` layers report `.notApplicable` always validate cleanly.
        return KVCacheConfiguration(
            capacity: nil,
            strategy: strategy,
            compatibility: .allowPartial,
            rewind: nil
        )
    }

    /// Builds `GenerateParameters` wired with this policy's typed `kvCache` configuration
    /// (without setting conflicting legacy `kvBits`/`maxKVSize` fields).
    public func makeGenerateParameters(
        maxTokens: Int?,
        temperature: Float,
        toolCallPolicy: ToolCallPolicy = ToolCallPolicy(
            recovery: .conservative,
            validation: .strict
        )
    ) throws -> GenerateParameters {
        GenerateParameters(
            maxTokens: maxTokens,
            kvCache: try makeKVCacheConfiguration(),
            temperature: temperature,
            toolCallPolicy: toolCallPolicy
        )
    }

    /// Audits a cache array to verify that every recurrent (`MambaCache` / `ArraysCache`) layer
    /// remains strictly unquantized while full-attention layers strictly match `attentionKVQuantization`
    /// (including `QuantizedKVCache.bits` and `QuantizedKVCache.groupSize`).
    public func auditTopology(cache: [any KVCache]) throws -> HybridCacheTopologyAudit {
        let configuration = try makeKVCacheConfiguration()
        let report = kvCacheRuntimeReport(cache: cache, configuration: configuration)
        let leafCaches = Self.flattenLeaves(cache)

        var recurrentCount = 0
        var attentionCount = 0
        var quantizedOrPendingAttentionCount = 0
        var allRecurrentUnquantized = true

        for (index, layer) in report.layers.enumerated() {
            let concreteLeaf: (any KVCache)? = index < leafCaches.count ? leafCaches[index] : nil

            if layer.kind == .stateSpace {
                recurrentCount += 1
                let isUnquantized = layer.state == .notApplicable
                    && layer.resolvedStrategy == nil
                    && layer.reason == .nonAttentionState
                    && !(concreteLeaf is QuantizedKVCache)
                if !isUnquantized {
                    allRecurrentUnquantized = false
                    throw HybridCacheError.recurrentStateQuantized(layerIndex: index)
                }
            } else if layer.kind.isAttention {
                attentionCount += 1
                if let quantized = concreteLeaf as? QuantizedKVCache {
                    switch attentionKVQuantization {
                    case .fullPrecision:
                        throw HybridCacheError.attentionQuantizationMismatch(
                            layerIndex: index,
                            expectedBits: nil,
                            expectedGroupSize: nil,
                            actualBits: quantized.bits,
                            actualGroupSize: quantized.groupSize
                        )
                    case .affine(let expectedBits, let expectedGroupSize, _):
                        guard quantized.bits == expectedBits,
                              quantized.groupSize == expectedGroupSize
                        else {
                            throw HybridCacheError.attentionQuantizationMismatch(
                                layerIndex: index,
                                expectedBits: expectedBits,
                                expectedGroupSize: expectedGroupSize,
                                actualBits: quantized.bits,
                                actualGroupSize: quantized.groupSize
                            )
                        }
                    }
                }
                let isAffineTarget = configuration.strategy.identifier == .affine
                    && (layer.state == .active || layer.state == .pending)
                if isAffineTarget {
                    quantizedOrPendingAttentionCount += 1
                }
            }
        }

        return HybridCacheTopologyAudit(
            totalLayerCount: report.layers.count,
            recurrentLayerCount: recurrentCount,
            attentionLayerCount: attentionCount,
            activeOrPendingQuantizedAttentionLayers: quantizedOrPendingAttentionCount,
            allRecurrentLayersFullPrecision: allRecurrentUnquantized
        )
    }

    /// Validates a reloaded prefix cache snapshot against the model's expected layer count,
    /// asymmetric quantization policy (`bits`, `groupSize`, FP16 recurrent states), and
    /// full-attention token offset before handing it to generation.
    @discardableResult
    public func validateLoadedPrefixCache(
        _ cache: [any KVCache],
        expectedLayerCount: Int,
        expectedTokenCount: Int
    ) throws -> HybridCacheTopologyAudit {
        guard cache.count == expectedLayerCount else {
            throw HybridCacheError.layerCountMismatch(
                expected: expectedLayerCount,
                actual: cache.count
            )
        }
        let audit = try auditTopology(cache: cache)
        let leafCaches = Self.flattenLeaves(cache)
        for (index, leaf) in leafCaches.enumerated() {
            if leaf is MambaCache || leaf is ArraysCache {
                continue
            }
            guard leaf.offset == expectedTokenCount else {
                throw HybridCacheError.attentionOffsetMismatch(
                    layerIndex: index,
                    expected: expectedTokenCount,
                    actual: leaf.offset
                )
            }
        }
        return audit
    }

    private static func flattenLeaves(_ cache: [any KVCache]) -> [any KVCache] {
        var result: [any KVCache] = []
        for entry in cache {
            if let list = entry as? CacheList {
                list.mapChildren { child in
                    result.append(child)
                    return child
                }
            } else {
                result.append(entry)
            }
        }
        return result
    }

    /// Applies asymmetric quantization strictly to eligible full-attention layers in `cache`
    /// and verifies no recurrent layer (`MambaCache` / `ArraysCache`) was altered.
    @discardableResult
    public func applyToAttentionLayersOnly(cache: inout [any KVCache]) throws -> KVCacheApplicationResult {
        let recurrentIndicesBefore = Set(
            cache.enumerated().compactMap { index, layer -> Int? in
                (layer is MambaCache || layer is ArraysCache) ? index : nil
            }
        )

        let configuration = try makeKVCacheConfiguration()
        let result = try applyKVCacheConfiguration(cache: &cache, configuration: configuration)

        for index in recurrentIndicesBefore {
            guard index < cache.count,
                  (cache[index] is MambaCache || cache[index] is ArraysCache),
                  !(cache[index] is QuantizedKVCache)
            else {
                throw HybridCacheError.recurrentStateQuantized(layerIndex: index)
            }
        }
        return result
    }
}

// MARK: - Immutable Prefix Token Boundary Helper

/// Pure-Swift token-boundary helper used by ``Qwen35Engine`` to determine the exact invariant
/// token prefix shared by `[system + tools]` across distinct user prompts and thinking modes.
public enum PrefixTokenBoundary {
    /// Returns the longest common prefix across all non-empty probe token sequences.
    public static func longestCommonPrefix(_ sequences: [[Int]]) -> [Int] {
        guard let first = sequences.first, !first.isEmpty else {
            return []
        }
        var prefixLength = first.count
        for sequence in sequences.dropFirst() {
            let maxPossible = min(prefixLength, sequence.count)
            var matched = 0
            while matched < maxPossible && first[matched] == sequence[matched] {
                matched += 1
            }
            prefixLength = matched
            if prefixLength == 0 {
                return []
            }
        }
        return Array(first.prefix(prefixLength))
    }
}

// MARK: - Immutable Static Prefix Snapshot Store (.safetensors + sidecar JSON)

/// Explicit attention-KV quantization expectation when validating persisted prefix snapshots.
///
/// Distinguishes "don't check KV bits" (`.any`) from "must be full-precision FP16" (`.exact(nil)`)
/// and "must be N-bit affine quantized" (`.exact(4)` / `.exact(8)`).
public enum KVBitsExpectation: Sendable, Equatable, Hashable {
    case any
    case exact(Int?)
}

/// Sidecar metadata validating that a persisted `.safetensors` prefix cache matches
/// the exact model, immutable static prefix fingerprint, and attention KV precision.
public struct PrefixSnapshotMetadata: Sendable, Codable, Equatable {
    public let modelID: String
    public let fingerprintHex: String
    public let tokenCount: Int
    public let createdAt: Date
    public let attentionKVBits: Int?
    public let kvGroupSize: Int?
    public let prefixTokenIDs: [Int]?

    public init(
        modelID: String,
        fingerprintHex: String,
        tokenCount: Int,
        createdAt: Date = Date(),
        attentionKVBits: Int? = nil,
        kvGroupSize: Int? = nil,
        prefixTokenIDs: [Int]? = nil
    ) {
        self.modelID = modelID
        self.fingerprintHex = fingerprintHex
        self.tokenCount = tokenCount
        self.createdAt = createdAt
        self.attentionKVBits = attentionKVBits
        self.kvGroupSize = kvGroupSize
        self.prefixTokenIDs = prefixTokenIDs
    }

    enum CodingKeys: String, CodingKey {
        case modelID = "model_id"
        case fingerprintHex = "fingerprint_hex"
        case tokenCount = "token_count"
        case createdAt = "created_at"
        case attentionKVBits = "attention_kv_bits"
        case kvGroupSize = "kv_group_size"
        case prefixTokenIDs = "prefix_token_ids"
    }
}

/// Typed validation errors raised when a persisted prefix snapshot fails integrity checks.
public enum PrefixSnapshotError: Error, LocalizedError, Sendable, Equatable {
    case invalidKey(detail: String)
    case corruptMetadata(detail: String)
    case missingWeightsFile(URL)
    case modelIDMismatch(expected: String, actual: String)
    case fingerprintMismatch(expected: String, actual: String)
    case kvQuantizationMismatch(expected: Int?, actual: Int?)
    case kvGroupSizeMismatch(expected: Int?, actual: Int?)
    case tokenCountMismatch(expected: Int, actual: Int)
    case invalidTokenCount(Int)

    public var errorDescription: String? {
        switch self {
        case .invalidKey(let detail):
            return "Invalid prefix snapshot key: \(detail)."
        case .corruptMetadata(let detail):
            return "Corrupt prefix snapshot sidecar metadata: \(detail)."
        case .missingWeightsFile(let url):
            return "Prefix snapshot weights file is missing at '\(url.path)'."
        case .modelIDMismatch(let expected, let actual):
            return "Prefix snapshot model ID mismatch: expected '\(expected)', found '\(actual)'."
        case .fingerprintMismatch(let expected, let actual):
            return "Prefix snapshot fingerprint mismatch: expected '\(expected)', found '\(actual)'."
        case .kvQuantizationMismatch(let expected, let actual):
            return "Prefix snapshot KV quantization mismatch: expected \(String(describing: expected)), found \(String(describing: actual))."
        case .kvGroupSizeMismatch(let expected, let actual):
            return "Prefix snapshot KV group size mismatch: expected \(String(describing: expected)), found \(String(describing: actual))."
        case .tokenCountMismatch(let expected, let actual):
            return "Prefix snapshot token count mismatch between sidecar and safetensors metadata: expected \(expected), found \(actual)."
        case .invalidTokenCount(let count):
            return "Prefix snapshot token count must be positive (found \(count))."
        }
    }
}

/// Persists and validates immutable `.safetensors` prefix snapshots keyed by
/// `(modelID, staticPrefixFingerprintHex)` alongside a sidecar `.meta.json` file.
///
/// Refuses to load or reuse any snapshot whose sidecar or embedded metadata disagrees on
/// `modelID`, `fingerprintHex`, `tokenCount`, `attentionKVBits`, or `kvGroupSize`, and
/// writes atomically so interrupted saves never leave partial `.safetensors` files behind.
public struct PrefixSnapshotStore: Sendable {
    public let directory: URL

    public static let embeddedModelIDKey = "endymion_model_id"
    public static let embeddedFingerprintKey = "endymion_fingerprint_hex"
    public static let embeddedTokenCountKey = "endymion_token_count"
    public static let embeddedAttentionKVBitsKey = "endymion_attention_kv_bits"
    public static let embeddedKVGroupSizeKey = "endymion_kv_group_size"

    public init(directory: URL = PrefixSnapshotStore.defaultCacheDirectory()) {
        self.directory = directory
    }

    public static func defaultCacheDirectory() -> URL {
        let base = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask).first
            ?? FileManager.default.temporaryDirectory
        return base
            .appendingPathComponent("Endymion", isDirectory: true)
            .appendingPathComponent("PrefixSnapshots", isDirectory: true)
    }

    /// Deterministic collision-resistant filename stem for `(modelID, fingerprintHex)`.
    public func snapshotKey(modelID: String, fingerprintHex: String) -> String {
        let digest = SHA256.hash(data: Data("\(modelID)\n\(fingerprintHex)".utf8))
        return digest.map { String(format: "%02x", $0) }.joined()
    }

    public func weightsURL(modelID: String, fingerprintHex: String) -> URL {
        let stem = snapshotKey(modelID: modelID, fingerprintHex: fingerprintHex)
        return directory.appendingPathComponent("\(stem).safetensors", isDirectory: false)
    }

    public func metadataURL(modelID: String, fingerprintHex: String) -> URL {
        let stem = snapshotKey(modelID: modelID, fingerprintHex: fingerprintHex)
        return directory.appendingPathComponent("\(stem).meta.json", isDirectory: false)
    }

    /// Validates sidecar metadata and weights presence for `(modelID, fingerprintHex)`.
    ///
    /// Returns `nil` only on a clean cache miss (neither weights nor metadata file exists).
    /// Throws ``PrefixSnapshotError`` if metadata is corrupt, missing, or mismatched.
    public func loadMetadata(
        modelID: String,
        fingerprintHex: String,
        expectedAttentionKVBits: KVBitsExpectation = .any,
        expectedKVGroupSize: Int? = nil
    ) throws -> PrefixSnapshotMetadata? {
        try validateKey(modelID: modelID, fingerprintHex: fingerprintHex)

        let fm = FileManager.default
        let metaFile = metadataURL(modelID: modelID, fingerprintHex: fingerprintHex)
        let weightsFile = weightsURL(modelID: modelID, fingerprintHex: fingerprintHex)

        let metaExists = fm.fileExists(atPath: metaFile.path)
        let weightsExists = fm.fileExists(atPath: weightsFile.path)

        if !metaExists && !weightsExists {
            return nil
        }
        guard metaExists else {
            throw PrefixSnapshotError.corruptMetadata(
                detail: "Missing sidecar metadata file for '\(weightsFile.lastPathComponent)'"
            )
        }
        guard weightsExists else {
            throw PrefixSnapshotError.missingWeightsFile(weightsFile)
        }

        let metadataData: Data
        do {
            metadataData = try Data(contentsOf: metaFile)
        } catch {
            throw PrefixSnapshotError.corruptMetadata(detail: error.localizedDescription)
        }

        let metadata: PrefixSnapshotMetadata
        do {
            metadata = try Self.makeJSONDecoder().decode(PrefixSnapshotMetadata.self, from: metadataData)
        } catch {
            throw PrefixSnapshotError.corruptMetadata(detail: error.localizedDescription)
        }

        guard metadata.modelID == modelID else {
            throw PrefixSnapshotError.modelIDMismatch(expected: modelID, actual: metadata.modelID)
        }
        guard metadata.fingerprintHex == fingerprintHex else {
            throw PrefixSnapshotError.fingerprintMismatch(
                expected: fingerprintHex,
                actual: metadata.fingerprintHex
            )
        }
        guard metadata.tokenCount > 0 else {
            throw PrefixSnapshotError.invalidTokenCount(metadata.tokenCount)
        }

        switch expectedAttentionKVBits {
        case .any:
            break
        case .exact(let expectedBits):
            guard metadata.attentionKVBits == expectedBits else {
                throw PrefixSnapshotError.kvQuantizationMismatch(
                    expected: expectedBits,
                    actual: metadata.attentionKVBits
                )
            }
        }

        if let expectedKVGroupSize, metadata.kvGroupSize != expectedKVGroupSize {
            throw PrefixSnapshotError.kvGroupSizeMismatch(
                expected: expectedKVGroupSize,
                actual: metadata.kvGroupSize
            )
        }

        return metadata
    }

    /// Atomically saves a real MLX ``PromptCacheSnapshot`` (`.safetensors`) and its sidecar JSON.
    @discardableResult
    public func save(
        snapshot: PromptCacheSnapshot,
        metadata: PrefixSnapshotMetadata
    ) throws -> URL {
        try validateMetadataForSave(metadata)
        try ensureDirectoryExists()

        let destinationWeights = weightsURL(
            modelID: metadata.modelID,
            fingerprintHex: metadata.fingerprintHex
        )
        let destinationMeta = metadataURL(
            modelID: metadata.modelID,
            fingerprintHex: metadata.fingerprintHex
        )

        // MLX `save(arrays:url:)` inspects the `.safetensors` extension, so the temp file keeps it.
        let tempWeights = directory.appendingPathComponent(
            ".tmp-\(UUID().uuidString).safetensors",
            isDirectory: false
        )
        defer { try? FileManager.default.removeItem(at: tempWeights) }

        var embeddedMetadata = snapshot.metadata
        embeddedMetadata[Self.embeddedModelIDKey] = metadata.modelID
        embeddedMetadata[Self.embeddedFingerprintKey] = metadata.fingerprintHex
        embeddedMetadata[Self.embeddedTokenCountKey] = String(metadata.tokenCount)
        embeddedMetadata[Self.embeddedAttentionKVBitsKey] = metadata.attentionKVBits.map(String.init) ?? "fp16"
        if let groupSize = metadata.kvGroupSize {
            embeddedMetadata[Self.embeddedKVGroupSizeKey] = String(groupSize)
        }

        try savePromptCache(
            url: tempWeights,
            cache: snapshot.cache,
            metadata: embeddedMetadata,
            state: snapshot.state
        )
        try Self.atomicReplace(destination: destinationWeights, withTempFile: tempWeights)

        let encodedMeta = try Self.makeJSONEncoder().encode(metadata)
        try encodedMeta.write(to: destinationMeta, options: .atomic)

        return destinationWeights
    }

    /// Atomically saves raw snapshot bytes and sidecar metadata.
    ///
    /// Used by pure-Swift tests to verify atomic persistence, key validation, and corruption
    /// rejection without allocating MLX Metal buffers.
    @discardableResult
    public func saveRawArtifact(
        weightsData: Data,
        metadata: PrefixSnapshotMetadata
    ) throws -> URL {
        try validateMetadataForSave(metadata)
        try ensureDirectoryExists()

        let destinationWeights = weightsURL(
            modelID: metadata.modelID,
            fingerprintHex: metadata.fingerprintHex
        )
        let destinationMeta = metadataURL(
            modelID: metadata.modelID,
            fingerprintHex: metadata.fingerprintHex
        )

        let tempWeights = directory.appendingPathComponent(
            ".tmp-\(UUID().uuidString).safetensors",
            isDirectory: false
        )
        defer { try? FileManager.default.removeItem(at: tempWeights) }

        try weightsData.write(to: tempWeights, options: .atomic)
        try Self.atomicReplace(destination: destinationWeights, withTempFile: tempWeights)

        let encodedMeta = try Self.makeJSONEncoder().encode(metadata)
        try encodedMeta.write(to: destinationMeta, options: .atomic)

        return destinationWeights
    }

    /// Validates sidecar metadata and loads the persisted MLX ``PromptCacheSnapshot`` from disk.
    ///
    /// Returns `nil` on a clean miss. Throws ``PrefixSnapshotError`` on any metadata mismatch,
    /// missing weights file, or corruption.
    public func loadPromptCache(
        modelID: String,
        fingerprintHex: String,
        expectedAttentionKVBits: KVBitsExpectation = .any,
        expectedKVGroupSize: Int? = nil
    ) throws -> (snapshot: PromptCacheSnapshot, metadata: PrefixSnapshotMetadata)? {
        guard let metadata = try loadMetadata(
            modelID: modelID,
            fingerprintHex: fingerprintHex,
            expectedAttentionKVBits: expectedAttentionKVBits,
            expectedKVGroupSize: expectedKVGroupSize
        ) else {
            return nil
        }

        let weightsFile = weightsURL(modelID: modelID, fingerprintHex: fingerprintHex)
        let snapshot = try loadPromptCacheSnapshot(url: weightsFile)

        if let embeddedModel = snapshot.metadata[Self.embeddedModelIDKey],
           embeddedModel != modelID
        {
            throw PrefixSnapshotError.modelIDMismatch(expected: modelID, actual: embeddedModel)
        }
        if let embeddedFingerprint = snapshot.metadata[Self.embeddedFingerprintKey],
           embeddedFingerprint != fingerprintHex
        {
            throw PrefixSnapshotError.fingerprintMismatch(
                expected: fingerprintHex,
                actual: embeddedFingerprint
            )
        }
        if let rawTokenCount = snapshot.metadata[Self.embeddedTokenCountKey] {
            guard let embeddedCount = Int(rawTokenCount) else {
                throw PrefixSnapshotError.corruptMetadata(
                    detail: "Invalid embedded token count '\(rawTokenCount)'"
                )
            }
            guard embeddedCount == metadata.tokenCount else {
                throw PrefixSnapshotError.tokenCountMismatch(
                    expected: metadata.tokenCount,
                    actual: embeddedCount
                )
            }
        }
        if let rawBits = snapshot.metadata[Self.embeddedAttentionKVBitsKey] {
            let embeddedBits: Int?
            if rawBits == "fp16" {
                embeddedBits = nil
            } else if let parsed = Int(rawBits) {
                embeddedBits = parsed
            } else {
                throw PrefixSnapshotError.corruptMetadata(
                    detail: "Invalid embedded attention KV bits '\(rawBits)'"
                )
            }
            if case .exact(let expectedBits) = expectedAttentionKVBits,
               embeddedBits != expectedBits
            {
                throw PrefixSnapshotError.kvQuantizationMismatch(
                    expected: expectedBits,
                    actual: embeddedBits
                )
            }
            guard embeddedBits == metadata.attentionKVBits else {
                throw PrefixSnapshotError.kvQuantizationMismatch(
                    expected: metadata.attentionKVBits,
                    actual: embeddedBits
                )
            }
        }
        if let rawGroupSize = snapshot.metadata[Self.embeddedKVGroupSizeKey] {
            guard let embeddedGroupSize = Int(rawGroupSize) else {
                throw PrefixSnapshotError.corruptMetadata(
                    detail: "Invalid embedded KV group size '\(rawGroupSize)'"
                )
            }
            if let expectedKVGroupSize, embeddedGroupSize != expectedKVGroupSize {
                throw PrefixSnapshotError.kvGroupSizeMismatch(
                    expected: expectedKVGroupSize,
                    actual: embeddedGroupSize
                )
            }
            if let metaGroupSize = metadata.kvGroupSize, embeddedGroupSize != metaGroupSize {
                throw PrefixSnapshotError.kvGroupSizeMismatch(
                    expected: metaGroupSize,
                    actual: embeddedGroupSize
                )
            }
        }

        return (snapshot, metadata)
    }

    /// Removes both the `.safetensors` weights file and `.meta.json` sidecar for a key (idempotent).
    public func removeSnapshot(modelID: String, fingerprintHex: String) throws {
        let fm = FileManager.default
        let weights = weightsURL(modelID: modelID, fingerprintHex: fingerprintHex)
        let meta = metadataURL(modelID: modelID, fingerprintHex: fingerprintHex)

        if fm.fileExists(atPath: weights.path) {
            try fm.removeItem(at: weights)
        }
        if fm.fileExists(atPath: meta.path) {
            try fm.removeItem(at: meta)
        }
    }

    /// Removes every `.safetensors` and `.meta.json` snapshot inside ``directory``.
    public func removeAllSnapshots() throws {
        let fm = FileManager.default
        guard fm.fileExists(atPath: directory.path) else { return }
        let items = try fm.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)
        for item in items {
            let name = item.lastPathComponent
            if name.hasSuffix(".safetensors") || name.hasSuffix(".meta.json") {
                try fm.removeItem(at: item)
            }
        }
    }

    /// Removes snapshots whose sidecar `createdAt` is strictly earlier than `cutoff`,
    /// returning the count of removed snapshot pairs.
    @discardableResult
    public func pruneSnapshots(olderThan cutoff: Date) throws -> Int {
        let fm = FileManager.default
        guard fm.fileExists(atPath: directory.path) else { return 0 }
        let decoder = Self.makeJSONDecoder()
        let items = try fm.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)
        var removedCount = 0

        for item in items where item.lastPathComponent.hasSuffix(".meta.json") {
            let stem = String(item.lastPathComponent.dropLast(".meta.json".count))
            let weights = directory.appendingPathComponent("\(stem).safetensors", isDirectory: false)
            if let data = try? Data(contentsOf: item),
               let meta = try? decoder.decode(PrefixSnapshotMetadata.self, from: data),
               meta.createdAt < cutoff
            {
                try? fm.removeItem(at: item)
                try? fm.removeItem(at: weights)
                removedCount += 1
            }
        }
        return removedCount
    }

    /// Lists all valid snapshot sidecar metadata entries currently in ``directory``.
    public func listSnapshots() throws -> [PrefixSnapshotMetadata] {
        let fm = FileManager.default
        guard fm.fileExists(atPath: directory.path) else { return [] }
        let decoder = Self.makeJSONDecoder()
        let items = try fm.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)
        var results: [PrefixSnapshotMetadata] = []
        for item in items where item.lastPathComponent.hasSuffix(".meta.json") {
            if let data = try? Data(contentsOf: item),
               let meta = try? decoder.decode(PrefixSnapshotMetadata.self, from: data)
            {
                results.append(meta)
            }
        }
        return results.sorted { $0.createdAt > $1.createdAt }
    }

    // MARK: - Private Helpers

    private func ensureDirectoryExists() throws {
        try FileManager.default.createDirectory(
            at: directory,
            withIntermediateDirectories: true,
            attributes: [.posixPermissions: 0o700]
        )
    }

    private func validateKey(modelID: String, fingerprintHex: String) throws {
        if modelID.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            throw PrefixSnapshotError.invalidKey(detail: "modelID must not be empty")
        }
        if fingerprintHex.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            throw PrefixSnapshotError.invalidKey(detail: "fingerprintHex must not be empty")
        }
    }

    private func validateMetadataForSave(_ metadata: PrefixSnapshotMetadata) throws {
        try validateKey(modelID: metadata.modelID, fingerprintHex: metadata.fingerprintHex)
        guard metadata.tokenCount > 0 else {
            throw PrefixSnapshotError.invalidTokenCount(metadata.tokenCount)
        }
    }

    private static func atomicReplace(destination: URL, withTempFile tempFile: URL) throws {
        let fm = FileManager.default
        if fm.fileExists(atPath: destination.path) {
            _ = try fm.replaceItemAt(
                destination,
                withItemAt: tempFile,
                backupItemName: nil,
                options: [.usingNewMetadataOnly]
            )
        } else {
            try fm.moveItem(at: tempFile, to: destination)
        }
    }

    private static func makeJSONEncoder() -> JSONEncoder {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        encoder.dateEncodingStrategy = .custom { date, encoder in
            var container = encoder.singleValueContainer()
            try container.encode(
                date.formatted(Date.ISO8601FormatStyle(includingFractionalSeconds: true))
            )
        }
        return encoder
    }

    private static func makeJSONDecoder() -> JSONDecoder {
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
}
