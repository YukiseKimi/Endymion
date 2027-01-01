import Accelerate
import Foundation
import HuggingFace
import MLX
import MLXEmbedders
import MLXHuggingFace
import MLXLMCommon
import Tokenizers

// MARK: - Embedding Protocol & Errors

/// Decoupled embedding provider contract so pure RAG indexing, quantization, and hybrid search
/// remain 100% testable headlessly without loading Metal weights.
public protocol TextEmbeddingProvider: Sendable {
    /// Fixed embedding vector dimension produced by this provider.
    var dimension: Int { get }

    /// Embeds a batch of texts into FP32 vectors of length `dimension`.
    func embed(texts: [String]) async throws -> [[Float]]

    /// Releases any loaded model weights and allocator caches immediately.
    func unload() async
}

public extension TextEmbeddingProvider {
    /// Convenience helper for embedding a single text string.
    func embed(text: String) async throws -> [Float] {
        let vectors = try await embed(texts: [text])
        guard let first = vectors.first else {
            throw EmbeddingError.emptyResult
        }
        return first
    }
}

/// Typed errors thrown by `TextEmbeddingProvider` implementations and embedding pipelines.
public enum EmbeddingError: Error, LocalizedError, Sendable, Equatable {
    case invalidDimension(Int)
    case emptyResult
    case dimensionMismatch(expected: Int, actual: Int)
    case outputCountMismatch(expected: Int, actual: Int)

    public var errorDescription: String? {
        switch self {
        case .invalidDimension(let dim):
            return "Embedding dimension must be positive (got \(dim))."
        case .emptyResult:
            return "Embedding provider returned no vectors for a non-empty request."
        case .dimensionMismatch(let expected, let actual):
            return "Embedding vector dimension mismatch: expected \(expected), got \(actual)."
        case .outputCountMismatch(let expected, let actual):
            return "Embedding batch count mismatch: expected \(expected) vectors, got \(actual)."
        }
    }
}

// MARK: - Pure-Swift Deterministic Offline Fallback / Test Embedder

/// Lightweight, zero-weight pure-Swift embedder using deterministic FNV-1a signed feature hashing
/// over word unigrams, word bigrams, and character trigrams, L2-normalized via `Accelerate`.
///
/// Produces identical vectors across launches and platforms without touching Metal or the network,
/// making it ideal for fast headless tests and zero-weight offline fallback mode.
public struct DeterministicHashEmbedder: TextEmbeddingProvider, Sendable, Equatable {
    public static let defaultDimension = 384

    public let dimension: Int

    public init(dimension: Int = DeterministicHashEmbedder.defaultDimension) {
        self.dimension = max(16, dimension)
    }

    public func embed(texts: [String]) async throws -> [[Float]] {
        guard !texts.isEmpty else { return [] }
        return texts.map { embedSingle($0) }
    }

    public func unload() async {
        // Pure value type with zero retained model weights or Metal allocations.
    }

    private func embedSingle(_ text: String) -> [Float] {
        let tokens = Self.tokenize(text)
        guard !tokens.isEmpty else {
            return [Float](repeating: 0.0, count: dimension)
        }

        var accum = [Float](repeating: 0.0, count: dimension)

        for (index, token) in tokens.enumerated() {
            // Word unigram (highest lexical signal).
            accumulateFeature("w:\(token)", weight: 2.0, into: &accum)

            // Adjacent word bigram (captures multi-word CS terms like "false sharing" or "figure 8").
            if index + 1 < tokens.count {
                accumulateFeature("b:\(token)_\(tokens[index + 1])", weight: 1.5, into: &accum)
            }

            // Character trigrams (captures morphological variants like share/sharing, fault/faults).
            let scalars = Array(token.unicodeScalars)
            if scalars.count >= 3 {
                let padded = "^" + token + "$"
                let chars = Array(padded)
                for offset in 0...(chars.count - 3) {
                    let trigram = String(chars[offset..<(offset + 3)])
                    accumulateFeature("t:\(trigram)", weight: 0.5, into: &accum)
                }
            }
        }

        var sumSquares: Float = 0.0
        vDSP_svesq(accum, 1, &sumSquares, vDSP_Length(dimension))
        let norm = sqrt(sumSquares)
        guard norm.isFinite, norm > 1e-12 else {
            return [Float](repeating: 0.0, count: dimension)
        }

        var divisor = norm
        var normalized = [Float](repeating: 0.0, count: dimension)
        vDSP_vsdiv(accum, 1, &divisor, &normalized, 1, vDSP_Length(dimension))
        return normalized
    }

    private func accumulateFeature(_ feature: String, weight: Float, into vector: inout [Float]) {
        let hash = Self.fnv1a64(feature)
        let bucket = Int(hash % UInt64(dimension))
        // Use a high hash bit for signed projection (+1 / -1) to cancel hash collisions cleanly.
        let sign: Float = ((hash >> 63) & 1) == 0 ? 1.0 : -1.0
        vector[bucket] += sign * weight
    }

    private static func tokenize(_ text: String) -> [String] {
        var tokens: [String] = []
        var current = ""

        for scalar in text.lowercased().unicodeScalars {
            if CharacterSet.alphanumerics.contains(scalar) || scalar == "_" {
                current.unicodeScalars.append(scalar)
            } else if !current.isEmpty {
                tokens.append(current)
                current.removeAll(keepingCapacity: true)
            }
        }
        if !current.isEmpty {
            tokens.append(current)
        }
        return tokens
    }

    /// Deterministic 64-bit FNV-1a hash (stable across processes, unlike `Swift.Hasher`).
    private static func fnv1a64(_ string: String) -> UInt64 {
        var hash: UInt64 = 0xcbf29ce484222325
        for byte in string.utf8 {
            hash ^= UInt64(byte)
            hash &*= 0x100000001b3
        }
        return hash
    }
}

// MARK: - On-Demand MLXEmbedders Provider

/// Actor wrapping `MLXEmbedders.EmbedderModelFactory` with on-demand loading, bounded batch sizes,
/// and explicit Metal memory release (`unload()` -> `MLX.Memory.clearCache()`).
///
/// Defaults to `EmbedderRegistry.bge_small` (`BAAI/bge-small-en-v1.5`, 384-d), keeping RAM usage
/// tiny and releasing Metal buffers immediately after indexing or query embedding on 16 GB Macs.
public actor MLXTextEmbedder: TextEmbeddingProvider {
    public static let defaultConfiguration: ModelConfiguration = EmbedderRegistry.bge_small
    public static let defaultDimension = 384
    public static let defaultBatchSize = 16

    nonisolated public let configuration: ModelConfiguration
    nonisolated public let modelDirectory: URL?
    nonisolated public let dimension: Int
    nonisolated public let batchSize: Int
    nonisolated public let applyLayerNorm: Bool
    nonisolated public let normalize: Bool
    private let onDownloadProgress: (@Sendable (Double) -> Void)?

    private var container: EmbedderModelContainer?
    private var inFlightLoad: Task<EmbedderModelContainer, Error>?
    private var activeEmbedCount: Int = 0
    private var pendingUnload = false
    private var hasTouchedMetalState = false

    /// Creates an on-demand `MLXTextEmbedder` backed by Hugging Face Hub download/cache.
    public init(
        configuration: ModelConfiguration = MLXTextEmbedder.defaultConfiguration,
        dimension: Int = MLXTextEmbedder.defaultDimension,
        batchSize: Int = MLXTextEmbedder.defaultBatchSize,
        applyLayerNorm: Bool = false,
        normalize: Bool = true,
        onDownloadProgress: (@Sendable (Double) -> Void)? = nil
    ) {
        self.configuration = configuration
        self.modelDirectory = nil
        self.dimension = max(1, dimension)
        self.batchSize = max(1, batchSize)
        self.applyLayerNorm = applyLayerNorm
        self.normalize = normalize
        self.onDownloadProgress = onDownloadProgress
    }

    /// Creates an on-demand `MLXTextEmbedder` loading weights strictly from a local model directory.
    public init(
        modelDirectory: URL,
        dimension: Int = MLXTextEmbedder.defaultDimension,
        batchSize: Int = MLXTextEmbedder.defaultBatchSize,
        applyLayerNorm: Bool = false,
        normalize: Bool = true
    ) {
        self.configuration = ModelConfiguration(directory: modelDirectory)
        self.modelDirectory = modelDirectory
        self.dimension = max(1, dimension)
        self.batchSize = max(1, batchSize)
        self.applyLayerNorm = applyLayerNorm
        self.normalize = normalize
        self.onDownloadProgress = nil
    }

    /// Convenience preset for `nomic-ai/nomic-embed-text-v1.5` (Apache 2.0, 768-d, layer-norm Matryoshka).
    public static func nomicV15(
        batchSize: Int = defaultBatchSize,
        onDownloadProgress: (@Sendable (Double) -> Void)? = nil
    ) -> MLXTextEmbedder {
        MLXTextEmbedder(
            configuration: EmbedderRegistry.nomic_text_v1_5,
            dimension: 768,
            batchSize: batchSize,
            applyLayerNorm: true,
            normalize: true,
            onDownloadProgress: onDownloadProgress
        )
    }

    /// Indicates whether the underlying `EmbedderModelContainer` is currently resident in memory.
    public var isLoaded: Bool {
        container != nil
    }

    public func embed(texts: [String]) async throws -> [[Float]] {
        guard !texts.isEmpty else { return [] }
        try Task.checkCancellation()

        activeEmbedCount += 1
        pendingUnload = false

        let result: Result<[[Float]], Error>
        do {
            let vectors = try await runBatchedEmbedding(texts: texts)
            result = .success(vectors)
        } catch {
            result = .failure(error)
        }

        // `runBatchedEmbedding` has exited and dropped its local container reference before any release.
        activeEmbedCount -= 1
        if pendingUnload && activeEmbedCount == 0 {
            performUnloadRelease()
        }

        return try result.get()
    }

    /// Drops the resident `EmbedderModelContainer` and immediately calls `MLX.Memory.clearCache()`
    /// once all active `embed()` calls complete, keeping Metal unified RAM free on 16 GB Macs.
    public func unload() async {
        if activeEmbedCount > 0 {
            pendingUnload = true
            return
        }
        performUnloadRelease()
    }

    // MARK: - On-Demand Container Loading & Batched Execution

    private func runBatchedEmbedding(texts: [String]) async throws -> [[Float]] {
        let activeContainer = try await ensureLoaded()
        let expectedDimension = dimension
        let shouldNormalize = normalize
        let shouldApplyLayerNorm = applyLayerNorm

        var allEmbeddings: [[Float]] = []
        allEmbeddings.reserveCapacity(texts.count)

        var batchStart = 0
        while batchStart < texts.count {
            try Task.checkCancellation()
            let batchEnd = min(batchStart + batchSize, texts.count)
            let slice = Array(texts[batchStart..<batchEnd])

            hasTouchedMetalState = true
            let batchVectors: [[Float]] = try await activeContainer.perform { context in
                let maxPositions = context.model.maxPositionEmbeddings
                let padToken = context.tokenizer.eosTokenId ?? 0
                let fallbackToken = context.tokenizer.unknownTokenId ?? padToken

                let encoded: [[Int]] = slice.map { text in
                    var tokens = context.tokenizer.encode(text: text, addSpecialTokens: true)
                    if let maxPositions, maxPositions > 0, tokens.count > maxPositions {
                        tokens = Array(tokens.prefix(maxPositions))
                    }
                    if tokens.isEmpty {
                        tokens = [fallbackToken]
                    }
                    return tokens
                }

                let maxLength = max(1, encoded.reduce(0) { max($0, $1.count) })

                let padded = stacked(
                    encoded.map { tokens in
                        MLXArray(
                            tokens + Array(repeating: padToken, count: maxLength - tokens.count)
                        )
                    }
                )

                let attentionMask = stacked(
                    encoded.map { tokens in
                        MLXArray(
                            Array(repeating: true, count: tokens.count)
                                + Array(repeating: false, count: maxLength - tokens.count)
                        )
                    }
                )

                let poolingMask = attentionMask.asType(.float32)
                let tokenTypes = MLXArray.zeros(like: padded)

                let modelOutput = context.model(
                    padded,
                    positionIds: nil,
                    tokenTypeIds: tokenTypes,
                    attentionMask: attentionMask
                )

                let pooled = context.pooling(
                    modelOutput,
                    mask: poolingMask,
                    normalize: shouldNormalize,
                    applyLayerNorm: shouldApplyLayerNorm
                )

                try MLX.checkedEval(pooled)

                if pooled.ndim == 1, slice.count == 1 {
                    return [pooled.asArray(Float.self)]
                }
                return (0..<slice.count).map { row in
                    pooled[row].asArray(Float.self)
                }
            }

            guard batchVectors.count == slice.count else {
                throw EmbeddingError.outputCountMismatch(
                    expected: slice.count,
                    actual: batchVectors.count
                )
            }
            for vector in batchVectors where vector.count != expectedDimension {
                throw EmbeddingError.dimensionMismatch(
                    expected: expectedDimension,
                    actual: vector.count
                )
            }

            allEmbeddings.append(contentsOf: batchVectors)
            batchStart = batchEnd
        }

        return allEmbeddings
    }

    private func ensureLoaded() async throws -> EmbedderModelContainer {
        if let container {
            return container
        }

        if let existingTask = inFlightLoad {
            return try await existingTask.value
        }

        hasTouchedMetalState = true
        let config = configuration
        let localDir = modelDirectory
        let progressCallback = onDownloadProgress

        let loadTask = Task<EmbedderModelContainer, Error> {
            if let localDir {
                return try await EmbedderModelFactory.shared.loadContainer(
                    from: localDir,
                    using: #huggingFaceTokenizerLoader()
                )
            }

            let progressHandlers = LoadProgressHandlers(
                download: { progress in
                    progressCallback?(progress.fractionCompleted)
                }
            )
            return try await EmbedderModelFactory.shared.loadContainer(
                from: #hubDownloader(),
                using: #huggingFaceTokenizerLoader(),
                configuration: config,
                progress: progressHandlers
            )
        }

        inFlightLoad = loadTask

        do {
            let loaded = try await loadTask.value
            inFlightLoad = nil
            container = loaded
            return loaded
        } catch {
            inFlightLoad = nil
            throw error
        }
    }

    private func performUnloadRelease() {
        pendingUnload = false
        let shouldClearCache: Bool
        do {
            let droppedLoad = inFlightLoad
            let droppedContainer = container
            inFlightLoad = nil
            container = nil
            droppedLoad?.cancel()
            shouldClearCache = hasTouchedMetalState || droppedContainer != nil || droppedLoad != nil
            hasTouchedMetalState = false
            _ = droppedContainer
        }
        // All container and task references have exited scope strictly before clearing MLX's Metal cache.
        if shouldClearCache {
            MLX.Memory.clearCache()
        }
    }
}
