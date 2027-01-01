import Accelerate
import EndymionMemory
import Foundation

// MARK: - Quantized Vector & Search Types

/// Symmetric Int8-quantized unit vector persisted in `document_chunk` (`embedding_int8` + `embedding_scale`).
public struct QuantizedVector: Sendable, Codable, Equatable {
    /// Raw signed `Int8` bytes mapped symmetrically into `[-127, 127]`.
    public let int8Data: Data

    /// Positive dequantization scale factor (`maxAbs / 127.0`), or `0.0` for zero vectors.
    public let scale: Double

    public var dimension: Int { int8Data.count }
    public var isZero: Bool { scale <= 0.0 || int8Data.isEmpty }

    public init(int8Data: Data, scale: Double) {
        self.int8Data = int8Data
        self.scale = scale
    }
}

/// Typed errors raised while constructing an `AccelerateVectorIndex`.
public enum VectorIndexError: Error, LocalizedError, Sendable, Equatable {
    case dimensionMismatch(expected: Int, actual: Int, chunkID: String)

    public var errorDescription: String? {
        switch self {
        case .dimensionMismatch(let expected, let actual, let chunkID):
            return "Chunk '\(chunkID)' has embedding dimension \(actual), expected \(expected)."
        }
    }
}

/// Single cosine-similarity match produced by `AccelerateVectorIndex.search`.
public struct VectorSearchHit: Sendable, Codable, Equatable {
    public let chunkID: String
    public let documentID: String
    public let score: Float

    public init(chunkID: String, documentID: String, score: Float) {
        self.chunkID = chunkID
        self.documentID = documentID
        self.score = score
    }
}

// MARK: - CPU / AMX Int8 Vector Index (Apple Accelerate)

/// Immutable, `Sendable` CPU/AMX vector index over contiguous row-major `Int8` embeddings.
///
/// Uses Apple `Accelerate` (`vDSP_vflt8` + tiled `vDSP_mmul` / `vDSP_dotpr`) with zero Metal GPU
/// memory allocation so 16 GB Apple Silicon Macs preserve all unified GPU headroom for Qwen 3.5.
public struct AccelerateVectorIndex: Sendable, Equatable {
    private static let tileRowCount = 1_024
    private static let zeroNormEpsilon: Float = 1e-12

    public let dimension: Int
    public var count: Int { chunkIDs.count }
    public var isEmpty: Bool { chunkIDs.isEmpty }

    private let chunkIDs: [String]
    private let documentIDs: [String]
    private let int8Matrix: [Int8]
    private let scales: [Float]
    private let rowByChunkID: [String: Int]

    public static let empty = AccelerateVectorIndex()

    public init() {
        self.dimension = 0
        self.chunkIDs = []
        self.documentIDs = []
        self.int8Matrix = []
        self.scales = []
        self.rowByChunkID = [:]
    }

    private init(
        dimension: Int,
        chunkIDs: [String],
        documentIDs: [String],
        int8Matrix: [Int8],
        scales: [Float],
        rowByChunkID: [String: Int]
    ) {
        self.dimension = dimension
        self.chunkIDs = chunkIDs
        self.documentIDs = documentIDs
        self.int8Matrix = int8Matrix
        self.scales = scales
        self.rowByChunkID = rowByChunkID
    }

    // MARK: - Quantization & Exact FP32 Reference

    /// L2-normalizes `vector` and symmetrically quantizes its components to `Int8` in `[-127, 127]`.
    ///
    /// Safely handles empty, zero, `NaN`, and infinite vectors by returning an all-zero `QuantizedVector`
    /// with `scale == 0.0` (never emitting `NaN` or corrupt scales).
    public static func quantize(_ vector: [Float]) -> QuantizedVector {
        let count = vector.count
        guard count > 0 else {
            return QuantizedVector(int8Data: Data(), scale: 0.0)
        }

        guard let normalized = l2Normalize(vector) else {
            return QuantizedVector(int8Data: Data(repeating: 0, count: count), scale: 0.0)
        }

        var maxAbs: Float = 0.0
        vDSP_maxmgv(normalized, 1, &maxAbs, vDSP_Length(count))
        guard maxAbs.isFinite, maxAbs > zeroNormEpsilon else {
            return QuantizedVector(int8Data: Data(repeating: 0, count: count), scale: 0.0)
        }

        let scale = Double(maxAbs) / 127.0
        var invScale = Float(127.0 / Double(maxAbs))
        var scaled = [Float](repeating: 0.0, count: count)
        vDSP_vsmul(normalized, 1, &invScale, &scaled, 1, vDSP_Length(count))

        var lowerBound: Float = -127.0
        var upperBound: Float = 127.0
        var clipped = [Float](repeating: 0.0, count: count)
        vDSP_vclip(scaled, 1, &lowerBound, &upperBound, &clipped, 1, vDSP_Length(count))

        var quantized = [Int8](repeating: 0, count: count)
        vDSP_vfixr8(clipped, 1, &quantized, 1, vDSP_Length(count))

        let data = quantized.withUnsafeBytes { Data($0) }
        return QuantizedVector(int8Data: data, scale: scale)
    }

    /// Dequantizes a `QuantizedVector` back into FP32 via `Accelerate` (`vDSP_vflt8` + `vDSP_vsmul`).
    public static func dequantize(_ quantized: QuantizedVector) -> [Float] {
        let count = quantized.dimension
        guard count > 0 else { return [] }
        var scaleFloat = Float(quantized.scale)
        guard quantized.scale.isFinite, scaleFloat.isFinite, scaleFloat > 0.0 else {
            return [Float](repeating: 0.0, count: count)
        }

        var floats = [Float](repeating: 0.0, count: count)
        quantized.int8Data.withUnsafeBytes { rawBuffer in
            let int8Ptr = rawBuffer.bindMemory(to: Int8.self)
            guard let base = int8Ptr.baseAddress else { return }
            vDSP_vflt8(base, 1, &floats, 1, vDSP_Length(count))
        }

        var result = [Float](repeating: 0.0, count: count)
        vDSP_vsmul(floats, 1, &scaleFloat, &result, 1, vDSP_Length(count))
        return result
    }

    /// Exact FP32 cosine similarity computed via `Accelerate`, used as ground truth for parity checks.
    public static func fp32CosineSimilarity(_ lhs: [Float], _ rhs: [Float]) -> Float {
        guard !lhs.isEmpty, lhs.count == rhs.count else { return 0.0 }
        guard let normLhs = l2Normalize(lhs), let normRhs = l2Normalize(rhs) else {
            return 0.0
        }

        var dot: Float = 0.0
        vDSP_dotpr(normLhs, 1, normRhs, 1, &dot, vDSP_Length(lhs.count))
        guard dot.isFinite else { return 0.0 }
        return max(-1.0, min(1.0, dot))
    }

    // MARK: - Index Construction

    /// Builds a contiguous row-major `Int8` index from persisted `DocumentChunk` records.
    ///
    /// Chunks lacking an embedding or carrying a non-finite/negative scale are skipped.
    /// Throws `VectorIndexError.dimensionMismatch` if embedded chunks disagree on vector length.
    public static func build(from chunks: [DocumentChunk]) throws -> AccelerateVectorIndex {
        var resolvedDimension: Int?
        var seenChunkIDs = Set<String>()
        var validEntries: [(chunkID: String, documentID: String, data: Data, scale: Float)] = []
        validEntries.reserveCapacity(chunks.count)

        for chunk in chunks {
            guard seenChunkIDs.insert(chunk.id).inserted else {
                continue
            }
            guard let data = chunk.embeddingInt8,
                  !data.isEmpty,
                  let scale = chunk.embeddingScale,
                  scale.isFinite,
                  scale >= 0.0
            else {
                continue
            }
            let scaleFloat = Float(scale)
            guard scaleFloat.isFinite, scale == 0.0 || scaleFloat > 0.0 else {
                continue
            }

            if let expected = resolvedDimension {
                guard data.count == expected else {
                    throw VectorIndexError.dimensionMismatch(
                        expected: expected,
                        actual: data.count,
                        chunkID: chunk.id
                    )
                }
            } else {
                resolvedDimension = data.count
            }

            validEntries.append((chunk.id, chunk.documentID, data, scaleFloat))
        }

        guard let dimension = resolvedDimension, !validEntries.isEmpty else {
            return .empty
        }

        let rowCount = validEntries.count
        var chunkIDs: [String] = []
        var documentIDs: [String] = []
        var scales: [Float] = []
        var rowByChunkID: [String: Int] = [:]
        chunkIDs.reserveCapacity(rowCount)
        documentIDs.reserveCapacity(rowCount)
        scales.reserveCapacity(rowCount)
        rowByChunkID.reserveCapacity(rowCount)

        var matrix = [Int8](repeating: 0, count: rowCount * dimension)
        matrix.withUnsafeMutableBufferPointer { matrixBuffer in
            guard let matrixBase = matrixBuffer.baseAddress else { return }
            for (row, entry) in validEntries.enumerated() {
                chunkIDs.append(entry.chunkID)
                documentIDs.append(entry.documentID)
                scales.append(entry.scale)
                rowByChunkID[entry.chunkID] = row

                let destination = matrixBase.advanced(by: row * dimension)
                entry.data.withUnsafeBytes { rawBytes in
                    let src = rawBytes.bindMemory(to: Int8.self)
                    if let srcBase = src.baseAddress {
                        destination.update(from: srcBase, count: dimension)
                    }
                }
            }
        }

        return AccelerateVectorIndex(
            dimension: dimension,
            chunkIDs: chunkIDs,
            documentIDs: documentIDs,
            int8Matrix: matrix,
            scales: scales,
            rowByChunkID: rowByChunkID
        )
    }

    // MARK: - CPU / AMX Search

    /// Scores `queryVector` against indexed `Int8` vectors on CPU/AMX via `Accelerate` and returns
    /// the top `topK` hits sorted by descending cosine similarity.
    public func search(
        queryVector: [Float],
        topK: Int,
        allowedChunkIDs: Set<String>? = nil
    ) -> [VectorSearchHit] {
        guard topK > 0, !isEmpty, queryVector.count == dimension else {
            return []
        }
        if let allowedChunkIDs, allowedChunkIDs.isEmpty {
            return []
        }
        guard let normalizedQuery = Self.l2Normalize(queryVector) else {
            return []
        }

        let scoredRows: [(row: Int, score: Float)]
        if let allowedChunkIDs, allowedChunkIDs.count * 4 < count {
            scoredRows = scoreSparseAllowedRows(
                normalizedQuery: normalizedQuery,
                allowedChunkIDs: allowedChunkIDs
            )
        } else {
            scoredRows = scoreTiledBLAS(
                normalizedQuery: normalizedQuery,
                allowedChunkIDs: allowedChunkIDs
            )
        }

        guard !scoredRows.isEmpty else { return [] }

        let limit = min(topK, scoredRows.count)
        let sorted = scoredRows.sorted { lhs, rhs in
            if lhs.score != rhs.score {
                return lhs.score > rhs.score
            }
            return chunkIDs[lhs.row] < chunkIDs[rhs.row]
        }

        var hits: [VectorSearchHit] = []
        hits.reserveCapacity(limit)
        for item in sorted.prefix(limit) {
            hits.append(
                VectorSearchHit(
                    chunkID: chunkIDs[item.row],
                    documentID: documentIDs[item.row],
                    score: item.score
                )
            )
        }
        return hits
    }

    // MARK: - Internal Scoring Kernels

    /// Sparse path: converts and dots only the allowed rows via `vDSP_vflt8` + `vDSP_dotpr`.
    private func scoreSparseAllowedRows(
        normalizedQuery: [Float],
        allowedChunkIDs: Set<String>
    ) -> [(row: Int, score: Float)] {
        let dim = dimension
        var rowFloatBuffer = [Float](repeating: 0.0, count: dim)
        var results: [(row: Int, score: Float)] = []
        results.reserveCapacity(allowedChunkIDs.count)

        int8Matrix.withUnsafeBufferPointer { matrixBuffer in
            guard let matrixBase = matrixBuffer.baseAddress else { return }
            for chunkID in allowedChunkIDs {
                guard let row = rowByChunkID[chunkID] else { continue }
                let rowScale = scales[row]
                if rowScale <= 0.0 {
                    results.append((row, 0.0))
                    continue
                }
                vDSP_vflt8(
                    matrixBase.advanced(by: row * dim),
                    1,
                    &rowFloatBuffer,
                    1,
                    vDSP_Length(dim)
                )
                var dot: Float = 0.0
                vDSP_dotpr(rowFloatBuffer, 1, normalizedQuery, 1, &dot, vDSP_Length(dim))
                let raw = dot * rowScale
                let cosine: Float = raw.isFinite ? max(-1.0, min(1.0, raw)) : 0.0
                results.append((row, cosine))
            }
        }

        return results
    }

    /// Dense AMX/vDSP path: converts L2-cache-friendly tiles with `vDSP_vflt8` and runs `vDSP_mmul`.
    private func scoreTiledBLAS(
        normalizedQuery: [Float],
        allowedChunkIDs: Set<String>?
    ) -> [(row: Int, score: Float)] {
        let dim = dimension
        let totalRows = count
        let blockSize = min(Self.tileRowCount, totalRows)

        var tileFloatSlab = [Float](repeating: 0.0, count: blockSize * dim)
        var tileDots = [Float](repeating: 0.0, count: blockSize)
        var tileScores = [Float](repeating: 0.0, count: blockSize)

        var results: [(row: Int, score: Float)] = []
        results.reserveCapacity(allowedChunkIDs?.count ?? totalRows)

        int8Matrix.withUnsafeBufferPointer { matrixBuffer in
            scales.withUnsafeBufferPointer { scalesBuffer in
                normalizedQuery.withUnsafeBufferPointer { queryBuffer in
                    guard let matrixBase = matrixBuffer.baseAddress,
                          let scalesBase = scalesBuffer.baseAddress,
                          let queryBase = queryBuffer.baseAddress
                    else {
                        return
                    }

                    var rowStart = 0
                    while rowStart < totalRows {
                        let rowsInTile = min(blockSize, totalRows - rowStart)
                        let elementCount = rowsInTile * dim

                        vDSP_vflt8(
                            matrixBase.advanced(by: rowStart * dim),
                            1,
                            &tileFloatSlab,
                            1,
                            vDSP_Length(elementCount)
                        )

                        vDSP_mmul(
                            tileFloatSlab,
                            1,
                            queryBase,
                            1,
                            &tileDots,
                            1,
                            vDSP_Length(rowsInTile),
                            1,
                            vDSP_Length(dim)
                        )

                        vDSP_vmul(
                            tileDots,
                            1,
                            scalesBase.advanced(by: rowStart),
                            1,
                            &tileScores,
                            1,
                            vDSP_Length(rowsInTile)
                        )

                        if let allowedChunkIDs {
                            for offset in 0..<rowsInTile {
                                let row = rowStart + offset
                                guard allowedChunkIDs.contains(chunkIDs[row]) else { continue }
                                let raw = tileScores[offset]
                                let cosine = raw.isFinite ? max(-1.0, min(1.0, raw)) : 0.0
                                results.append((row, cosine))
                            }
                        } else {
                            for offset in 0..<rowsInTile {
                                let row = rowStart + offset
                                let raw = tileScores[offset]
                                let cosine = raw.isFinite ? max(-1.0, min(1.0, raw)) : 0.0
                                results.append((row, cosine))
                            }
                        }

                        rowStart += rowsInTile
                    }
                }
            }
        }

        return results
    }

    // MARK: - Normalization Helper

    private static func l2Normalize(_ vector: [Float]) -> [Float]? {
        let count = vector.count
        guard count > 0 else { return nil }
        guard vector.allSatisfy(\.isFinite) else { return nil }

        // Pre-scale by maxAbs before squaring so valid extreme magnitudes (e.g. 1e20 or 1e-25)
        // never overflow or underflow in FP32 `vDSP_svesq`.
        var maxAbs: Float = 0.0
        vDSP_maxmgv(vector, 1, &maxAbs, vDSP_Length(count))
        guard maxAbs.isFinite, maxAbs > 0.0 else { return nil }

        var maxAbsDivisor = maxAbs
        var prescaled = [Float](repeating: 0.0, count: count)
        vDSP_vsdiv(vector, 1, &maxAbsDivisor, &prescaled, 1, vDSP_Length(count))

        var sumSquares: Float = 0.0
        vDSP_svesq(prescaled, 1, &sumSquares, vDSP_Length(count))
        let norm = sqrt(sumSquares)
        guard norm.isFinite, norm > zeroNormEpsilon else {
            return nil
        }

        var divisor = norm
        var normalized = [Float](repeating: 0.0, count: count)
        vDSP_vsdiv(prescaled, 1, &divisor, &normalized, 1, vDSP_Length(count))
        guard normalized.allSatisfy(\.isFinite) else { return nil }
        return normalized
    }
}
