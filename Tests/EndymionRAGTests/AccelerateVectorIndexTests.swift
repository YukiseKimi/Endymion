import EndymionMemory
import Foundation
import Testing
@testable import EndymionRAG

@Suite("AccelerateVectorIndex (CPU/AMX Int8)", .timeLimit(.minutes(1)))
struct AccelerateVectorIndexTests {
    /// Deterministic SplitMix64 PRNG so vector parity & benchmark tests are 100% reproducible.
    private struct SeededGenerator {
        private var state: UInt64

        init(seed: UInt64) {
            self.state = seed
        }

        mutating func nextUInt64() -> UInt64 {
            state &+= 0x9e3779b97f4a7c15
            var z = state
            z = (z ^ (z >> 30)) &* 0xbf58476d1ce4e5b9
            z = (z ^ (z >> 27)) &* 0x94d049bb133111eb
            return z ^ (z >> 31)
        }

        mutating func nextUnitFloat() -> Float {
            // Map to [-1.0, 1.0].
            let raw = Double(nextUInt64() >> 11) / Double(1 << 53)
            return Float(raw * 2.0 - 1.0)
        }

        mutating func randomVector(dimension: Int, amplitude: Float = 1.0) -> [Float] {
            (0..<dimension).map { _ in nextUnitFloat() * amplitude }
        }
    }

    @Test("Symmetric Int8 quantization round-trip matches FP32 cosine similarity within 0.02 across 384-d vectors")
    func int8QuantizationCosineParity() throws {
        var rng = SeededGenerator(seed: 0xE4D1_CAFE_0001)
        let dimension = 384
        let vectorCount = 64

        var rawVectors: [[Float]] = []
        var chunks: [DocumentChunk] = []
        rawVectors.reserveCapacity(vectorCount)
        chunks.reserveCapacity(vectorCount)

        for idx in 0..<vectorCount {
            // Vary raw amplitudes across 3 orders of magnitude to verify L2 normalization before quantization.
            let amplitude: Float = idx % 3 == 0 ? 50.0 : (idx % 3 == 1 ? 0.01 : 1.0)
            let raw = rng.randomVector(dimension: dimension, amplitude: amplitude)
            let quantized = AccelerateVectorIndex.quantize(raw)

            #expect(quantized.dimension == dimension)
            #expect(quantized.scale > 0.0)

            // Every byte must lie strictly inside symmetric [-127, 127] (never -128).
            let signedBytes = quantized.int8Data.withUnsafeBytes { Array($0.bindMemory(to: Int8.self)) }
            #expect(signedBytes.allSatisfy { $0 >= -127 && $0 <= 127 })

            // Round-trip dequantized vector must stay close to unit norm.
            let dequantized = AccelerateVectorIndex.dequantize(quantized)
            let selfCosine = AccelerateVectorIndex.fp32CosineSimilarity(raw, dequantized)
            #expect(selfCosine > 0.999)

            rawVectors.append(raw)
            chunks.append(
                DocumentChunk(
                    id: "chunk-\(idx)",
                    documentID: "doc-1",
                    headingPath: "Section \(idx)",
                    content: "Passage \(idx)",
                    embeddingInt8: quantized.int8Data,
                    embeddingScale: quantized.scale
                )
            )
        }

        let index = try AccelerateVectorIndex.build(from: chunks)
        #expect(index.count == vectorCount)
        #expect(index.dimension == dimension)

        // Compare indexed Int8 cosine scores against exact FP32 cosine similarity across 5 distinct queries.
        for queryIdx in 0..<5 {
            let query = queryIdx == 0 ? rawVectors[7] : rng.randomVector(dimension: dimension)
            let hits = index.search(queryVector: query, topK: vectorCount)
            #expect(hits.count == vectorCount)

            var maxAbsError: Float = 0.0
            for hit in hits {
                let row = try #require(Int(hit.chunkID.replacingOccurrences(of: "chunk-", with: "")))
                let fp32Score = AccelerateVectorIndex.fp32CosineSimilarity(query, rawVectors[row])
                let absErr = abs(hit.score - fp32Score)
                maxAbsError = max(maxAbsError, absErr)
                #expect(absErr < 0.02, "Int8 cosine error \(absErr) exceeded 0.02 for \(hit.chunkID)")
            }
            #expect(maxAbsError < 0.02)

            if queryIdx == 0 {
                #expect(hits.first?.chunkID == "chunk-7")
                #expect((hits.first?.score ?? 0) > 0.99)
            }
        }
    }

    @Test("Exact top-K ranking, descending order, and allowedChunkIDs filtering (sparse and dense paths)")
    func topKRankingAndAllowedChunkFiltering() throws {
        let query: [Float] = [1, 0, 0, 0, 0, 0, 0, 0]
        let candidates: [(id: String, docID: String, vec: [Float])] = [
            ("exact", "doc-a", [1, 0, 0, 0, 0, 0, 0, 0]),
            ("close", "doc-a", [0.8, 0.6, 0, 0, 0, 0, 0, 0]),
            ("medium", "doc-b", [0.5, 0.5, 0.5, 0.5, 0, 0, 0, 0]),
            ("orthogonal", "doc-b", [0, 1, 0, 0, 0, 0, 0, 0]),
            ("opposite", "doc-c", [-1, 0, 0, 0, 0, 0, 0, 0]),
            ("filler-1", "doc-c", [0.1, 0.9, 0, 0, 0, 0, 0, 0]),
            ("filler-2", "doc-c", [0.2, 0.9, 0, 0, 0, 0, 0, 0]),
            ("filler-3", "doc-c", [0.3, 0.9, 0, 0, 0, 0, 0, 0]),
            ("filler-4", "doc-c", [0.4, 0.9, 0, 0, 0, 0, 0, 0])
        ]

        let chunks = candidates.map { item -> DocumentChunk in
            let q = AccelerateVectorIndex.quantize(item.vec)
            return DocumentChunk(
                id: item.id,
                documentID: item.docID,
                content: item.id,
                embeddingInt8: q.int8Data,
                embeddingScale: q.scale
            )
        }

        let index = try AccelerateVectorIndex.build(from: chunks)

        // Full search top-3.
        let top3 = index.search(queryVector: query, topK: 3)
        #expect(top3.map(\.chunkID) == ["exact", "close", "medium"])
        #expect(top3[0].score > top3[1].score)
        #expect(top3[1].score > top3[2].score)

        // Sparse allowedChunkIDs filter (1/9 rows -> triggers sparse vDSP_dotpr path).
        let sparseFiltered = index.search(queryVector: query, topK: 5, allowedChunkIDs: ["medium"])
        #expect(sparseFiltered.map(\.chunkID) == ["medium"])

        // Dense allowedChunkIDs filter (> 25% of rows -> triggers tiled BLAS path).
        let denseAllowed: Set<String> = ["close", "orthogonal", "opposite", "filler-1", "filler-2"]
        let denseFiltered = index.search(queryVector: query, topK: 2, allowedChunkIDs: denseAllowed)
        #expect(denseFiltered.map(\.chunkID) == ["close", "filler-2"])

        // Empty allowed set returns empty immediately.
        #expect(index.search(queryVector: query, topK: 5, allowedChunkIDs: []).isEmpty)

        // Zero or negative topK returns empty.
        #expect(index.search(queryVector: query, topK: 0).isEmpty)
    }

    @Test("Safely handles zero, NaN, infinite vectors and rejects mismatched embedding dimensions")
    func zeroNaNAndDimensionMismatchEdgeCases() throws {
        let zeroQuantized = AccelerateVectorIndex.quantize([0, 0, 0, 0])
        #expect(zeroQuantized.isZero)
        #expect(zeroQuantized.scale == 0.0)
        #expect(zeroQuantized.dimension == 4)

        let nanQuantized = AccelerateVectorIndex.quantize([Float.nan, Float.infinity, -Float.infinity, 0])
        #expect(nanQuantized.isZero)
        #expect(nanQuantized.scale == 0.0)

        let validQuantized = AccelerateVectorIndex.quantize([1, 2, 3, 4])
        let zeroChunk = DocumentChunk(
            id: "zero",
            documentID: "doc",
            content: "zero",
            embeddingInt8: zeroQuantized.int8Data,
            embeddingScale: zeroQuantized.scale
        )
        let validChunk = DocumentChunk(
            id: "valid",
            documentID: "doc",
            content: "valid",
            embeddingInt8: validQuantized.int8Data,
            embeddingScale: validQuantized.scale
        )

        let index = try AccelerateVectorIndex.build(from: [zeroChunk, validChunk])
        #expect(index.search(queryVector: [0, 0, 0, 0], topK: 5).isEmpty)
        #expect(index.search(queryVector: [Float.nan, 0, 0, 0], topK: 5).isEmpty)
        #expect(index.search(queryVector: [1, 2], topK: 5).isEmpty)

        let validHits = index.search(queryVector: [1, 2, 3, 4], topK: 2)
        #expect(validHits.map(\.chunkID) == ["valid", "zero"])
        #expect(validHits[0].score > 0.99)
        #expect(validHits[1].score == 0.0)

        // Dimension mismatch during build throws explicit typed error.
        let wrongDim = AccelerateVectorIndex.quantize([1, 2, 3, 4, 5, 6, 7, 8])
        let mismatchedChunk = DocumentChunk(
            id: "bad-dim",
            documentID: "doc",
            content: "bad",
            embeddingInt8: wrongDim.int8Data,
            embeddingScale: wrongDim.scale
        )
        #expect(throws: VectorIndexError.dimensionMismatch(expected: 4, actual: 8, chunkID: "bad-dim")) {
            _ = try AccelerateVectorIndex.build(from: [validChunk, mismatchedChunk])
        }
    }

    @Test("Rejects partial-NaN vectors, handles extreme valid scales (1e20 / 1e-25), and guards huge persisted scales")
    func numericalStabilityEdgeCases() throws {
        // 1. Partial-NaN vector must be rejected cleanly (not sanitized into [0, 1, 0, 0]).
        let partialNaN: [Float] = [Float.nan, 1.0, 0.0, 0.0]
        let partialNaNQuantized = AccelerateVectorIndex.quantize(partialNaN)
        #expect(partialNaNQuantized.isZero)
        #expect(partialNaNQuantized.scale == 0.0)
        #expect(AccelerateVectorIndex.fp32CosineSimilarity(partialNaN, [0.0, 1.0, 0.0, 0.0]) == 0.0)

        // 2. Extreme valid magnitudes (1e20 overflows Float^2, 1e-25 underflows Float^2) must normalize accurately.
        let hugeVec: [Float] = [1e20, 0.0, 0.0, 0.0]
        let tinyVec: [Float] = [1e-25, 0.0, 0.0, 0.0]
        let unitX: [Float] = [1.0, 0.0, 0.0, 0.0]

        #expect(abs(AccelerateVectorIndex.fp32CosineSimilarity(hugeVec, unitX) - 1.0) < 1e-5)
        #expect(abs(AccelerateVectorIndex.fp32CosineSimilarity(tinyVec, unitX) - 1.0) < 1e-5)

        let hugeQuantized = AccelerateVectorIndex.quantize(hugeVec)
        let tinyQuantized = AccelerateVectorIndex.quantize(tinyVec)
        #expect(!hugeQuantized.isZero)
        #expect(!tinyQuantized.isZero)

        // 3. Huge persisted Double scales must never produce NaN, Infinity, or spurious +1.0 cosine scores.
        let rawBytes = Data([127, 0, 0, 0])
        let doubleMaxDequantized = AccelerateVectorIndex.dequantize(
            QuantizedVector(int8Data: rawBytes, scale: Double.greatestFiniteMagnitude)
        )
        #expect(doubleMaxDequantized == [0, 0, 0, 0])

        let hugeChunk = DocumentChunk(
            id: "huge-valid",
            documentID: "doc",
            content: "huge valid",
            embeddingInt8: hugeQuantized.int8Data,
            embeddingScale: hugeQuantized.scale
        )
        let tinyChunk = DocumentChunk(
            id: "tiny-valid",
            documentID: "doc",
            content: "tiny valid",
            embeddingInt8: tinyQuantized.int8Data,
            embeddingScale: tinyQuantized.scale
        )
        let doubleOverflowChunk = DocumentChunk(
            id: "double-overflow-scale",
            documentID: "doc",
            content: "double overflow",
            embeddingInt8: rawBytes,
            embeddingScale: Double.greatestFiniteMagnitude
        )
        let floatOverflowProductChunk = DocumentChunk(
            id: "float-overflow-product",
            documentID: "doc",
            content: "float overflow product",
            embeddingInt8: rawBytes,
            embeddingScale: Double(Float.greatestFiniteMagnitude)
        )

        let index = try AccelerateVectorIndex.build(
            from: [hugeChunk, tinyChunk, doubleOverflowChunk, floatOverflowProductChunk]
        )

        // `double-overflow-scale` is skipped during build; `float-overflow-product` overflows dot*scale to Inf -> scored 0.0 (never +1.0).
        let denseHits = index.search(queryVector: unitX, topK: 10)
        #expect(!denseHits.contains { $0.chunkID == "double-overflow-scale" })
        #expect(denseHits.first(where: { $0.chunkID == "huge-valid" })?.score ?? 0 > 0.99)
        #expect(denseHits.first(where: { $0.chunkID == "tiny-valid" })?.score ?? 0 > 0.99)
        #expect(denseHits.first(where: { $0.chunkID == "float-overflow-product" })?.score == 0.0)

        // Sparse path with overflow product must also clamp non-finite raw products to 0.0 (never +1.0).
        let sparseHits = index.search(
            queryVector: unitX,
            topK: 5,
            allowedChunkIDs: ["float-overflow-product"]
        )
        #expect(sparseHits.count == 1)
        #expect(sparseHits[0].score == 0.0)

        // Partial-NaN query returns empty cleanly.
        #expect(index.search(queryVector: partialNaN, topK: 5).isEmpty)
    }

    @Test("Multi-tile (>1,024 rows) sparse and dense allowedChunkIDs paths match exact scores")
    func multiTileFilteredSearchParity() throws {
        var rng = SeededGenerator(seed: 0x711E_1500)
        let dimension = 64
        let totalRows = 1_500
        let query = rng.randomVector(dimension: dimension)

        var chunks: [DocumentChunk] = []
        chunks.reserveCapacity(totalRows)
        for idx in 0..<totalRows {
            let vector = rng.randomVector(dimension: dimension)
            let q = AccelerateVectorIndex.quantize(vector)
            chunks.append(
                DocumentChunk(
                    id: "row-\(idx)",
                    documentID: "doc",
                    content: "row \(idx)",
                    embeddingInt8: q.int8Data,
                    embeddingScale: q.scale
                )
            )
        }

        let index = try AccelerateVectorIndex.build(from: chunks)

        // Pick 20 IDs spanning both tile 0 (< 1024) and tile 1 (>= 1024) -> triggers sparse path.
        let sparseIDs = Set((0..<10).map { "row-\($0 * 7)" } + (0..<10).map { "row-\(1_100 + $0 * 13)" })
        let sparseHits = index.search(queryVector: query, topK: 20, allowedChunkIDs: sparseIDs)
        #expect(sparseHits.count == 20)

        // Compare against unfiltered multi-tile dense BLAS search restricted to the same IDs.
        let allDenseHits = index.search(queryVector: query, topK: totalRows)
        let denseSubset = allDenseHits.filter { sparseIDs.contains($0.chunkID) }

        #expect(sparseHits.map(\.chunkID) == denseSubset.map(\.chunkID))
        for (sparse, dense) in zip(sparseHits, denseSubset) {
            #expect(abs(sparse.score - dense.score) < 1e-5)
        }
    }

    @Test("Searches 2,000 384-dim Int8 vectors on CPU/AMX in under 20 ms")
    func searchPerformanceTwoThousandVectors() throws {
        var rng = SeededGenerator(seed: 0x5EED_2000)
        let dimension = 384
        let count = 2_000
        let targetRow = 1_337

        var targetQuery: [Float] = []
        var chunks: [DocumentChunk] = []
        chunks.reserveCapacity(count)

        for idx in 0..<count {
            let vector = rng.randomVector(dimension: dimension)
            if idx == targetRow {
                targetQuery = vector
            }
            let quantized = AccelerateVectorIndex.quantize(vector)
            chunks.append(
                DocumentChunk(
                    id: "perf-\(idx)",
                    documentID: "doc-\(idx / 50)",
                    content: "chunk \(idx)",
                    embeddingInt8: quantized.int8Data,
                    embeddingScale: quantized.scale
                )
            )
        }

        let index = try AccelerateVectorIndex.build(from: chunks)

        // Warm one search, then measure latency on the next search.
        _ = index.search(queryVector: targetQuery, topK: 10)

        let clock = ContinuousClock()
        let start = clock.now
        let hits = index.search(queryVector: targetQuery, topK: 10)
        let elapsed = start.duration(to: clock.now)
        let elapsedMilliseconds = Double(elapsed.components.seconds) * 1_000.0
            + Double(elapsed.components.attoseconds) / 1e15

        #expect(hits.first?.chunkID == "perf-\(targetRow)")
        #expect((hits.first?.score ?? 0) > 0.99)
        #expect(
            elapsedMilliseconds < 20.0,
            "Expected 2,000 x 384-d Int8 AMX search under 20 ms, took \(elapsedMilliseconds) ms"
        )
    }
}
