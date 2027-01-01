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
