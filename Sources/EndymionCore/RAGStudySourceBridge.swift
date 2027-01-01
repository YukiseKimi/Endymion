import EndymionRAG
import EndymionTools
import Foundation

/// Bridges Milestone 4's hybrid FTS5 + `Accelerate` `Int8` RRF ``RAGPipeline``
/// into ``EndymionCore``'s ``StudySourceSearching`` protocol seam.
public struct RAGStudySourceSearcher: StudySourceSearching, Sendable {
    public let pipeline: RAGPipeline
    public let rrfK: Double

    public init(
        pipeline: RAGPipeline,
        rrfK: Double = RAGPipeline.defaultRRFK
    ) {
        self.pipeline = pipeline
        self.rrfK = rrfK
    }

    public func search(
        query: String,
        domain: String?,
        toolVersion: String?,
        topK: Int
    ) async throws -> [StudySourceCitation] {
        let hits = try await pipeline.search(
            query: query,
            domain: domain,
            toolVersion: toolVersion,
            topK: topK,
            rrfK: rrfK
        )
        return hits.map { hit in
            StudySourceCitation(
                chunkID: hit.chunkID,
                documentTitle: hit.documentTitle,
                headingPath: hit.headingPath,
                pageNumber: hit.pageNumber,
                toolVersion: hit.toolVersion,
                content: hit.content,
                score: hit.rrfScore
            )
        }
    }

    public func indexFetchedDoc(_ payload: FetchedDocPayload) async throws -> String {
        let document = try await pipeline.indexFetchedPayload(payload)
        return document.id
    }
}
