import EndymionMemory
import EndymionTools
import Foundation

/// A cited passage returned from local study sources (FTS5 and/or hybrid vector search).
public struct StudySourceCitation: Sendable, Codable, Equatable, Hashable {
    public let chunkID: String
    public let documentTitle: String
    public let headingPath: String
    public let pageNumber: Int?
    public let toolVersion: String?
    public let content: String
    public let score: Double

    enum CodingKeys: String, CodingKey {
        case chunkID = "chunk_id"
        case documentTitle = "document_title"
        case headingPath = "heading_path"
        case pageNumber = "page_number"
        case toolVersion = "tool_version"
        case content
        case score
    }

    public init(
        chunkID: String,
        documentTitle: String,
        headingPath: String,
        pageNumber: Int? = nil,
        toolVersion: String? = nil,
        content: String,
        score: Double
    ) {
        self.chunkID = chunkID
        self.documentTitle = documentTitle
        self.headingPath = headingPath
        self.pageNumber = pageNumber
        self.toolVersion = toolVersion
        self.content = content
        self.score = score
    }
}

/// Pure-Swift retrieval & indexing contract consumed by ``ToolRouter`` and ``TutorOrchestrator``.
///
/// Milestone 2 ships ``FTSStudySourceSearcher`` backed directly by SQLite FTS5 (`MemoryStore`).
/// Milestone 4's `RAGPipeline` (hybrid FTS5 + `Accelerate` `Int8` cosine RRF) conforms to this
/// same protocol so the orchestrator upgrades seamlessly without changing any call sites.
public protocol StudySourceSearching: Sendable {
    func search(
        query: String,
        domain: String?,
        toolVersion: String?,
        topK: Int
    ) async throws -> [StudySourceCitation]

    func indexFetchedDoc(_ payload: FetchedDocPayload) async throws -> String
}

/// Default SQLite FTS5-backed implementation of ``StudySourceSearching``.
public struct FTSStudySourceSearcher: StudySourceSearching, Sendable {
    public static let defaultMaxChunkCharacters: Int = 1_200

    public let memoryStore: MemoryStore
    public let maxChunkCharacters: Int

    public init(
        memoryStore: MemoryStore,
        maxChunkCharacters: Int = FTSStudySourceSearcher.defaultMaxChunkCharacters
    ) {
        self.memoryStore = memoryStore
        self.maxChunkCharacters = max(200, maxChunkCharacters)
    }

    public func search(
        query: String,
        domain: String? = nil,
        toolVersion: String? = nil,
        topK: Int = SearchStudySourcesArguments.defaultTopK
    ) async throws -> [StudySourceCitation] {
        guard topK > 0 else { return [] }

        let normalizedDomain = domain?
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        let normalizedVersion = toolVersion?
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()

        let candidateLimit = (normalizedDomain != nil || normalizedVersion != nil)
            ? max(topK * 4, 20)
            : topK
        let rawChunks = try memoryStore.searchChunksFTS(query: query, limit: candidateLimit)
        guard !rawChunks.isEmpty else { return [] }

        var documentCache: [String: StudyDocument] = [:]
        var citations: [StudySourceCitation] = []
        citations.reserveCapacity(min(rawChunks.count, topK))

        for (rankIndex, chunk) in rawChunks.enumerated() {
            let document: StudyDocument?
            if let cached = documentCache[chunk.documentID] {
                document = cached
            } else if let fetched = try memoryStore.fetchStudyDocument(id: chunk.documentID) {
                documentCache[chunk.documentID] = fetched
                document = fetched
            } else {
                document = nil
            }

            if let normalizedVersion, !normalizedVersion.isEmpty {
                guard let docVersion = document?.toolVersion,
                      Self.matchesToolVersion(documentVersion: docVersion, requestedVersion: normalizedVersion)
                else {
                    continue
                }
            }

            if let normalizedDomain, !normalizedDomain.isEmpty {
                let titleMatch = document?.title.lowercased().contains(normalizedDomain) ?? false
                let headingMatch = chunk.headingPath.lowercased().contains(normalizedDomain)
                let contentMatch = chunk.content.lowercased().contains(normalizedDomain)
                let licenseMatch = document?.licenseTag?.lowercased().contains(normalizedDomain) ?? false
                guard titleMatch || headingMatch || contentMatch || licenseMatch else {
                    continue
                }
            }

            // Reciprocal-rank score in (0, 1] preserving BM25 ordering from SQLite FTS5.
            let score = 1.0 / Double(rankIndex + 1)
            citations.append(
                StudySourceCitation(
                    chunkID: chunk.id,
                    documentTitle: document?.title ?? chunk.documentID,
                    headingPath: chunk.headingPath,
                    pageNumber: chunk.pageNumber,
                    toolVersion: document?.toolVersion,
                    content: chunk.content,
                    score: score
                )
            )
            if citations.count >= topK {
                break
            }
        }

        return citations
    }

    public func indexFetchedDoc(_ payload: FetchedDocPayload) async throws -> String {
        let documentID = "web-\(payload.contentSHA256.prefix(16))"
        let cleanTitle = payload.title?.trimmingCharacters(in: .whitespacesAndNewlines)
        let title = (cleanTitle?.isEmpty == false)
            ? cleanTitle!
            : "\(payload.toolName) \(payload.toolVersion)"

        let document = StudyDocument(
            id: documentID,
            title: title,
            fileHash: payload.contentSHA256,
            sourceURL: payload.finalURL.absoluteString,
            toolVersion: payload.toolVersion,
            licenseTag: "cached-web-doc",
            fetchedAt: payload.fetchedAt,
            indexedAt: Date()
        )

        let chunks = Self.chunkText(
            payload.content,
            documentID: documentID,
            defaultHeading: "\(payload.toolName) \(payload.toolVersion)",
            maxCharacters: maxChunkCharacters
        )
        try memoryStore.saveStudyDocument(document, chunks: chunks)
        return documentID
    }

    // MARK: - Version Boundary Matching

    /// Matches version strings on semantic/token boundaries so `"6.2"` matches `"6.2"`, `"6.2.1"`,
    /// and `"swift-6.2"`, while `"1"` never falsely matches `"16.0"` and `"6.2"` never matches `"6.20"`.
    public static func matchesToolVersion(
        documentVersion: String,
        requestedVersion: String
    ) -> Bool {
        let doc = normalizeVersionString(documentVersion)
        let req = normalizeVersionString(requestedVersion)
        guard !doc.isEmpty, !req.isEmpty else { return false }

        if versionTokenMatches(candidate: doc, requested: req) {
            return true
        }

        let docTokens = splitVersionTokens(doc)
        let reqTokens = splitVersionTokens(req)

        if reqTokens.count == 1, let singleReq = reqTokens.first {
            return docTokens.contains { versionTokenMatches(candidate: $0, requested: singleReq) }
        }
        return false
    }

    private static func normalizeVersionString(_ raw: String) -> String {
        var value = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if value.hasPrefix("v"),
           value.count > 1,
           value[value.index(after: value.startIndex)].isNumber
        {
            value.removeFirst()
        }
        return value
    }

    private static func splitVersionTokens(_ normalized: String) -> [String] {
        normalized
            .split { $0.isWhitespace || $0 == "-" || $0 == "_" || $0 == "/" }
            .map { normalizeVersionString(String($0)) }
            .filter { !$0.isEmpty }
    }

    private static func versionTokenMatches(candidate: String, requested: String) -> Bool {
        candidate == requested
            || candidate.hasPrefix(requested + ".")
            || candidate.hasPrefix(requested + "-")
    }

    // MARK: - Code-Fence-Aware Chunking Helper

    private static func chunkText(
        _ content: String,
        documentID: String,
        defaultHeading: String,
        maxCharacters: Int
    ) -> [DocumentChunk] {
        let trimmed = content.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            return []
        }

        var chunks: [DocumentChunk] = []
        var currentHeading = defaultHeading
        var buffer = ""
        var inCodeFence = false

        func flushBuffer() {
            let piece = buffer.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !piece.isEmpty else {
                buffer = ""
                return
            }
            let chunkID = "\(documentID)#chunk-\(chunks.count)"
            chunks.append(
                DocumentChunk(
                    id: chunkID,
                    documentID: documentID,
                    headingPath: currentHeading,
                    pageNumber: nil,
                    content: piece
                )
            )
            buffer = ""
        }

        for rawLine in trimmed.split(separator: "\n", omittingEmptySubsequences: false) {
            let line = String(rawLine)
            let stripped = line.trimmingCharacters(in: .whitespaces)

            if stripped.hasPrefix("```") || stripped.hasPrefix("~~~") {
                inCodeFence.toggle()
            }

            if !inCodeFence, stripped.hasPrefix("#") {
                let headingTitle = stripped.drop { $0 == "#" }.trimmingCharacters(in: .whitespaces)
                if !headingTitle.isEmpty {
                    flushBuffer()
                    currentHeading = headingTitle
                }
            }

            let candidateLength = buffer.isEmpty ? line.count : (buffer.count + 1 + line.count)
            if !inCodeFence, !buffer.isEmpty, candidateLength > maxCharacters {
                flushBuffer()
            }

            if buffer.isEmpty {
                buffer = line
            } else {
                buffer.append("\n")
                buffer.append(line)
            }
        }
        flushBuffer()

        if chunks.isEmpty {
            return [
                DocumentChunk(
                    id: "\(documentID)#chunk-0",
                    documentID: documentID,
                    headingPath: defaultHeading,
                    pageNumber: nil,
                    content: trimmed
                )
            ]
        }
        return chunks
    }
}
