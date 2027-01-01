import Foundation
import GRDB

/// Typed domain errors thrown by `MemoryStore` and record decoding.
public enum MemoryStoreError: Error, LocalizedError, Sendable, Equatable {
    case cycleDetected(fromConceptID: String, toConceptID: String)
    case conceptNotFound(id: String)
    case profileNotFound(id: String)
    case turnNotFound(id: String)
    case chunkDocumentMismatch(chunkID: String, expectedDocumentID: String, actualDocumentID: String)
    case invalidPreferenceField(String)
    case invalidPreferenceValue(field: String, value: String)
    case corruptRecord(table: String, detail: String)

    public var errorDescription: String? {
        switch self {
        case let .cycleDetected(fromID, toID):
            return "Adding prerequisite edge '\(fromID)' -> '\(toID)' would introduce a cycle in the concept DAG."
        case let .conceptNotFound(id):
            return "Concept node '\(id)' was not found."
        case let .profileNotFound(id):
            return "Learner profile '\(id)' was not found."
        case let .turnNotFound(id):
            return "Tutor turn '\(id)' was not found."
        case let .chunkDocumentMismatch(chunkID, expected, actual):
            return "Document chunk '\(chunkID)' belongs to document '\(actual)', expected '\(expected)'."
        case let .invalidPreferenceField(field):
            return "Unknown learner preference field '\(field)'."
        case let .invalidPreferenceValue(field, value):
            return "Invalid value '\(value)' for learner preference field '\(field)'."
        case let .corruptRecord(table, detail):
            return "Corrupt record in '\(table)': \(detail)"
        }
    }
}

/// Thread-safe (`Sendable`) repository over `EndymionDatabase` owning LearnerProfile,
/// Concept DAG invariants, MisconceptionLog, FSRS ReviewCards, StudyDocuments/FTS5,
/// and TutorSession/Gold JSONL export.
public struct MemoryStore: Sendable {
    public let database: EndymionDatabase
    public let scheduler: FSRSScheduler

    public init(
        database: EndymionDatabase,
        scheduler: FSRSScheduler = FSRSScheduler()
    ) {
        self.database = database
        self.scheduler = scheduler
    }

    // MARK: - Learner Profile

    /// Returns the default learner profile, creating and persisting it atomically if absent.
    public func fetchOrCreateDefaultProfile(now: Date = Date()) throws -> LearnerProfile {
        try database.dbQueue.write { db in
            if let existing = try LearnerProfile.fetchOne(db, key: LearnerProfile.defaultID) {
                return existing
            }
            let profile = LearnerProfile(id: LearnerProfile.defaultID, updatedAt: now)
            try profile.insert(db)
            return profile
        }
    }

    /// Inserts or updates a learner profile.
    public func saveProfile(_ profile: LearnerProfile) throws {
        try database.dbQueue.write { db in
            try profile.save(db)
        }
    }

    /// Updates a single learner preference field by name and persists the updated profile.
    ///
    /// Supported fields (snake_case or camelCase):
    /// - `abstraction_direction` (`bottom_up`, `top_down`)
    /// - `pacing_mode` (`socratic`, `guided`, `rapid_review`)
    /// - `depth_target` (`practical_intuition`, `engineering_implementation`, `cs_rigor_and_proofs`)
    /// - `cognitive_budget` (`short`, `deep_focus`)
    /// - `anchor_domains` (JSON array string like `["Swift/iOS","Git"]` or comma-separated list)
    /// - `add_anchor_domain` (appends one domain if not already present)
    /// - `remove_anchor_domain` (removes matching domain)
    @discardableResult
    public func updatePreference(
        field: String,
        value: String,
        profileID: String = LearnerProfile.defaultID,
        now: Date = Date()
    ) throws -> LearnerProfile {
        let normalizedField = field.trimmingCharacters(in: .whitespacesAndNewlines)
        let trimmedValue = value.trimmingCharacters(in: .whitespacesAndNewlines)

        return try database.dbQueue.write { db in
            var profile: LearnerProfile
            if let existing = try LearnerProfile.fetchOne(db, key: profileID) {
                profile = existing
            } else if profileID == LearnerProfile.defaultID {
                profile = LearnerProfile(id: LearnerProfile.defaultID, updatedAt: now)
            } else {
                throw MemoryStoreError.profileNotFound(id: profileID)
            }

            switch normalizedField {
            case "abstraction_direction", "abstractionDirection":
                guard let parsed = AbstractionDirection(rawValue: trimmedValue) else {
                    throw MemoryStoreError.invalidPreferenceValue(field: normalizedField, value: value)
                }
                profile.abstractionDirection = parsed

            case "pacing_mode", "pacingMode":
                guard let parsed = PacingMode(rawValue: trimmedValue) else {
                    throw MemoryStoreError.invalidPreferenceValue(field: normalizedField, value: value)
                }
                profile.pacingMode = parsed

            case "depth_target", "depthTarget":
                guard let parsed = DepthTarget(rawValue: trimmedValue) else {
                    throw MemoryStoreError.invalidPreferenceValue(field: normalizedField, value: value)
                }
                profile.depthTarget = parsed

            case "cognitive_budget", "cognitiveBudget":
                guard let parsed = CognitiveBudget(rawValue: trimmedValue) else {
                    throw MemoryStoreError.invalidPreferenceValue(field: normalizedField, value: value)
                }
                profile.cognitiveBudget = parsed

            case "anchor_domains", "anchorDomains":
                profile.anchorDomains = try parseAnchorDomains(trimmedValue, field: normalizedField)

            case "add_anchor_domain", "addAnchorDomain":
                guard !trimmedValue.isEmpty else {
                    throw MemoryStoreError.invalidPreferenceValue(field: normalizedField, value: value)
                }
                if !profile.anchorDomains.contains(trimmedValue) {
                    profile.anchorDomains.append(trimmedValue)
                }

            case "remove_anchor_domain", "removeAnchorDomain":
                profile.anchorDomains.removeAll { $0 == trimmedValue }

            default:
                throw MemoryStoreError.invalidPreferenceField(field)
            }

            profile.updatedAt = now
            try profile.save(db)
            return profile
        }
    }

    private func parseAnchorDomains(_ rawValue: String, field: String) throws -> [String] {
        if rawValue.isEmpty {
            return []
        }
        if rawValue.hasPrefix("[") {
            do {
                let decoded = try JSONDecoder().decode([String].self, from: Data(rawValue.utf8))
                return deduplicatedTrimmed(decoded)
            } catch {
                throw MemoryStoreError.invalidPreferenceValue(field: field, value: rawValue)
            }
        }
        let parts = rawValue.split(separator: ",").map(String.init)
        return deduplicatedTrimmed(parts)
    }

    private func deduplicatedTrimmed(_ items: [String]) -> [String] {
        var seen = Set<String>()
        var result: [String] = []
        for item in items {
            let trimmed = item.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty else { continue }
            if seen.insert(trimmed).inserted {
                result.append(trimmed)
            }
        }
        return result
    }

    // MARK: - Concept DAG

    /// Inserts or updates a concept node.
    public func upsertConcept(_ concept: ConceptNode) throws {
        try database.dbQueue.write { db in
            try concept.save(db)
        }
    }

    /// Fetches a concept node by ID.
    public func fetchConcept(id: String) throws -> ConceptNode? {
        try database.dbQueue.read { db in
            try ConceptNode.fetchOne(db, key: id)
        }
    }

    /// Lists concept nodes, optionally filtered to a single domain, in deterministic order.
    public func listConcepts(domain: String? = nil) throws -> [ConceptNode] {
        try database.dbQueue.read { db in
            if let domain {
                return try ConceptNode.fetchAll(
                    db,
                    sql: """
                        SELECT * FROM concept_node
                        WHERE domain = ?
                        ORDER BY title COLLATE NOCASE ASC, id ASC
                        """,
                    arguments: [domain]
                )
            }
            return try ConceptNode.fetchAll(
                db,
                sql: """
                    SELECT * FROM concept_node
                    ORDER BY domain COLLATE NOCASE ASC, title COLLATE NOCASE ASC, id ASC
                    """
            )
        }
    }

    /// Case-insensitive substring search across concept title, domain, and learner summary.
    public func searchConcepts(query: String) throws -> [ConceptNode] {
        let trimmed = query.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return [] }

        let escaped = Self.escapeLikePattern(trimmed)
        let containsPattern = "%\(escaped)%"
        let prefixPattern = "\(escaped)%"

        return try database.dbQueue.read { db in
            try ConceptNode.fetchAll(
                db,
                sql: """
                    SELECT * FROM concept_node
                    WHERE title LIKE ? ESCAPE '\\' COLLATE NOCASE
                       OR domain LIKE ? ESCAPE '\\' COLLATE NOCASE
                       OR COALESCE(summary_in_own_words, '') LIKE ? ESCAPE '\\' COLLATE NOCASE
                    ORDER BY
                        CASE
                            WHEN title LIKE ? ESCAPE '\\' COLLATE NOCASE THEN 0
                            WHEN title LIKE ? ESCAPE '\\' COLLATE NOCASE THEN 1
                            ELSE 2
                        END,
                        title COLLATE NOCASE ASC,
                        id ASC
                    """,
                arguments: [
                    containsPattern,
                    containsPattern,
                    containsPattern,
                    prefixPattern,
                    containsPattern
                ]
            )
        }
    }

    /// Adds a directed or associative edge between two concepts.
    ///
    /// For `.prerequisiteOf` edges, enforces a strict DAG invariant atomically inside the write
    /// transaction: rejects both self-loops and multi-hop cycles with `MemoryStoreError.cycleDetected`.
    /// Duplicate edges are handled idempotently while preserving foreign-key checks.
    public func addEdge(_ edge: ConceptEdge) throws {
        try database.dbQueue.write { db in
            if edge.relationType == .prerequisiteOf {
                if edge.fromConceptID == edge.toConceptID {
                    throw MemoryStoreError.cycleDetected(
                        fromConceptID: edge.fromConceptID,
                        toConceptID: edge.toConceptID
                    )
                }

                // If `fromConceptID` is already reachable from `toConceptID` along `.prerequisiteOf`,
                // adding `fromConceptID -> toConceptID` would close a cycle.
                let closesCycle = try Int.fetchOne(
                    db,
                    sql: """
                        WITH RECURSIVE reachable(node_id) AS (
                            SELECT to_concept_id
                            FROM concept_edge
                            WHERE from_concept_id = ? AND relation_type = ?
                            UNION
                            SELECT e.to_concept_id
                            FROM concept_edge e
                            JOIN reachable r ON e.from_concept_id = r.node_id
                            WHERE e.relation_type = ?
                        )
                        SELECT 1 FROM reachable WHERE node_id = ? LIMIT 1
                        """,
                    arguments: [
                        edge.toConceptID,
                        ConceptRelationType.prerequisiteOf.rawValue,
                        ConceptRelationType.prerequisiteOf.rawValue,
                        edge.fromConceptID
                    ]
                ) != nil

                if closesCycle {
                    throw MemoryStoreError.cycleDetected(
                        fromConceptID: edge.fromConceptID,
                        toConceptID: edge.toConceptID
                    )
                }
            }

            try db.execute(
                sql: """
                    INSERT INTO concept_edge (from_concept_id, to_concept_id, relation_type)
                    VALUES (?, ?, ?)
                    ON CONFLICT (from_concept_id, to_concept_id, relation_type) DO NOTHING
                    """,
                arguments: [
                    edge.fromConceptID,
                    edge.toConceptID,
                    edge.relationType.rawValue
                ]
            )
        }
    }

    /// Lists outgoing edges from `conceptID`, optionally filtered by `relationType`.
    public func edges(
        from conceptID: String,
        relationType: ConceptRelationType? = nil
    ) throws -> [ConceptEdge] {
        try database.dbQueue.read { db in
            if let relationType {
                return try ConceptEdge.fetchAll(
                    db,
                    sql: """
                        SELECT * FROM concept_edge
                        WHERE from_concept_id = ? AND relation_type = ?
                        ORDER BY to_concept_id ASC
                        """,
                    arguments: [conceptID, relationType.rawValue]
                )
            }
            return try ConceptEdge.fetchAll(
                db,
                sql: """
                    SELECT * FROM concept_edge
                    WHERE from_concept_id = ?
                    ORDER BY relation_type ASC, to_concept_id ASC
                    """,
                arguments: [conceptID]
            )
        }
    }

    /// Returns all direct prerequisites `P` where `P --prerequisite_of--> conceptID`.
    public func prerequisites(of conceptID: String) throws -> [ConceptNode] {
        try database.dbQueue.read { db in
            try ConceptNode.fetchAll(
                db,
                sql: """
                    SELECT n.*
                    FROM concept_node n
                    JOIN concept_edge e ON e.from_concept_id = n.id
                    WHERE e.to_concept_id = ? AND e.relation_type = ?
                    ORDER BY n.title COLLATE NOCASE ASC, n.id ASC
                    """,
                arguments: [conceptID, ConceptRelationType.prerequisiteOf.rawValue]
            )
        }
    }

    /// Returns all direct dependents `D` where `conceptID --prerequisite_of--> D`.
    public func dependents(of conceptID: String) throws -> [ConceptNode] {
        try database.dbQueue.read { db in
            try ConceptNode.fetchAll(
                db,
                sql: """
                    SELECT n.*
                    FROM concept_node n
                    JOIN concept_edge e ON e.to_concept_id = n.id
                    WHERE e.from_concept_id = ? AND e.relation_type = ?
                    ORDER BY n.title COLLATE NOCASE ASC, n.id ASC
                    """,
                arguments: [conceptID, ConceptRelationType.prerequisiteOf.rawValue]
            )
        }
    }

    /// Computes a deterministic topological study order (prerequisites before dependents)
    /// using Kahn's algorithm on the full prerequisite DAG, then filtering by `domain` when
    /// specified so cross-domain transitive prerequisites are preserved.
    public func topologicalOrder(forDomain domain: String? = nil) throws -> [ConceptNode] {
        let (nodes, edges): ([ConceptNode], [ConceptEdge]) = try database.dbQueue.read { db in
            let fetchedNodes = try ConceptNode.fetchAll(db, sql: "SELECT * FROM concept_node")
            let fetchedEdges = try ConceptEdge.fetchAll(
                db,
                sql: "SELECT * FROM concept_edge WHERE relation_type = ?",
                arguments: [ConceptRelationType.prerequisiteOf.rawValue]
            )
            return (fetchedNodes, fetchedEdges)
        }

        let nodeByID = Dictionary(uniqueKeysWithValues: nodes.map { ($0.id, $0) })
        var inDegree: [String: Int] = Dictionary(uniqueKeysWithValues: nodes.map { ($0.id, 0) })
        var adjacency: [String: [String]] = [:]

        for edge in edges {
            guard nodeByID[edge.fromConceptID] != nil, nodeByID[edge.toConceptID] != nil else {
                continue
            }
            adjacency[edge.fromConceptID, default: []].append(edge.toConceptID)
            inDegree[edge.toConceptID, default: 0] += 1
        }

        func sortOrder(_ lhsID: String, _ rhsID: String) -> Bool {
            guard let lhs = nodeByID[lhsID], let rhs = nodeByID[rhsID] else {
                return lhsID < rhsID
            }
            let titleCompare = lhs.title.caseInsensitiveCompare(rhs.title)
            if titleCompare != .orderedSame {
                return titleCompare == .orderedAscending
            }
            return lhs.id < rhs.id
        }

        var ready = inDegree.compactMap { $0.value == 0 ? $0.key : nil }.sorted(by: sortOrder)
        var ordered: [ConceptNode] = []
        ordered.reserveCapacity(nodes.count)

        while !ready.isEmpty {
            let currentID = ready.removeFirst()
            if let node = nodeByID[currentID] {
                ordered.append(node)
            }

            var addedReadyNode = false
            for nextID in adjacency[currentID] ?? [] {
                guard let remaining = inDegree[nextID] else { continue }
                let updated = remaining - 1
                inDegree[nextID] = updated
                if updated == 0 {
                    ready.append(nextID)
                    addedReadyNode = true
                }
            }
            if addedReadyNode {
                ready.sort(by: sortOrder)
            }
        }

        if ordered.count != nodes.count {
            let cyclicID = inDegree.filter { $0.value > 0 }.keys.min() ?? "unknown"
            throw MemoryStoreError.cycleDetected(fromConceptID: cyclicID, toConceptID: cyclicID)
        }

        if let domain {
            return ordered.filter { $0.domain == domain }
        }
        return ordered
    }

    // MARK: - Misconceptions

    /// Records a misconception linked to a concept node.
    public func recordMisconception(_ misconception: MisconceptionLog) throws {
        try database.dbQueue.write { db in
            try misconception.save(db)
        }
    }

    /// Marks an existing misconception as resolved (idempotent).
    public func resolveMisconception(id: String) throws {
        try database.dbQueue.write { db in
            try db.execute(
                sql: "UPDATE misconception_log SET resolved = 1 WHERE id = ?",
                arguments: [id]
            )
        }
    }

    /// Lists unresolved misconceptions for a concept, most recent first.
    public func unresolvedMisconceptions(forConcept conceptID: String) throws -> [MisconceptionLog] {
        try database.dbQueue.read { db in
            try MisconceptionLog.fetchAll(
                db,
                sql: """
                    SELECT * FROM misconception_log
                    WHERE concept_id = ? AND resolved = 0
                    ORDER BY recorded_at DESC, id ASC
                    """,
                arguments: [conceptID]
            )
        }
    }

    // MARK: - Review Cards & FSRS

    /// Inserts or updates the FSRS review card for its concept.
    ///
    /// Replaces any prior card row associated with the same `conceptID` cleanly so the
    /// one-card-per-concept uniqueness invariant is preserved even if a new card ID is supplied.
    public func upsertReviewCard(_ card: ReviewCard) throws {
        try database.dbQueue.write { db in
            try db.execute(
                sql: "DELETE FROM review_card WHERE concept_id = ? AND id != ?",
                arguments: [card.conceptID, card.id]
            )
            try card.save(db)
        }
    }

    /// Fetches the FSRS review card for `conceptID`, if one exists.
    public func fetchReviewCard(forConcept conceptID: String) throws -> ReviewCard? {
        try database.dbQueue.read { db in
            try ReviewCard.fetchOne(
                db,
                sql: "SELECT * FROM review_card WHERE concept_id = ?",
                arguments: [conceptID]
            )
        }
    }

    /// Returns review cards due on or before `asOf`, ordered earliest-due first.
    public func dueReviewCards(asOf date: Date = Date(), limit: Int? = nil) throws -> [ReviewCard] {
        if let limit, limit <= 0 {
            return []
        }

        return try database.dbQueue.read { db in
            if let limit {
                return try ReviewCard.fetchAll(
                    db,
                    sql: """
                        SELECT * FROM review_card
                        WHERE due_at <= ?
                        ORDER BY due_at ASC, id ASC
                        LIMIT ?
                        """,
                    arguments: [date, limit]
                )
            }
            return try ReviewCard.fetchAll(
                db,
                sql: """
                    SELECT * FROM review_card
                    WHERE due_at <= ?
                    ORDER BY due_at ASC, id ASC
                    """,
                arguments: [date]
            )
        }
    }

    /// Schedules and persists an FSRS review for `conceptID`, creating a card on first review.
    @discardableResult
    public func recordReview(
        conceptID: String,
        rating: FSRSRating,
        now: Date = Date(),
        highConfidenceError: Bool = false,
        desiredRetention: Double = FSRSScheduler.defaultDesiredRetention
    ) throws -> FSRSScheduleResult {
        try database.dbQueue.write { db in
            guard try ConceptNode.exists(db, key: conceptID) else {
                throw MemoryStoreError.conceptNotFound(id: conceptID)
            }

            let existingCard = try ReviewCard.fetchOne(
                db,
                sql: "SELECT * FROM review_card WHERE concept_id = ?",
                arguments: [conceptID]
            ) ?? ReviewCard(conceptID: conceptID, dueAt: now)

            let result = scheduler.schedule(
                card: existingCard,
                rating: rating,
                now: now,
                desiredRetention: desiredRetention,
                highConfidenceError: highConfidenceError
            )

            try result.card.save(db)
            return result
        }
    }

    // MARK: - Study Documents & RAG Chunks

    /// Atomically saves a study document and replaces its indexed chunks (keeping FTS5 in sync).
    public func saveStudyDocument(_ document: StudyDocument, chunks: [DocumentChunk]) throws {
        for chunk in chunks where chunk.documentID != document.id {
            throw MemoryStoreError.chunkDocumentMismatch(
                chunkID: chunk.id,
                expectedDocumentID: document.id,
                actualDocumentID: chunk.documentID
            )
        }

        try database.dbQueue.write { db in
            try document.save(db)
            try db.execute(
                sql: "DELETE FROM document_chunk WHERE document_id = ?",
                arguments: [document.id]
            )
            for chunk in chunks {
                try chunk.insert(db)
            }
        }
    }

    /// Fetches a study document by ID.
    public func fetchStudyDocument(id: String) throws -> StudyDocument? {
        try database.dbQueue.read { db in
            try StudyDocument.fetchOne(db, key: id)
        }
    }

    /// Lists all indexed study documents, most recently indexed first.
    public func listStudyDocuments() throws -> [StudyDocument] {
        try database.dbQueue.read { db in
            try StudyDocument.fetchAll(
                db,
                sql: """
                    SELECT * FROM study_document
                    ORDER BY indexed_at DESC, title COLLATE NOCASE ASC, id ASC
                    """
            )
        }
    }

    /// Deletes a study document and cascades removal to its chunks and FTS5 index entries.
    public func deleteStudyDocument(id: String) throws {
        try database.dbQueue.write { db in
            try db.execute(
                sql: "DELETE FROM study_document WHERE id = ?",
                arguments: [id]
            )
        }
    }

    /// Fetches all chunks for a document in original page/insertion order.
    public func fetchChunks(forDocument documentID: String) throws -> [DocumentChunk] {
        try database.dbQueue.read { db in
            try DocumentChunk.fetchAll(
                db,
                sql: """
                    SELECT * FROM document_chunk
                    WHERE document_id = ?
                    ORDER BY
                        CASE WHEN page_number IS NULL THEN 1 ELSE 0 END ASC,
                        page_number ASC,
                        rowid ASC
                    """,
                arguments: [documentID]
            )
        }
    }

    /// Fetches all chunks that carry quantized Int8 embeddings and scale factors.
    public func fetchAllEmbeddedChunks() throws -> [DocumentChunk] {
        try database.dbQueue.read { db in
            try DocumentChunk.fetchAll(
                db,
                sql: """
                    SELECT * FROM document_chunk
                    WHERE embedding_int8 IS NOT NULL
                      AND embedding_scale IS NOT NULL
                    ORDER BY document_id ASC, rowid ASC
                    """
            )
        }
    }

    /// Runs BM25-ranked full-text search against `document_chunk_fts` using safe token quoting.
    public func searchChunksFTS(query: String, limit: Int = 10) throws -> [DocumentChunk] {
        guard limit > 0, let matchQuery = Self.buildSafeFTS5Query(from: query) else {
            return []
        }

        return try database.dbQueue.read { db in
            try DocumentChunk.fetchAll(
                db,
                sql: """
                    SELECT c.*
                    FROM document_chunk_fts
                    JOIN document_chunk c ON c.rowid = document_chunk_fts.rowid
                    WHERE document_chunk_fts MATCH ?
                    ORDER BY bm25(document_chunk_fts, 2.0, 1.0) ASC, c.rowid ASC
                    LIMIT ?
                    """,
                arguments: [matchQuery, limit]
            )
        }
    }

    // MARK: - Tutor Sessions, Turns & Gold JSONL Export

    /// Creates or updates a tutoring session.
    public func createSession(_ session: TutorSession) throws {
        try database.dbQueue.write { db in
            try session.save(db)
        }
    }

    /// Lists tutoring sessions (optionally filtered by profile), newest first.
    public func listSessions(profileID: String? = nil) throws -> [TutorSession] {
        try database.dbQueue.read { db in
            if let profileID {
                return try TutorSession.fetchAll(
                    db,
                    sql: """
                        SELECT * FROM tutor_session
                        WHERE profile_id = ?
                        ORDER BY started_at DESC, id ASC
                        """,
                    arguments: [profileID]
                )
            }
            return try TutorSession.fetchAll(
                db,
                sql: """
                    SELECT * FROM tutor_session
                    ORDER BY started_at DESC, id ASC
                    """
            )
        }
    }

    /// Appends (inserts or updates) a conversation turn to a session.
    public func appendTurn(_ turn: TutorTurn) throws {
        try database.dbQueue.write { db in
            try turn.save(db)
        }
    }

    /// Returns all turns for a session in chronological order.
    public func turns(forSession sessionID: String) throws -> [TutorTurn] {
        try database.dbQueue.read { db in
            try TutorTurn.fetchAll(
                db,
                sql: """
                    SELECT * FROM tutor_turn
                    WHERE session_id = ?
                    ORDER BY created_at ASC, rowid ASC
                    """,
                arguments: [sessionID]
            )
        }
    }

    /// Promotes a turn to a gold training example, optionally storing human-edited gold content.
    public func markTurnGold(turnID: String, editedContent: String? = nil) throws {
        try database.dbQueue.write { db in
            guard var turn = try TutorTurn.fetchOne(db, key: turnID) else {
                throw MemoryStoreError.turnNotFound(id: turnID)
            }
            turn.isGoldExample = true
            turn.editedGoldContent = editedContent
            try turn.update(db)
        }
    }

    /// Exports all sessions containing at least one gold-tagged turn as OpenAI/Qwen chat JSONL
    /// (`{"messages":[{"role":"...","content":"..."}]}` per line) for offline `mlx-lm` training.
    ///
    /// For gold-tagged turns that carry `editedGoldContent`, the edited content replaces the
    /// original model content in the exported message.
    public func exportGoldSessionsJSONL() throws -> String {
        let goldSessionsWithTurns: [(TutorSession, [TutorTurn])] = try database.dbQueue.read { db in
            let sessions = try TutorSession.fetchAll(
                db,
                sql: """
                    SELECT DISTINCT s.*
                    FROM tutor_session s
                    JOIN tutor_turn t ON t.session_id = s.id
                    WHERE t.is_gold_example = 1
                    ORDER BY s.started_at ASC, s.id ASC
                    """
            )

            return try sessions.map { session in
                let sessionTurns = try TutorTurn.fetchAll(
                    db,
                    sql: """
                        SELECT * FROM tutor_turn
                        WHERE session_id = ?
                        ORDER BY created_at ASC, rowid ASC
                        """,
                    arguments: [session.id]
                )
                return (session, sessionTurns)
            }
        }

        guard !goldSessionsWithTurns.isEmpty else {
            return ""
        }

        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        let decoder = JSONDecoder()

        var lines: [String] = []
        lines.reserveCapacity(goldSessionsWithTurns.count)

        for (_, sessionTurns) in goldSessionsWithTurns {
            var messages: [GoldJSONLMessage] = []
            messages.reserveCapacity(sessionTurns.count)

            for turn in sessionTurns {
                let effectiveContent: String
                if turn.isGoldExample, let edited = turn.editedGoldContent {
                    effectiveContent = edited
                } else {
                    effectiveContent = turn.content
                }

                let parsedToolCalls: [[String: JSONValue]]?
                if let rawTools = turn.toolCallsJSON?.trimmingCharacters(in: .whitespacesAndNewlines),
                   !rawTools.isEmpty {
                    let decodedCalls: [[String: JSONValue]]
                    do {
                        decodedCalls = try decoder.decode([[String: JSONValue]].self, from: Data(rawTools.utf8))
                    } catch {
                        throw MemoryStoreError.corruptRecord(
                            table: TutorTurn.databaseTableName,
                            detail: "Malformed tool_calls_json on turn '\(turn.id)' (expected JSON array of objects): \(error.localizedDescription)"
                        )
                    }
                    parsedToolCalls = decodedCalls.isEmpty ? nil : decodedCalls
                } else {
                    parsedToolCalls = nil
                }

                messages.append(
                    GoldJSONLMessage(
                        role: turn.role.rawValue,
                        content: effectiveContent,
                        toolCalls: parsedToolCalls
                    )
                )
            }

            let record = GoldJSONLConversation(messages: messages)
            let jsonData = try encoder.encode(record)
            guard let line = String(data: jsonData, encoding: .utf8) else {
                throw MemoryStoreError.corruptRecord(
                    table: TutorTurn.databaseTableName,
                    detail: "Failed to serialize gold session line as UTF-8"
                )
            }
            lines.append(line)
        }

        return lines.joined(separator: "\n")
    }

    // MARK: - Helpers

    private static func escapeLikePattern(_ input: String) -> String {
        input
            .replacingOccurrences(of: "\\", with: "\\\\")
            .replacingOccurrences(of: "%", with: "\\%")
            .replacingOccurrences(of: "_", with: "\\_")
    }

    /// Converts arbitrary user input into a safe FTS5 `OR` query with every token quoted,
    /// avoiding FTS5 syntax errors on operators (`AND`, `NOT`, `NEAR`) and code punctuation (`C++`, `::`, `-`).
    private static func buildSafeFTS5Query(from rawQuery: String) -> String? {
        var tokens: [String] = []
        var current = ""

        for scalar in rawQuery.unicodeScalars {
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

        guard !tokens.isEmpty else {
            return nil
        }

        var seen = Set<String>()
        var quotedTerms: [String] = []
        for token in tokens {
            let lower = token.lowercased()
            if seen.insert(lower).inserted {
                let escaped = token.replacingOccurrences(of: "\"", with: "\"\"")
                quotedTerms.append("\"\(escaped)\"")
            }
        }

        return quotedTerms.joined(separator: " OR ")
    }
}

// MARK: - Gold JSONL Serialization Helpers

private struct GoldJSONLConversation: Encodable, Sendable {
    let messages: [GoldJSONLMessage]
}

private struct GoldJSONLMessage: Encodable, Sendable {
    let role: String
    let content: String
    let toolCalls: [[String: JSONValue]]?

    enum CodingKeys: String, CodingKey {
        case role
        case content
        case toolCalls = "tool_calls"
    }

    func encode(to encoder: any Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(role, forKey: .role)
        try container.encode(content, forKey: .content)
        if let toolCalls {
            try container.encode(toolCalls, forKey: .toolCalls)
        }
    }
}

private enum JSONValue: Codable, Sendable, Equatable {
    case string(String)
    case int(Int)
    case double(Double)
    case bool(Bool)
    case array([JSONValue])
    case object([String: JSONValue])
    case null

    init(from decoder: any Decoder) throws {
        let container = try decoder.singleValueContainer()
        if container.decodeNil() {
            self = .null
        } else if let value = try? container.decode(Bool.self) {
            self = .bool(value)
        } else if let value = try? container.decode(Int.self) {
            self = .int(value)
        } else if let value = try? container.decode(Double.self) {
            self = .double(value)
        } else if let value = try? container.decode(String.self) {
            self = .string(value)
        } else if let value = try? container.decode([JSONValue].self) {
            self = .array(value)
        } else if let value = try? container.decode([String: JSONValue].self) {
            self = .object(value)
        } else {
            throw DecodingError.dataCorruptedError(
                in: container,
                debugDescription: "Unsupported JSON value"
            )
        }
    }

    func encode(to encoder: any Encoder) throws {
        var container = encoder.singleValueContainer()
        switch self {
        case let .string(value):
            try container.encode(value)
        case let .int(value):
            try container.encode(value)
        case let .double(value):
            try container.encode(value)
        case let .bool(value):
            try container.encode(value)
        case let .array(value):
            try container.encode(value)
        case let .object(value):
            try container.encode(value)
        case .null:
            try container.encodeNil()
        }
    }
}
