import Foundation
import GRDB
import Testing
@testable import EndymionMemory

@Suite("Endymion Migrations, Cascades & FTS5", .timeLimit(.minutes(1)))
struct EndymionMigrationsTests {
    private static let expectedTables: Set<String> = [
        "learner_profile",
        "concept_node",
        "concept_edge",
        "misconception_log",
        "review_card",
        "study_document",
        "document_chunk",
        "document_chunk_fts",
        "tutor_session",
        "tutor_turn"
    ]

    @Test("In-memory database auto-runs migrations creating all 9 tables plus FTS5")
    func inMemoryCreatesAllSchemaTables() throws {
        let database = try EndymionDatabase.inMemory()
        let existingTables = try database.dbQueue.read { db in
            try String.fetchAll(
                db,
                sql: "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
        let tableSet = Set(existingTables)
        for expected in Self.expectedTables {
            #expect(tableSet.contains(expected), "Missing table '\(expected)'")
        }
    }

    @Test("Migrations are idempotent across repeated runs and file-backed reopen")
    func migrationsAreIdempotentAcrossReopen() throws {
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("endymion-migration-test-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let dbPath = tempDir.appendingPathComponent("endymion.sqlite").path
        let firstDB = try EndymionDatabase.open(atPath: dbPath)
        let firstStore = MemoryStore(database: firstDB)

        let concept = ConceptNode(id: "raft-election", domain: "Distributed Systems", title: "Raft Leader Election")
        try firstStore.upsertConcept(concept)

        // Running migrate() explicitly a second time must be a no-op.
        try EndymionMigrations.migrate(firstDB.dbQueue)

        // Reopening the same SQLite file auto-runs migrations without losing data.
        let reopenedDB = try EndymionDatabase.open(atPath: dbPath)
        let reopenedStore = MemoryStore(database: reopenedDB)
        let fetched = try reopenedStore.fetchConcept(id: "raft-election")
        #expect(fetched == concept)
    }

    @Test("Foreign key cascades clean dependent concept rows while preserving turns with NULL concept_id")
    func conceptDeletionCascadesAndSetsTurnConceptNull() throws {
        let database = try EndymionDatabase.inMemory()
        let store = MemoryStore(database: database)
        let t0 = Date(timeIntervalSince1970: 1_700_000_000)

        let profile = try store.fetchOrCreateDefaultProfile(now: t0)
        let mutex = ConceptNode(id: "mutex", domain: "Concurrency", title: "Mutex")
        let lockOrder = ConceptNode(id: "lock-order", domain: "Concurrency", title: "Lock Ordering")
        try store.upsertConcept(mutex)
        try store.upsertConcept(lockOrder)
        try store.addEdge(ConceptEdge(fromConceptID: "mutex", toConceptID: "lock-order", relationType: .prerequisiteOf))
        try store.recordMisconception(
            MisconceptionLog(
                id: "m1",
                conceptID: "mutex",
                falseBelief: "Mutex prevents all race conditions automatically",
                correctiveContrast: "Only data accessed under the same lock is protected",
                confidenceAtError: 3,
                recordedAt: t0
            )
        )
        try store.recordReview(conceptID: "mutex", rating: .good, now: t0)

        let session = TutorSession(
            id: "s1",
            profileID: profile.id,
            topicGoal: "Concurrency",
            modelID: "Qwen3.5-9B",
            startedAt: t0
        )
        try store.createSession(session)
        let turn = TutorTurn(
            id: "turn1",
            sessionID: session.id,
            conceptID: "mutex",
            role: .assistant,
            phase: "active_check",
            content: "What happens if thread B skips acquiring the mutex?",
            createdAt: t0
        )
        try store.appendTurn(turn)

        // Delete the concept node directly and verify cascade + SET NULL behavior.
        try database.dbQueue.write { db in
            try db.execute(sql: "DELETE FROM concept_node WHERE id = ?", arguments: ["mutex"])
        }

        #expect(try store.prerequisites(of: "lock-order").isEmpty)
        #expect(try store.unresolvedMisconceptions(forConcept: "mutex").isEmpty)
        #expect(try store.fetchReviewCard(forConcept: "mutex") == nil)

        let remainingTurns = try store.turns(forSession: session.id)
        let preservedTurn = try #require(remainingTurns.first)
        #expect(preservedTurn.id == "turn1")
        #expect(preservedTurn.conceptID == nil)

        // Deleting the session cascades to its turns.
        try database.dbQueue.write { db in
            try db.execute(sql: "DELETE FROM tutor_session WHERE id = ?", arguments: [session.id])
        }
        #expect(try store.turns(forSession: session.id).isEmpty)
    }

    @Test("FTS5 triggers stay in sync across insert, update, replace, and cascading document delete")
    func fts5TriggerSyncAndIntegrityCheck() throws {
        let database = try EndymionDatabase.inMemory()
        let store = MemoryStore(database: database)
        let t0 = Date(timeIntervalSince1970: 1_700_000_000)

        let doc = StudyDocument(
            id: "doc-raft",
            title: "Raft Paper Notes",
            fileHash: "sha256-abc",
            licenseTag: "CC0",
            indexedAt: t0
        )
        let chunk = DocumentChunk(
            id: "chunk-1",
            documentID: doc.id,
            headingPath: "Consensus > Raft > Safety",
            pageNumber: 4,
            content: "Raft elects a leader via randomized election timeouts and majority quorums."
        )
        try store.saveStudyDocument(doc, chunks: [chunk])

        // 1. Insert trigger indexed the chunk.
        let afterInsert = try store.searchChunksFTS(query: "quorum leader")
        #expect(afterInsert.map(\.id) == ["chunk-1"])

        // 2. Direct SQL UPDATE fires update trigger: old tokens disappear, new tokens appear.
        try database.dbQueue.write { db in
            try db.execute(
                sql: "UPDATE document_chunk SET content = ? WHERE id = ?",
                arguments: ["Write-ahead logging persists redo records before dirty page eviction.", "chunk-1"]
            )
        }
        #expect(try store.searchChunksFTS(query: "quorum").isEmpty)
        #expect(try store.searchChunksFTS(query: "eviction redo").map(\.id) == ["chunk-1"])

        // 3. INSERT OR REPLACE fires delete+insert triggers (guarded by PRAGMA recursive_triggers = ON).
        try database.dbQueue.write { db in
            try db.execute(
                sql: """
                    INSERT OR REPLACE INTO document_chunk (id, document_id, heading_path, page_number, content)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                arguments: ["chunk-1", doc.id, "Storage > B+ Trees", 9, "Page splits rebalance sibling keys."]
            )
        }
        #expect(try store.searchChunksFTS(query: "eviction").isEmpty)
        #expect(try store.searchChunksFTS(query: "rebalance sibling").map(\.id) == ["chunk-1"])

        // 4. Deleting parent study_document cascades to document_chunk and clears FTS5.
        try store.deleteStudyDocument(id: doc.id)
        #expect(try store.fetchChunks(forDocument: doc.id).isEmpty)
        #expect(try store.searchChunksFTS(query: "rebalance").isEmpty)

        // 5. SQLite's built-in FTS5 integrity-check confirms zero corruption or ghost rowids.
        try database.dbQueue.write { db in
            try db.execute(sql: "INSERT INTO document_chunk_fts(document_chunk_fts) VALUES('integrity-check')")
        }
    }

    @Test("FTS5 query sanitization handles code punctuation, reserved operators, and ranks multi-term hits first")
    func fts5HandlesSpecialSyntaxAndRanksMatches() throws {
        let database = try EndymionDatabase.inMemory()
        let store = MemoryStore(database: database)
        let t0 = Date(timeIntervalSince1970: 1_700_000_000)

        let doc = StudyDocument(id: "doc-cs", title: "CS Notes", fileHash: "hash1", indexedAt: t0)
        let c1 = DocumentChunk(
            id: "c-raft",
            documentID: doc.id,
            headingPath: "Distributed Systems > Split Brain",
            pageNumber: 1,
            content: "Raft prevents split brain by requiring a strict majority quorum for leader election."
        )
        let c2 = DocumentChunk(
            id: "c-raft-partial",
            documentID: doc.id,
            headingPath: "Notes > Miscellaneous",
            pageNumber: 2,
            content: "Raft uses replicated logs to synchronize state machines across replicas."
        )
        let c3 = DocumentChunk(
            id: "c-vm",
            documentID: doc.id,
            headingPath: "OS > Virtual Memory",
            pageNumber: 3,
            content: "Virtual memory translates virtual addresses via page tables with TLB caching."
        )
        try store.saveStudyDocument(doc, chunks: [c2, c1, c3])

        // Queries with FTS5 operators & C++/punctuated syntax must not throw syntax errors,
        // and multi-term + heading matches must strictly outrank partial content-only matches.
        let hits = try store.searchChunksFTS(query: "How AND NOT Raft: split-brain C++ (quorum)?")
        #expect(hits.map(\.id) == ["c-raft", "c-raft-partial"])

        // Punctuation-only or empty queries return empty results safely.
        #expect(try store.searchChunksFTS(query: "   --- ::: +++ ").isEmpty)
        #expect(try store.searchChunksFTS(query: "raft", limit: 0).isEmpty)
    }
}
