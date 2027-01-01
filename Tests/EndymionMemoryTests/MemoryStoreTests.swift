import Foundation
import GRDB
import Testing
@testable import EndymionMemory

@Suite("MemoryStore Workflows & Gold JSONL Export", .timeLimit(.minutes(1)))
struct MemoryStoreTests {
    private let baseTime = Date(timeIntervalSince1970: 1_700_000_000)

    private func makeStore() throws -> MemoryStore {
        let db = try EndymionDatabase.inMemory()
        return MemoryStore(database: db)
    }

    @Test("LearnerProfile round-trips typed enums and JSON arrays cleanly")
    func learnerProfileRoundTripAndPreferenceUpdates() throws {
        let store = try makeStore()

        let created = try store.fetchOrCreateDefaultProfile(now: baseTime)
        let fetchedAgain = try store.fetchOrCreateDefaultProfile(now: baseTime.addingTimeInterval(60))
        #expect(created == fetchedAgain)

        let analogy = EffectiveAnalogy(
            conceptTitle: "Write-Ahead Log",
            anchorDomain: "Git",
            analogy: "Append-only journal entries act like git commits before updating working files.",
            breakdownNote: "WAL entries are truncated on checkpointing whereas git keeps full history.",
            recordedAt: Date(timeIntervalSince1970: 1_700_000_123.5)
        )
        var updated = created
        updated.anchorDomains = ["Swift/iOS", "Git", "Relational SQL"]
        updated.abstractionDirection = .topDown
        updated.pacingMode = .guided
        updated.depthTarget = .csRigorAndProofs
        updated.cognitiveBudget = .short
        updated.effectiveAnalogies = [analogy]
        updated.updatedAt = baseTime.addingTimeInterval(120)

        try store.saveProfile(updated)
        let reloaded = try store.fetchOrCreateDefaultProfile()
        #expect(reloaded == updated)

        // Verify the underlying SQLite columns actually store valid JSON arrays.
        let rawColumns = try store.database.dbQueue.read { db in
            try Row.fetchOne(
                db,
                sql: "SELECT anchor_domains_json, effective_analogies_json FROM learner_profile WHERE id = ?",
                arguments: [LearnerProfile.defaultID]
            )
        }
        let rawRow = try #require(rawColumns)
        let rawAnchorJSON: String = rawRow["anchor_domains_json"]
        let rawAnalogiesJSON: String = rawRow["effective_analogies_json"]
        #expect(rawAnchorJSON == #"["Swift/iOS","Git","Relational SQL"]"#)
        let decodedAnalogies = try JSONSerialization.jsonObject(with: Data(rawAnalogiesJSON.utf8)) as? [[String: Any]]
        #expect(decodedAnalogies?.first?["concept_title"] as? String == "Write-Ahead Log")

        // Exercise updatePreference across enum and array fields.
        let afterPacing = try store.updatePreference(field: "pacing_mode", value: "rapid_review", now: baseTime.addingTimeInterval(180))
        #expect(afterPacing.pacingMode == .rapidReview)

        let afterAddDomain = try store.updatePreference(field: "add_anchor_domain", value: "Music/Audio")
        #expect(afterAddDomain.anchorDomains.contains("Music/Audio"))

        let afterJSONDomains = try store.updatePreference(field: "anchor_domains", value: #"["Swift/iOS", "Compilers"]"#)
        #expect(afterJSONDomains.anchorDomains == ["Swift/iOS", "Compilers"])

        let afterRemoveDomain = try store.updatePreference(field: "remove_anchor_domain", value: "Compilers")
        #expect(afterRemoveDomain.anchorDomains == ["Swift/iOS"])

        #expect(throws: MemoryStoreError.invalidPreferenceField("vark_style")) {
            try store.updatePreference(field: "vark_style", value: "visual")
        }
        #expect(throws: MemoryStoreError.invalidPreferenceValue(field: "pacing_mode", value: "turbo")) {
            try store.updatePreference(field: "pacing_mode", value: "turbo")
        }
    }

    @Test("Misconception lifecycle tracks unresolved items and resolves idempotently")
    func misconceptionLifecycle() throws {
        let store = try makeStore()
        try store.upsertConcept(ConceptNode(id: "false-sharing", domain: "Concurrency", title: "False Sharing"))

        let m1 = MisconceptionLog(
            id: "m1",
            conceptID: "false-sharing",
            falseBelief: "Two distinct atomic variables never contend.",
            correctiveContrast: "Independent variables sharing a 64-byte cache line bounce ownership across cores.",
            confidenceAtError: 3,
            recordedAt: baseTime
        )
        let m2 = MisconceptionLog(
            id: "m2",
            conceptID: "false-sharing",
            falseBelief: "Marking variables volatile eliminates cache-line ping-pong.",
            correctiveContrast: "Padding/alignment to cache-line size separates ownership, not volatile reads.",
            confidenceAtError: 2,
            recordedAt: baseTime.addingTimeInterval(300)
        )
        try store.recordMisconception(m1)
        try store.recordMisconception(m2)

        let unresolved = try store.unresolvedMisconceptions(forConcept: "false-sharing")
        #expect(unresolved.map(\.id) == ["m2", "m1"])

        try store.resolveMisconception(id: "m1")
        try store.resolveMisconception(id: "m1") // idempotent

        let remaining = try store.unresolvedMisconceptions(forConcept: "false-sharing")
        #expect(remaining.map(\.id) == ["m2"])
    }

    @Test("ReviewCard upsert, due ordering, and hypercorrection recordReview persist cleanly")
    func reviewCardsAndRecordReview() throws {
        let store = try makeStore()
        try store.upsertConcept(ConceptNode(id: "c1", domain: "OS", title: "Page Tables"))
        try store.upsertConcept(ConceptNode(id: "c2", domain: "OS", title: "TLB Shootdown"))

        // Recording a review for a missing concept throws conceptNotFound.
        #expect(throws: MemoryStoreError.conceptNotFound(id: "does-not-exist")) {
            try store.recordReview(conceptID: "does-not-exist", rating: .good, now: baseTime)
        }

        // Compare normal error vs high-confidence error scheduled through MemoryStore.
        let normal = try store.recordReview(
            conceptID: "c1",
            rating: .again,
            now: baseTime,
            highConfidenceError: false
        )
        let hyper = try store.recordReview(
            conceptID: "c2",
            rating: .again,
            now: baseTime,
            highConfidenceError: true
        )

        #expect(hyper.card.dueAt < normal.card.dueAt)
        #expect(try store.fetchReviewCard(forConcept: "c2")?.id == hyper.card.id)

        // At a timestamp between hyper.dueAt and normal.dueAt, only c2 is due.
        let midpoint = Date(
            timeIntervalSince1970: (hyper.card.dueAt.timeIntervalSince1970 + normal.card.dueAt.timeIntervalSince1970) / 2.0
        )
        let dueMidpoint = try store.dueReviewCards(asOf: midpoint)
        #expect(dueMidpoint.map(\.conceptID) == ["c2"])

        // Once both are due, limit=1 returns the earliest-due card (c2).
        let dueAllLimited = try store.dueReviewCards(asOf: normal.card.dueAt.addingTimeInterval(1), limit: 1)
        #expect(dueAllLimited.map(\.conceptID) == ["c2"])

        // Upserting a card with a fresh ID for an existing conceptID replaces cleanly without unique conflict.
        let replacement = ReviewCard(
            id: "manual-card-id",
            conceptID: "c1",
            fsrsStability: 8.0,
            fsrsDifficulty: 4.5,
            reps: 2,
            lapses: 0,
            dueAt: baseTime.addingTimeInterval(8 * 86_400),
            lastReviewAt: baseTime
        )
        try store.upsertReviewCard(replacement)
        #expect(try store.fetchReviewCard(forConcept: "c1") == replacement)
    }

    @Test("StudyDocument re-indexing replaces stale chunks and filters embedded chunks accurately")
    func studyDocumentReindexAndEmbeddedChunkFetch() throws {
        let store = try makeStore()
        let doc = StudyDocument(
            id: "doc-1",
            title: "Swift Concurrency Notes",
            fileHash: "hash-v1",
            toolVersion: "Swift 6.0",
            licenseTag: "Apache-2.0",
            indexedAt: baseTime
        )
        let oldChunk = DocumentChunk(
            id: "old-chunk",
            documentID: doc.id,
            headingPath: "Actors",
            pageNumber: 1,
            content: "Actors isolate mutable state sequentially."
        )
        try store.saveStudyDocument(doc, chunks: [oldChunk])

        // Re-index same document with new chunks (one embedded, one unembedded).
        var updatedDoc = doc
        updatedDoc.fileHash = "hash-v2"
        updatedDoc.indexedAt = baseTime.addingTimeInterval(60)
        let newChunk1 = DocumentChunk(
            id: "new-chunk-1",
            documentID: doc.id,
            headingPath: "Sendable",
            pageNumber: 2,
            content: "Sendable types can safely cross isolation domains.",
            embeddingInt8: Data([12, 24, 250]),
            embeddingScale: 0.015
        )
        let newChunk2 = DocumentChunk(
            id: "new-chunk-2",
            documentID: doc.id,
            headingPath: "TaskGroup",
            pageNumber: 1,
            content: "Structured concurrency scopes child task lifetimes."
        )
        try store.saveStudyDocument(updatedDoc, chunks: [newChunk1, newChunk2])

        #expect(try store.fetchStudyDocument(id: doc.id)?.fileHash == "hash-v2")
        // Page order: page 1 (new-chunk-2) before page 2 (new-chunk-1), and old-chunk is gone.
        #expect(try store.fetchChunks(forDocument: doc.id).map(\.id) == ["new-chunk-2", "new-chunk-1"])
        #expect(try store.searchChunksFTS(query: "sequentially").isEmpty)
        #expect(try store.searchChunksFTS(query: "isolation domains").map(\.id) == ["new-chunk-1"])

        // Only chunks carrying both embedding_int8 and embedding_scale are returned.
        let embedded = try store.fetchAllEmbeddedChunks()
        #expect(embedded.map(\.id) == ["new-chunk-1"])

        // Mismatched chunk documentID is rejected before touching the database.
        let badChunk = DocumentChunk(id: "bad", documentID: "other-doc", content: "Mismatch")
        #expect(
            throws: MemoryStoreError.chunkDocumentMismatch(
                chunkID: "bad",
                expectedDocumentID: doc.id,
                actualDocumentID: "other-doc"
            )
        ) {
            try store.saveStudyDocument(updatedDoc, chunks: [badChunk])
        }
    }

    @Test("Gold turn tagging preserves raw turn content and exports valid OpenAI/Qwen chat JSONL")
    func goldTurnTaggingAndJSONLExport() throws {
        let store = try makeStore()
        let profile = try store.fetchOrCreateDefaultProfile(now: baseTime)

        // Session 1: no gold turns -> must NOT appear in export.
        let nonGoldSession = TutorSession(
            id: "session-plain",
            profileID: profile.id,
            topicGoal: "Unpromoted draft",
            modelID: "Qwen3.5-4B",
            startedAt: baseTime
        )
        try store.createSession(nonGoldSession)
        try store.appendTurn(
            TutorTurn(
                id: "plain-1",
                sessionID: nonGoldSession.id,
                role: .user,
                content: "Explain TCP",
                createdAt: baseTime
            )
        )
        #expect(try store.exportGoldSessionsJSONL().isEmpty)

        // Session 2: promoted with human-edited gold reply + structured tool_calls_json.
        let goldSession = TutorSession(
            id: "session-gold",
            profileID: profile.id,
            topicGoal: "Raft Split Brain",
            modelID: "Qwen3.5-9B",
            startedAt: baseTime.addingTimeInterval(100)
        )
        try store.createSession(goldSession)

        let toolCalls = #"[{"id":"call_1","type":"function","function":{"name":"emit_visual_artifact","arguments":"{\"kind\":\"mermaid\"}"}}]"#
        try store.appendTurn(
            TutorTurn(
                id: "g-sys",
                sessionID: goldSession.id,
                role: .system,
                content: "You are Endymion, a Socratic CS tutor.",
                createdAt: baseTime.addingTimeInterval(101)
            )
        )
        try store.appendTurn(
            TutorTurn(
                id: "g-user",
                sessionID: goldSession.id,
                role: .user,
                content: "Why can't two Raft leaders exist in the same term?",
                learnerConfidence: 2,
                createdAt: baseTime.addingTimeInterval(102)
            )
        )
        try store.appendTurn(
            TutorTurn(
                id: "g-asst",
                sessionID: goldSession.id,
                role: .assistant,
                phase: "intuition_and_anchor",
                content: "Raw unedited draft reply.",
                toolCallsJSON: toolCalls,
                createdAt: baseTime.addingTimeInterval(103)
            )
        )

        let editedReply = "Before we formalize it, predict:\nWith 5 nodes, can two disjoint groups both hold >= 3 votes?"
        try store.markTurnGold(turnID: "g-asst", editedContent: editedReply)

        // Marking a missing turn throws turnNotFound.
        #expect(throws: MemoryStoreError.turnNotFound(id: "missing-turn")) {
            try store.markTurnGold(turnID: "missing-turn")
        }

        // Original content stays intact in DB alongside editedGoldContent.
        let persistedTurns = try store.turns(forSession: goldSession.id)
        let persistedAsst = try #require(persistedTurns.last)
        #expect(persistedAsst.content == "Raw unedited draft reply.")
        #expect(persistedAsst.editedGoldContent == editedReply)
        #expect(persistedAsst.isGoldExample == true)

        // Marking a second turn in the same session as gold (without editing) must not duplicate the session line.
        try store.markTurnGold(turnID: "g-user")

        // Session 3: second gold session with an unedited gold turn to verify multi-line JSONL output.
        let secondGoldSession = TutorSession(
            id: "session-gold-2",
            profileID: profile.id,
            topicGoal: "B+ Tree Splits",
            modelID: "Qwen3.5-9B",
            startedAt: baseTime.addingTimeInterval(200)
        )
        try store.createSession(secondGoldSession)
        try store.appendTurn(
            TutorTurn(
                id: "g2-user",
                sessionID: secondGoldSession.id,
                role: .user,
                content: "Why do B+ trees keep values in leaves?",
                createdAt: baseTime.addingTimeInterval(201)
            )
        )
        try store.appendTurn(
            TutorTurn(
                id: "g2-asst",
                sessionID: secondGoldSession.id,
                role: .assistant,
                content: "Keeping only routing keys in internal nodes maximizes fan-out per 4 KB page.",
                createdAt: baseTime.addingTimeInterval(202)
            )
        )
        try store.markTurnGold(turnID: "g2-asst")

        // Exported JSONL must have exactly 2 single-line JSON objects matching OpenAI/Qwen chat schema.
        let jsonl = try store.exportGoldSessionsJSONL()
        let lines = jsonl.split(separator: "\n", omittingEmptySubsequences: false)
        #expect(lines.count == 2)

        let line0Data = Data(lines[0].utf8)
        let parsed0 = try #require(try JSONSerialization.jsonObject(with: line0Data) as? [String: Any])
        let messages0 = try #require(parsed0["messages"] as? [[String: Any]])
        #expect(messages0.count == 3)

        #expect(messages0[0]["role"] as? String == "system")
        #expect(messages0[1]["role"] as? String == "user")
        #expect(messages0[2]["role"] as? String == "assistant")
        #expect(messages0[2]["content"] as? String == editedReply)

        let exportedToolCalls = try #require(messages0[2]["tool_calls"] as? [[String: Any]])
        #expect(exportedToolCalls.count == 1)
        #expect(exportedToolCalls[0]["id"] as? String == "call_1")

        let line1Data = Data(lines[1].utf8)
        let parsed1 = try #require(try JSONSerialization.jsonObject(with: line1Data) as? [String: Any])
        let messages1 = try #require(parsed1["messages"] as? [[String: Any]])
        #expect(messages1.count == 2)
        #expect(messages1[1]["content"] as? String == "Keeping only routing keys in internal nodes maximizes fan-out per 4 KB page.")
    }

    @Test("Updating existing profile and concept rows via upsert preserves cascading child records")
    func upsertsPreserveCascadingChildren() throws {
        let store = try makeStore()
        var profile = try store.fetchOrCreateDefaultProfile(now: baseTime)

        let session = TutorSession(
            id: "s-keep",
            profileID: profile.id,
            topicGoal: "Memory Models",
            modelID: "Qwen3.5-9B",
            startedAt: baseTime
        )
        try store.createSession(session)

        var concept = ConceptNode(id: "hb", domain: "Concurrency", title: "Happens-Before")
        let dependent = ConceptNode(id: "drf", domain: "Concurrency", title: "Data-Race Freedom")
        try store.upsertConcept(concept)
        try store.upsertConcept(dependent)
        try store.addEdge(ConceptEdge(fromConceptID: "hb", toConceptID: "drf", relationType: .prerequisiteOf))
        try store.recordMisconception(
            MisconceptionLog(
                id: "m-keep",
                conceptID: "hb",
                falseBelief: "Wall-clock order implies happens-before",
                correctiveContrast: "Happens-before requires synchronization edges, not physical time.",
                confidenceAtError: 3,
                recordedAt: baseTime
            )
        )
        try store.recordReview(conceptID: "hb", rating: .good, now: baseTime)

        // Update both parent rows via saveProfile / upsertConcept.
        profile.cognitiveBudget = .short
        try store.saveProfile(profile)
        concept.masteryScore = 0.75
        concept.currentPhase = "transfer_challenge"
        try store.upsertConcept(concept)

        // None of the ON DELETE CASCADE children should have been wiped.
        #expect(try store.listSessions().map(\.id) == ["s-keep"])
        #expect(try store.dependents(of: "hb").map(\.id) == ["drf"])
        #expect(try store.unresolvedMisconceptions(forConcept: "hb").map(\.id) == ["m-keep"])
        #expect(try store.fetchReviewCard(forConcept: "hb") != nil)
        #expect(try store.fetchConcept(id: "hb")?.masteryScore == 0.75)
    }

    @Test("Corrupt learner_profile rows throw MemoryStoreError.corruptRecord instead of trapping")
    func corruptLearnerProfileThrowsTypedError() throws {
        struct CorruptCase {
            let id: String
            let anchorJSON: String
            let pacingMode: String
            let analogiesJSON: String
            let updatedAt: String
        }

        let cases: [CorruptCase] = [
            CorruptCase(
                id: "bad-date",
                anchorJSON: "[]",
                pacingMode: "socratic",
                analogiesJSON: "[]",
                updatedAt: "not-a-valid-datetime"
            ),
            CorruptCase(
                id: "bad-enum",
                anchorJSON: "[]",
                pacingMode: "turbo_mode",
                analogiesJSON: "[]",
                updatedAt: "2023-11-14 22:13:20.000"
            ),
            CorruptCase(
                id: "bad-anchor-json",
                anchorJSON: "{not-json",
                pacingMode: "socratic",
                analogiesJSON: "[]",
                updatedAt: "2023-11-14 22:13:20.000"
            ),
            CorruptCase(
                id: "bad-analogies-json",
                anchorJSON: "[]",
                pacingMode: "socratic",
                analogiesJSON: #"{"not":"an-array"}"#,
                updatedAt: "2023-11-14 22:13:20.000"
            )
        ]

        let store = try makeStore()
        for testCase in cases {
            try store.database.dbQueue.write { db in
                try db.execute(
                    sql: """
                        INSERT INTO learner_profile (
                            id, anchor_domains_json, abstraction_direction, pacing_mode,
                            depth_target, cognitive_budget, effective_analogies_json, updated_at
                        ) VALUES (?, ?, 'bottom_up', ?, 'engineering_implementation', 'deep_focus', ?, ?)
                        """,
                    arguments: [
                        testCase.id,
                        testCase.anchorJSON,
                        testCase.pacingMode,
                        testCase.analogiesJSON,
                        testCase.updatedAt
                    ]
                )
            }

            let thrownError = #expect(throws: MemoryStoreError.self) {
                try store.database.dbQueue.read { db in
                    _ = try LearnerProfile.fetchOne(db, key: testCase.id)
                }
            }
            if case let .corruptRecord(table, _) = thrownError {
                #expect(table == LearnerProfile.databaseTableName)
            } else {
                Issue.record("Expected corruptRecord for case '\(testCase.id)', got \(String(describing: thrownError))")
            }
        }
    }

    @Test("Gold JSONL export omits empty tool_calls arrays and rejects malformed or non-array tool_calls_json")
    func goldExportValidatesToolCallsJSON() throws {
        // Empty array "[]" should omit the "tool_calls" key from the exported message.
        do {
            let store = try makeStore()
            let profile = try store.fetchOrCreateDefaultProfile(now: baseTime)
            let session = TutorSession(
                id: "s-empty-tools",
                profileID: profile.id,
                topicGoal: "Empty tools",
                modelID: "Qwen3.5-4B",
                startedAt: baseTime
            )
            try store.createSession(session)
            try store.appendTurn(
                TutorTurn(
                    id: "t-empty-tools",
                    sessionID: session.id,
                    role: .assistant,
                    content: "Plain response with no tool calls.",
                    toolCallsJSON: "[]",
                    isGoldExample: true,
                    createdAt: baseTime
                )
            )

            let jsonl = try store.exportGoldSessionsJSONL()
            let parsed = try #require(try JSONSerialization.jsonObject(with: Data(jsonl.utf8)) as? [String: Any])
            let messages = try #require(parsed["messages"] as? [[String: Any]])
            #expect(messages.count == 1)
            #expect(messages[0]["tool_calls"] == nil)
        }

        // Malformed JSON or non-array / non-object elements must throw corruptRecord.
        for badPayload in ["{broken", "null", "{}", "42", "[1, 2]", #"["not-an-object"]"#] {
            let store = try makeStore()
            let profile = try store.fetchOrCreateDefaultProfile(now: baseTime)
            let session = TutorSession(
                id: "s-bad-tools",
                profileID: profile.id,
                topicGoal: "Bad tools",
                modelID: "Qwen3.5-4B",
                startedAt: baseTime
            )
            try store.createSession(session)
            try store.appendTurn(
                TutorTurn(
                    id: "t-bad-tools",
                    sessionID: session.id,
                    role: .assistant,
                    content: "Reply",
                    toolCallsJSON: badPayload,
                    isGoldExample: true,
                    createdAt: baseTime
                )
            )

            let thrownError = #expect(throws: MemoryStoreError.self) {
                _ = try store.exportGoldSessionsJSONL()
            }
            if case let .corruptRecord(table, _) = thrownError {
                #expect(table == TutorTurn.databaseTableName)
            } else {
                Issue.record("Expected corruptRecord for payload '\(badPayload)', got \(String(describing: thrownError))")
            }
        }
    }
}
