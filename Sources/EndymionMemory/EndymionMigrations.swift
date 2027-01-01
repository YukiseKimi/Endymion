import Foundation
import GRDB

/// Owns versioned SQLite schema migrations for Endymion's local memory store.
public enum EndymionMigrations {
    /// Current schema migration identifiers in registration order.
    public static let v1InitialSchema = "v1_initial_schema"

    /// Builds the `DatabaseMigrator` containing all registered Endymion migrations.
    public static func makeMigrator() -> DatabaseMigrator {
        var migrator = DatabaseMigrator()

        migrator.registerMigration(v1InitialSchema) { db in
            // 1. learner_profile
            try db.create(table: "learner_profile") { t in
                t.primaryKey("id", .text).notNull()
                t.column("anchor_domains_json", .text).notNull().defaults(to: "[]")
                t.column("abstraction_direction", .text).notNull()
                t.column("pacing_mode", .text).notNull()
                t.column("depth_target", .text).notNull()
                t.column("cognitive_budget", .text).notNull()
                t.column("effective_analogies_json", .text).notNull().defaults(to: "[]")
                t.column("updated_at", .datetime).notNull()
            }

            // 2. concept_node
            try db.create(table: "concept_node") { t in
                t.primaryKey("id", .text).notNull()
                t.column("domain", .text).notNull()
                t.column("title", .text).notNull()
                t.column("mastery_score", .double).notNull().defaults(to: 0.0)
                t.column("calibration_bias", .double).notNull().defaults(to: 0.0)
                t.column("current_phase", .text).notNull()
                t.column("summary_in_own_words", .text)
                t.column("last_seen_at", .datetime)
            }
            try db.create(
                index: "idx_concept_node_domain",
                on: "concept_node",
                columns: ["domain"]
            )
            try db.create(
                index: "idx_concept_node_title",
                on: "concept_node",
                columns: ["title"]
            )

            // 3. concept_edge (composite PK, cascade delete on both endpoints)
            try db.create(table: "concept_edge") { t in
                t.column("from_concept_id", .text)
                    .notNull()
                    .references("concept_node", onDelete: .cascade)
                t.column("to_concept_id", .text)
                    .notNull()
                    .references("concept_node", onDelete: .cascade)
                t.column("relation_type", .text).notNull()
                t.primaryKey(["from_concept_id", "to_concept_id", "relation_type"])
            }
            try db.create(
                index: "idx_concept_edge_to",
                on: "concept_edge",
                columns: ["to_concept_id", "relation_type"]
            )
            try db.create(
                index: "idx_concept_edge_relation",
                on: "concept_edge",
                columns: ["relation_type"]
            )

            // 4. misconception_log
            try db.create(table: "misconception_log") { t in
                t.primaryKey("id", .text).notNull()
                t.column("concept_id", .text)
                    .notNull()
                    .references("concept_node", onDelete: .cascade)
                t.column("false_belief", .text).notNull()
                t.column("corrective_contrast", .text).notNull()
                t.column("confidence_at_error", .integer).notNull()
                t.column("resolved", .boolean).notNull().defaults(to: false)
                t.column("recorded_at", .datetime).notNull()
            }
            try db.create(
                index: "idx_misconception_log_concept_resolved",
                on: "misconception_log",
                columns: ["concept_id", "resolved", "recorded_at"]
            )

            // 5. review_card (one FSRS card per concept_node)
            try db.create(table: "review_card") { t in
                t.primaryKey("id", .text).notNull()
                t.column("concept_id", .text)
                    .notNull()
                    .unique()
                    .references("concept_node", onDelete: .cascade)
                t.column("fsrs_stability", .double).notNull().defaults(to: 0.0)
                t.column("fsrs_difficulty", .double).notNull().defaults(to: 0.0)
                t.column("reps", .integer).notNull().defaults(to: 0)
                t.column("lapses", .integer).notNull().defaults(to: 0)
                t.column("due_at", .datetime).notNull()
                t.column("last_review_at", .datetime)
            }
            try db.create(
                index: "idx_review_card_due_at",
                on: "review_card",
                columns: ["due_at"]
            )

            // 6. study_document
            try db.create(table: "study_document") { t in
                t.primaryKey("id", .text).notNull()
                t.column("title", .text).notNull()
                t.column("file_hash", .text).notNull()
                t.column("source_url", .text)
                t.column("tool_version", .text)
                t.column("license_tag", .text)
                t.column("fetched_at", .datetime)
                t.column("indexed_at", .datetime).notNull()
            }
            try db.create(
                index: "idx_study_document_file_hash",
                on: "study_document",
                columns: ["file_hash"]
            )
            try db.create(
                index: "idx_study_document_tool_version",
                on: "study_document",
                columns: ["tool_version"]
            )

            // 7. document_chunk + synchronized FTS5 virtual table
            try db.create(table: "document_chunk") { t in
                t.primaryKey("id", .text).notNull()
                t.column("document_id", .text)
                    .notNull()
                    .references("study_document", onDelete: .cascade)
                t.column("heading_path", .text).notNull().defaults(to: "")
                t.column("page_number", .integer)
                t.column("content", .text).notNull()
                t.column("embedding_int8", .blob)
                t.column("embedding_scale", .double)
            }
            try db.create(
                index: "idx_document_chunk_document_id",
                on: "document_chunk",
                columns: ["document_id"]
            )

            try db.create(virtualTable: "document_chunk_fts", using: FTS5()) { t in
                t.synchronize(withTable: "document_chunk")
                t.tokenizer = .porter()
                t.column("heading_path")
                t.column("content")
            }

            // 8. tutor_session
            try db.create(table: "tutor_session") { t in
                t.primaryKey("id", .text).notNull()
                t.column("profile_id", .text)
                    .notNull()
                    .references("learner_profile", onDelete: .cascade)
                t.column("topic_goal", .text).notNull()
                t.column("model_id", .text).notNull()
                t.column("started_at", .datetime).notNull()
            }
            try db.create(
                index: "idx_tutor_session_profile_started",
                on: "tutor_session",
                columns: ["profile_id", "started_at"]
            )

            // 9. tutor_turn
            try db.create(table: "tutor_turn") { t in
                t.primaryKey("id", .text).notNull()
                t.column("session_id", .text)
                    .notNull()
                    .references("tutor_session", onDelete: .cascade)
                t.column("concept_id", .text)
                    .references("concept_node", onDelete: .setNull)
                t.column("role", .text).notNull()
                t.column("phase", .text)
                t.column("content", .text).notNull()
                t.column("tool_calls_json", .text)
                t.column("learner_confidence", .integer)
                t.column("is_gold_example", .boolean).notNull().defaults(to: false)
                t.column("edited_gold_content", .text)
                t.column("created_at", .datetime).notNull()
            }
            try db.create(
                index: "idx_tutor_turn_session_created",
                on: "tutor_turn",
                columns: ["session_id", "created_at"]
            )
            try db.create(
                index: "idx_tutor_turn_concept",
                on: "tutor_turn",
                columns: ["concept_id"]
            )
            try db.create(
                index: "idx_tutor_turn_gold",
                on: "tutor_turn",
                columns: ["is_gold_example"]
            )
        }

        return migrator
    }

    /// Runs all pending schema migrations against `writer` idempotently.
    public static func migrate(_ writer: any DatabaseWriter) throws {
        try makeMigrator().migrate(writer)
    }
}
