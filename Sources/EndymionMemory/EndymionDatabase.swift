import Foundation
import GRDB

/// Owns SQLite connection setup for Endymion's local learner memory store.
///
/// Milestone 1 will register the full schema migrations (LearnerProfile,
/// ConceptDAG, MisconceptionLog, ReviewCard/FSRS, sessions, and turns).
public final class EndymionDatabase: Sendable {
    public let dbQueue: DatabaseQueue

    /// Creates an ephemeral in-memory database (used by headless unit tests).
    public static func inMemory() throws -> EndymionDatabase {
        let queue = try DatabaseQueue(configuration: makeConfiguration(enableWAL: false))
        return EndymionDatabase(dbQueue: queue)
    }

    /// Opens or creates a SQLite database at `path` with WAL mode and foreign keys enabled.
    public static func open(atPath path: String) throws -> EndymionDatabase {
        let queue = try DatabaseQueue(path: path, configuration: makeConfiguration(enableWAL: true))
        return EndymionDatabase(dbQueue: queue)
    }

    private init(dbQueue: DatabaseQueue) {
        self.dbQueue = dbQueue
    }

    private static func makeConfiguration(enableWAL: Bool) -> Configuration {
        var config = Configuration()
        config.foreignKeysEnabled = true
        config.prepareDatabase { db in
            if enableWAL {
                try db.execute(sql: "PRAGMA journal_mode = WAL")
            }
            try db.execute(sql: "PRAGMA synchronous = NORMAL")
        }
        return config
    }

    /// Lightweight health check verifying SQLite connectivity and foreign-key enforcement.
    public func verifyConnection() throws -> Bool {
        try dbQueue.read { db in
            let foreignKeys = try Int.fetchOne(db, sql: "PRAGMA foreign_keys")
            return foreignKeys == 1
        }
    }
}
