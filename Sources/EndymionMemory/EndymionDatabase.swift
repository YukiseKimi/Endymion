import Foundation
import GRDB

/// Owns SQLite connection setup and automatic schema migrations for Endymion's local learner memory store.
public final class EndymionDatabase: Sendable {
    public let dbQueue: DatabaseQueue

    /// Creates an ephemeral in-memory database with all schema migrations applied.
    public static func inMemory() throws -> EndymionDatabase {
        let queue = try DatabaseQueue(configuration: makeConfiguration(enableWAL: false))
        try EndymionMigrations.migrate(queue)
        return EndymionDatabase(dbQueue: queue)
    }

    /// Opens or creates a SQLite database at `path` with WAL mode, foreign keys,
    /// and all schema migrations applied.
    public static func open(atPath path: String) throws -> EndymionDatabase {
        let queue = try DatabaseQueue(path: path, configuration: makeConfiguration(enableWAL: true))
        try EndymionMigrations.migrate(queue)
        return EndymionDatabase(dbQueue: queue)
    }

    private init(dbQueue: DatabaseQueue) {
        self.dbQueue = dbQueue
    }

    private static func makeConfiguration(enableWAL: Bool) -> Configuration {
        var config = Configuration()
        config.foreignKeysEnabled = true
        config.busyMode = .timeout(5.0)
        config.prepareDatabase { db in
            if enableWAL {
                try db.execute(sql: "PRAGMA journal_mode = WAL")
            }
            try db.execute(sql: "PRAGMA synchronous = NORMAL")
            // Ensures AFTER DELETE triggers (such as FTS5 synchronization) fire on
            // ON CONFLICT REPLACE as well as standard DELETE / ON DELETE CASCADE.
            try db.execute(sql: "PRAGMA recursive_triggers = ON")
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
