import Foundation
import GRDB
import Testing
@testable import EndymionMemory

@Suite("EndymionDatabase Bootstrap", .timeLimit(.minutes(1)))
struct EndymionDatabaseTests {
    @Test("In-memory database enables foreign key enforcement")
    func inMemoryEnablesForeignKeys() throws {
        let database = try EndymionDatabase.inMemory()
        #expect(try database.verifyConnection())

        try database.dbQueue.write { db in
            try db.execute(sql: """
                CREATE TABLE parent (id TEXT PRIMARY KEY);
                CREATE TABLE child (
                    id TEXT PRIMARY KEY,
                    parent_id TEXT NOT NULL REFERENCES parent(id)
                );
                """)
        }

        #expect(throws: DatabaseError.self) {
            try database.dbQueue.write { db in
                try db.execute(
                    sql: "INSERT INTO child (id, parent_id) VALUES (?, ?)",
                    arguments: ["c1", "missing-parent"]
                )
            }
        }
    }

    @Test("File-backed database opens in WAL mode inside an isolated temp directory")
    func fileBackedEnablesWAL() throws {
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("endymion-memory-test-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let dbPath = tempDir.appendingPathComponent("endymion.sqlite").path
        let database = try EndymionDatabase.open(atPath: dbPath)

        #expect(try database.verifyConnection())
        let journalMode = try database.dbQueue.read { db in
            try String.fetchOne(db, sql: "PRAGMA journal_mode")
        }
        #expect(journalMode?.lowercased() == "wal")
    }
}
