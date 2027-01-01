import Foundation
import GRDB
import Testing
@testable import EndymionMemory

@Suite("Concept DAG Invariants & Queries", .timeLimit(.minutes(1)))
struct ConceptDAGTests {
    private func makeStore() throws -> MemoryStore {
        let db = try EndymionDatabase.inMemory()
        return MemoryStore(database: db)
    }

    @Test("Prerequisite edges reject self-loops, 2-node cycles, and 3-node transitive cycles")
    func rejectsPrerequisiteCycles() throws {
        let store = try makeStore()
        for (id, title) in [("a", "Threads"), ("b", "Mutexes"), ("c", "Condition Variables")] {
            try store.upsertConcept(ConceptNode(id: id, domain: "Concurrency", title: title))
        }

        // Self-loop A -> A
        #expect(throws: MemoryStoreError.cycleDetected(fromConceptID: "a", toConceptID: "a")) {
            try store.addEdge(ConceptEdge(fromConceptID: "a", toConceptID: "a", relationType: .prerequisiteOf))
        }

        // Build chain A -> B -> C
        try store.addEdge(ConceptEdge(fromConceptID: "a", toConceptID: "b", relationType: .prerequisiteOf))

        // 2-node cycle B -> A
        #expect(throws: MemoryStoreError.cycleDetected(fromConceptID: "b", toConceptID: "a")) {
            try store.addEdge(ConceptEdge(fromConceptID: "b", toConceptID: "a", relationType: .prerequisiteOf))
        }

        try store.addEdge(ConceptEdge(fromConceptID: "b", toConceptID: "c", relationType: .prerequisiteOf))

        // 3-node transitive cycle C -> A
        #expect(throws: MemoryStoreError.cycleDetected(fromConceptID: "c", toConceptID: "a")) {
            try store.addEdge(ConceptEdge(fromConceptID: "c", toConceptID: "a", relationType: .prerequisiteOf))
        }

        // Duplicate valid edge is idempotent; missing endpoint still fails FK check.
        try store.addEdge(ConceptEdge(fromConceptID: "a", toConceptID: "b", relationType: .prerequisiteOf))
        #expect(throws: DatabaseError.self) {
            try store.addEdge(ConceptEdge(fromConceptID: "a", toConceptID: "missing-node", relationType: .prerequisiteOf))
        }
    }

    @Test("Confusable and related edges allow symmetric cycles without affecting prerequisite DAG")
    func allowsSymmetricConfusableEdges() throws {
        let store = try makeStore()
        try store.upsertConcept(ConceptNode(id: "mutex", domain: "Concurrency", title: "Mutex"))
        try store.upsertConcept(ConceptNode(id: "semaphore", domain: "Concurrency", title: "Semaphore"))

        try store.addEdge(ConceptEdge(fromConceptID: "mutex", toConceptID: "semaphore", relationType: .confusableWith))
        try store.addEdge(ConceptEdge(fromConceptID: "semaphore", toConceptID: "mutex", relationType: .confusableWith))
        try store.addEdge(ConceptEdge(fromConceptID: "mutex", toConceptID: "semaphore", relationType: .relatedTo))
        try store.addEdge(ConceptEdge(fromConceptID: "semaphore", toConceptID: "mutex", relationType: .relatedTo))

        let mutexConfusables = try store.edges(from: "mutex", relationType: .confusableWith)
        #expect(mutexConfusables.map(\.toConceptID) == ["semaphore"])
        #expect(try store.prerequisites(of: "semaphore").isEmpty)
        #expect(try store.dependents(of: "mutex").isEmpty)

        // Topological ordering still succeeds cleanly with symmetric confusable edges present.
        let ordered = try store.topologicalOrder(forDomain: "Concurrency")
        #expect(ordered.map(\.id) == ["mutex", "semaphore"])
    }

    @Test("Topological order respects multi-branch diamond dependencies and domain filtering")
    func topologicalOrderOnDiamondDAG() throws {
        let store = try makeStore()
        // Diamond in Concurrency:
        //   atomics -> mutex -> monitor
        //   atomics -> condvar -> monitor
        // Separate domain node in Networking should be excluded when filtering by Concurrency.
        try store.upsertConcept(ConceptNode(id: "atomics", domain: "Concurrency", title: "Atomic Operations"))
        try store.upsertConcept(ConceptNode(id: "mutex", domain: "Concurrency", title: "Mutex"))
        try store.upsertConcept(ConceptNode(id: "condvar", domain: "Concurrency", title: "Condition Variable"))
        try store.upsertConcept(ConceptNode(id: "monitor", domain: "Concurrency", title: "Monitor"))
        try store.upsertConcept(ConceptNode(id: "tcp", domain: "Networking", title: "TCP Congestion Control"))

        try store.addEdge(ConceptEdge(fromConceptID: "atomics", toConceptID: "mutex", relationType: .prerequisiteOf))
        try store.addEdge(ConceptEdge(fromConceptID: "atomics", toConceptID: "condvar", relationType: .prerequisiteOf))
        try store.addEdge(ConceptEdge(fromConceptID: "mutex", toConceptID: "monitor", relationType: .prerequisiteOf))
        try store.addEdge(ConceptEdge(fromConceptID: "condvar", toConceptID: "monitor", relationType: .prerequisiteOf))

        #expect(try store.prerequisites(of: "monitor").map(\.id) == ["condvar", "mutex"])
        #expect(try store.dependents(of: "atomics").map(\.id) == ["condvar", "mutex"])

        let ordered = try store.topologicalOrder(forDomain: "Concurrency")
        let ids = ordered.map(\.id)
        #expect(ids.count == 4)
        #expect(!ids.contains("tcp"))
        #expect(ids.first == "atomics")
        #expect(ids.last == "monitor")
        #expect(ids == ["atomics", "condvar", "mutex", "monitor"])
    }

    @Test("Domain-filtered topological order preserves cross-domain transitive prerequisites")
    func topologicalOrderPreservesCrossDomainTransitivePrerequisites() throws {
        let store = try makeStore()
        // Titles deliberately sort B ("A-Context Switch") before A ("Z-Interrupts") alphabetically,
        // so only preserving the cross-domain chain A (OS) -> X (Hardware) -> B (OS) yields [A, B].
        try store.upsertConcept(ConceptNode(id: "a", domain: "OS", title: "Z-Interrupts"))
        try store.upsertConcept(ConceptNode(id: "x", domain: "Hardware", title: "CPU Privilege Rings"))
        try store.upsertConcept(ConceptNode(id: "b", domain: "OS", title: "A-Context Switch"))

        try store.addEdge(ConceptEdge(fromConceptID: "a", toConceptID: "x", relationType: .prerequisiteOf))
        try store.addEdge(ConceptEdge(fromConceptID: "x", toConceptID: "b", relationType: .prerequisiteOf))

        let osOrder = try store.topologicalOrder(forDomain: "OS")
        #expect(osOrder.map(\.id) == ["a", "b"])

        let fullOrder = try store.topologicalOrder()
        #expect(fullOrder.map(\.id) == ["a", "x", "b"])
    }

    @Test("Concept search matches title, domain, summary, and escapes LIKE wildcards")
    func searchConceptsEscapesLikeMetacharacters() throws {
        let store = try makeStore()
        try store.upsertConcept(
            ConceptNode(
                id: "lock-free",
                domain: "Concurrency",
                title: "lock_free Queue",
                summaryInOwnWords: "Uses CAS loops instead of blocking locks."
            )
        )
        try store.upsertConcept(
            ConceptNode(
                id: "lock-striped",
                domain: "Concurrency",
                title: "lockXfree Benchmark",
                summaryInOwnWords: "Achieves 100% throughput under low contention."
            )
        )

        // Literal underscore must match 'lock_free' and NOT treat '_' as single-char wildcard matching 'lockXfree'.
        let underscoreMatches = try store.searchConcepts(query: "lock_free")
        #expect(underscoreMatches.map(\.id) == ["lock-free"])

        // Literal percent sign must match '100%' in summary_in_own_words.
        let percentMatches = try store.searchConcepts(query: "100%")
        #expect(percentMatches.map(\.id) == ["lock-striped"])

        // Empty query returns empty array.
        #expect(try store.searchConcepts(query: "   ").isEmpty)
    }
}
