import Foundation
import GRDB

// MARK: - Learner Profile Enums & Value Types

/// Preferred explanation direction along the concrete-to-abstract axis.
public enum AbstractionDirection: String, Codable, Sendable, Equatable, Hashable, CaseIterable, DatabaseValueConvertible {
    case bottomUp = "bottom_up"
    case topDown = "top_down"
}

/// Interactive pacing and retrieval-check strictness.
public enum PacingMode: String, Codable, Sendable, Equatable, Hashable, CaseIterable, DatabaseValueConvertible {
    case socratic = "socratic"
    case guided = "guided"
    case rapidReview = "rapid_review"
}

/// Target depth of explanations and formalism.
public enum DepthTarget: String, Codable, Sendable, Equatable, Hashable, CaseIterable, DatabaseValueConvertible {
    case practicalIntuition = "practical_intuition"
    case engineeringImplementation = "engineering_implementation"
    case csRigorAndProofs = "cs_rigor_and_proofs"
}

/// Working-memory chunk budget for a session.
public enum CognitiveBudget: String, Codable, Sendable, Equatable, Hashable, CaseIterable, DatabaseValueConvertible {
    case short = "short"
    case deepFocus = "deep_focus"
}

/// Records an analogy that helped a concept click for this learner, plus where it breaks down.
public struct EffectiveAnalogy: Codable, Sendable, Equatable, Hashable {
    public var conceptTitle: String
    public var anchorDomain: String
    public var analogy: String
    public var breakdownNote: String?
    public var recordedAt: Date

    public init(
        conceptTitle: String,
        anchorDomain: String,
        analogy: String,
        breakdownNote: String? = nil,
        recordedAt: Date = Date()
    ) {
        self.conceptTitle = conceptTitle
        self.anchorDomain = anchorDomain
        self.analogy = analogy
        self.breakdownNote = breakdownNote
        self.recordedAt = recordedAt
    }

    enum CodingKeys: String, CodingKey {
        case conceptTitle = "concept_title"
        case anchorDomain = "anchor_domain"
        case analogy
        case breakdownNote = "breakdown_note"
        case recordedAt = "recorded_at"
    }
}

// MARK: - LearnerProfile

/// Persistent personalization axes stored in `learner_profile`.
public struct LearnerProfile: Codable, FetchableRecord, PersistableRecord, Sendable, Equatable, Identifiable {
    public static let databaseTableName = "learner_profile"
    public static let defaultID = "default"

    public var id: String
    public var anchorDomains: [String]
    public var abstractionDirection: AbstractionDirection
    public var pacingMode: PacingMode
    public var depthTarget: DepthTarget
    public var cognitiveBudget: CognitiveBudget
    public var effectiveAnalogies: [EffectiveAnalogy]
    public var updatedAt: Date

    public init(
        id: String = LearnerProfile.defaultID,
        anchorDomains: [String] = [],
        abstractionDirection: AbstractionDirection = .bottomUp,
        pacingMode: PacingMode = .socratic,
        depthTarget: DepthTarget = .engineeringImplementation,
        cognitiveBudget: CognitiveBudget = .deepFocus,
        effectiveAnalogies: [EffectiveAnalogy] = [],
        updatedAt: Date = Date()
    ) {
        self.id = id
        self.anchorDomains = anchorDomains
        self.abstractionDirection = abstractionDirection
        self.pacingMode = pacingMode
        self.depthTarget = depthTarget
        self.cognitiveBudget = cognitiveBudget
        self.effectiveAnalogies = effectiveAnalogies
        self.updatedAt = updatedAt
    }

    enum CodingKeys: String, CodingKey {
        case id
        case anchorDomains = "anchor_domains"
        case abstractionDirection = "abstraction_direction"
        case pacingMode = "pacing_mode"
        case depthTarget = "depth_target"
        case cognitiveBudget = "cognitive_budget"
        case effectiveAnalogies = "effective_analogies"
        case updatedAt = "updated_at"
    }

    public init(row: Row) throws {
        let id = try Self.decodeColumn(String.self, from: row, column: "id")
        let anchorDomainsJSON = try Self.decodeColumn(String.self, from: row, column: "anchor_domains_json")
        let abstractionRaw = try Self.decodeColumn(String.self, from: row, column: "abstraction_direction")
        guard let abstractionDirection = AbstractionDirection(rawValue: abstractionRaw) else {
            throw MemoryStoreError.corruptRecord(
                table: Self.databaseTableName,
                detail: "Invalid abstraction_direction '\(abstractionRaw)'"
            )
        }
        let pacingRaw = try Self.decodeColumn(String.self, from: row, column: "pacing_mode")
        guard let pacingMode = PacingMode(rawValue: pacingRaw) else {
            throw MemoryStoreError.corruptRecord(
                table: Self.databaseTableName,
                detail: "Invalid pacing_mode '\(pacingRaw)'"
            )
        }
        let depthRaw = try Self.decodeColumn(String.self, from: row, column: "depth_target")
        guard let depthTarget = DepthTarget(rawValue: depthRaw) else {
            throw MemoryStoreError.corruptRecord(
                table: Self.databaseTableName,
                detail: "Invalid depth_target '\(depthRaw)'"
            )
        }
        let budgetRaw = try Self.decodeColumn(String.self, from: row, column: "cognitive_budget")
        guard let cognitiveBudget = CognitiveBudget(rawValue: budgetRaw) else {
            throw MemoryStoreError.corruptRecord(
                table: Self.databaseTableName,
                detail: "Invalid cognitive_budget '\(budgetRaw)'"
            )
        }
        let analogiesJSON = try Self.decodeColumn(String.self, from: row, column: "effective_analogies_json")
        let updatedAt = try Self.decodeColumn(Date.self, from: row, column: "updated_at")

        let decoder = Self.makeJSONDecoder()
        let anchorDomains: [String]
        do {
            anchorDomains = try decoder.decode([String].self, from: Data(anchorDomainsJSON.utf8))
        } catch {
            throw MemoryStoreError.corruptRecord(
                table: Self.databaseTableName,
                detail: "Malformed anchor_domains_json: \(error.localizedDescription)"
            )
        }

        let effectiveAnalogies: [EffectiveAnalogy]
        do {
            effectiveAnalogies = try decoder.decode([EffectiveAnalogy].self, from: Data(analogiesJSON.utf8))
        } catch {
            throw MemoryStoreError.corruptRecord(
                table: Self.databaseTableName,
                detail: "Malformed effective_analogies_json: \(error.localizedDescription)"
            )
        }

        self.id = id
        self.anchorDomains = anchorDomains
        self.abstractionDirection = abstractionDirection
        self.pacingMode = pacingMode
        self.depthTarget = depthTarget
        self.cognitiveBudget = cognitiveBudget
        self.effectiveAnalogies = effectiveAnalogies
        self.updatedAt = updatedAt
    }

    private static func decodeColumn<T: DatabaseValueConvertible>(
        _ type: T.Type,
        from row: Row,
        column: String
    ) throws -> T {
        do {
            return try row.decode(type, forColumn: column)
        } catch {
            throw MemoryStoreError.corruptRecord(
                table: Self.databaseTableName,
                detail: "Invalid or missing column '\(column)': \(error.localizedDescription)"
            )
        }
    }

    public func encode(to container: inout PersistenceContainer) throws {
        let encoder = Self.makeJSONEncoder()
        let anchorData = try encoder.encode(anchorDomains)
        let analogiesData = try encoder.encode(effectiveAnalogies)

        guard let anchorJSON = String(data: anchorData, encoding: .utf8),
              let analogiesJSON = String(data: analogiesData, encoding: .utf8) else {
            throw MemoryStoreError.corruptRecord(
                table: Self.databaseTableName,
                detail: "Failed to encode JSON columns as UTF-8"
            )
        }

        container["id"] = id
        container["anchor_domains_json"] = anchorJSON
        container["abstraction_direction"] = abstractionDirection.rawValue
        container["pacing_mode"] = pacingMode.rawValue
        container["depth_target"] = depthTarget.rawValue
        container["cognitive_budget"] = cognitiveBudget.rawValue
        container["effective_analogies_json"] = analogiesJSON
        container["updated_at"] = updatedAt
    }

    private static func makeJSONEncoder() -> JSONEncoder {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        encoder.dateEncodingStrategy = .custom { date, encoder in
            var container = encoder.singleValueContainer()
            let formatted = date.formatted(
                Date.ISO8601FormatStyle(includingFractionalSeconds: true)
            )
            try container.encode(formatted)
        }
        return encoder
    }

    private static func makeJSONDecoder() -> JSONDecoder {
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .custom { decoder in
            let container = try decoder.singleValueContainer()
            let raw = try container.decode(String.self)
            let fractionalStyle = Date.ISO8601FormatStyle(includingFractionalSeconds: true)
            if let date = try? fractionalStyle.parse(raw) {
                return date
            }
            let wholeSecondStyle = Date.ISO8601FormatStyle(includingFractionalSeconds: false)
            if let date = try? wholeSecondStyle.parse(raw) {
                return date
            }
            throw DecodingError.dataCorruptedError(
                in: container,
                debugDescription: "Expected ISO-8601 date string, got '\(raw)'"
            )
        }
        return decoder
    }
}

// MARK: - Concept Graph

/// Directed or associative relationship between two concepts in `concept_edge`.
public enum ConceptRelationType: String, Codable, Sendable, Equatable, Hashable, CaseIterable, DatabaseValueConvertible {
    /// `fromConceptID` must be mastered before `toConceptID` (strict DAG invariant).
    case prerequisiteOf = "prerequisite_of"
    /// Concepts frequently confused with one another (used for interleaving; cycles allowed).
    case confusableWith = "confusable_with"
    /// General semantic link between concepts (cycles allowed).
    case relatedTo = "related_to"
}

/// A concept tracked in the learner's mastery graph (`concept_node`).
public struct ConceptNode: Codable, FetchableRecord, PersistableRecord, Sendable, Equatable, Identifiable {
    public static let databaseTableName = "concept_node"

    public var id: String
    public var domain: String
    public var title: String
    public var masteryScore: Double
    public var calibrationBias: Double
    public var currentPhase: String
    public var summaryInOwnWords: String?
    public var lastSeenAt: Date?

    public init(
        id: String = UUID().uuidString,
        domain: String,
        title: String,
        masteryScore: Double = 0.0,
        calibrationBias: Double = 0.0,
        currentPhase: String = "diagnose_prior",
        summaryInOwnWords: String? = nil,
        lastSeenAt: Date? = nil
    ) {
        self.id = id
        self.domain = domain
        self.title = title
        self.masteryScore = masteryScore
        self.calibrationBias = calibrationBias
        self.currentPhase = currentPhase
        self.summaryInOwnWords = summaryInOwnWords
        self.lastSeenAt = lastSeenAt
    }

    enum CodingKeys: String, CodingKey {
        case id
        case domain
        case title
        case masteryScore = "mastery_score"
        case calibrationBias = "calibration_bias"
        case currentPhase = "current_phase"
        case summaryInOwnWords = "summary_in_own_words"
        case lastSeenAt = "last_seen_at"
    }
}

/// Relationship edge in `concept_edge`.
///
/// For `.prerequisiteOf`, `fromConceptID` is a prerequisite of `toConceptID`,
/// so `fromConceptID` precedes `toConceptID` in topological study order.
public struct ConceptEdge: Codable, FetchableRecord, PersistableRecord, Sendable, Equatable, Hashable {
    public static let databaseTableName = "concept_edge"

    public var fromConceptID: String
    public var toConceptID: String
    public var relationType: ConceptRelationType

    public init(
        fromConceptID: String,
        toConceptID: String,
        relationType: ConceptRelationType
    ) {
        self.fromConceptID = fromConceptID
        self.toConceptID = toConceptID
        self.relationType = relationType
    }

    enum CodingKeys: String, CodingKey {
        case fromConceptID = "from_concept_id"
        case toConceptID = "to_concept_id"
        case relationType = "relation_type"
    }
}

// MARK: - Misconception Log

/// Tracks a specific false mental model and its corrective contrast (`misconception_log`).
public struct MisconceptionLog: Codable, FetchableRecord, PersistableRecord, Sendable, Equatable, Identifiable {
    public static let databaseTableName = "misconception_log"

    public var id: String
    public var conceptID: String
    public var falseBelief: String
    public var correctiveContrast: String
    public var confidenceAtError: Int
    public var resolved: Bool
    public var recordedAt: Date

    public init(
        id: String = UUID().uuidString,
        conceptID: String,
        falseBelief: String,
        correctiveContrast: String,
        confidenceAtError: Int,
        resolved: Bool = false,
        recordedAt: Date = Date()
    ) {
        self.id = id
        self.conceptID = conceptID
        self.falseBelief = falseBelief
        self.correctiveContrast = correctiveContrast
        self.confidenceAtError = confidenceAtError
        self.resolved = resolved
        self.recordedAt = recordedAt
    }

    enum CodingKeys: String, CodingKey {
        case id
        case conceptID = "concept_id"
        case falseBelief = "false_belief"
        case correctiveContrast = "corrective_contrast"
        case confidenceAtError = "confidence_at_error"
        case resolved
        case recordedAt = "recorded_at"
    }
}

// MARK: - FSRS Review Card

/// FSRS spaced-repetition scheduling state for a concept (`review_card`).
public struct ReviewCard: Codable, FetchableRecord, PersistableRecord, Sendable, Equatable, Identifiable {
    public static let databaseTableName = "review_card"

    public var id: String
    public var conceptID: String
    public var fsrsStability: Double
    public var fsrsDifficulty: Double
    public var reps: Int
    public var lapses: Int
    public var dueAt: Date
    public var lastReviewAt: Date?

    public init(
        id: String = UUID().uuidString,
        conceptID: String,
        fsrsStability: Double = 0.0,
        fsrsDifficulty: Double = 0.0,
        reps: Int = 0,
        lapses: Int = 0,
        dueAt: Date = Date(),
        lastReviewAt: Date? = nil
    ) {
        self.id = id
        self.conceptID = conceptID
        self.fsrsStability = fsrsStability
        self.fsrsDifficulty = fsrsDifficulty
        self.reps = reps
        self.lapses = lapses
        self.dueAt = dueAt
        self.lastReviewAt = lastReviewAt
    }

    enum CodingKeys: String, CodingKey {
        case id
        case conceptID = "concept_id"
        case fsrsStability = "fsrs_stability"
        case fsrsDifficulty = "fsrs_difficulty"
        case reps
        case lapses
        case dueAt = "due_at"
        case lastReviewAt = "last_review_at"
    }
}

// MARK: - Study Documents & Chunks (RAG)

/// An indexed local or cached study document (`study_document`).
public struct StudyDocument: Codable, FetchableRecord, PersistableRecord, Sendable, Equatable, Identifiable {
    public static let databaseTableName = "study_document"

    public var id: String
    public var title: String
    public var fileHash: String
    public var sourceURL: String?
    public var toolVersion: String?
    public var licenseTag: String?
    public var fetchedAt: Date?
    public var indexedAt: Date

    public init(
        id: String = UUID().uuidString,
        title: String,
        fileHash: String,
        sourceURL: String? = nil,
        toolVersion: String? = nil,
        licenseTag: String? = nil,
        fetchedAt: Date? = nil,
        indexedAt: Date = Date()
    ) {
        self.id = id
        self.title = title
        self.fileHash = fileHash
        self.sourceURL = sourceURL
        self.toolVersion = toolVersion
        self.licenseTag = licenseTag
        self.fetchedAt = fetchedAt
        self.indexedAt = indexedAt
    }

    enum CodingKeys: String, CodingKey {
        case id
        case title
        case fileHash = "file_hash"
        case sourceURL = "source_url"
        case toolVersion = "tool_version"
        case licenseTag = "license_tag"
        case fetchedAt = "fetched_at"
        case indexedAt = "indexed_at"
    }
}

/// A structure-aware document passage with optional quantized Int8 embedding (`document_chunk`).
public struct DocumentChunk: Codable, FetchableRecord, PersistableRecord, Sendable, Equatable, Identifiable {
    public static let databaseTableName = "document_chunk"

    public var id: String
    public var documentID: String
    public var headingPath: String
    public var pageNumber: Int?
    public var content: String
    public var embeddingInt8: Data?
    public var embeddingScale: Double?

    public init(
        id: String = UUID().uuidString,
        documentID: String,
        headingPath: String = "",
        pageNumber: Int? = nil,
        content: String,
        embeddingInt8: Data? = nil,
        embeddingScale: Double? = nil
    ) {
        self.id = id
        self.documentID = documentID
        self.headingPath = headingPath
        self.pageNumber = pageNumber
        self.content = content
        self.embeddingInt8 = embeddingInt8
        self.embeddingScale = embeddingScale
    }

    enum CodingKeys: String, CodingKey {
        case id
        case documentID = "document_id"
        case headingPath = "heading_path"
        case pageNumber = "page_number"
        case content
        case embeddingInt8 = "embedding_int8"
        case embeddingScale = "embedding_scale"
    }
}

// MARK: - Tutor Sessions & Turns

/// A tutoring study session (`tutor_session`).
public struct TutorSession: Codable, FetchableRecord, PersistableRecord, Sendable, Equatable, Identifiable {
    public static let databaseTableName = "tutor_session"

    public var id: String
    public var profileID: String
    public var topicGoal: String
    public var modelID: String
    public var startedAt: Date

    public init(
        id: String = UUID().uuidString,
        profileID: String = LearnerProfile.defaultID,
        topicGoal: String,
        modelID: String,
        startedAt: Date = Date()
    ) {
        self.id = id
        self.profileID = profileID
        self.topicGoal = topicGoal
        self.modelID = modelID
        self.startedAt = startedAt
    }

    enum CodingKeys: String, CodingKey {
        case id
        case profileID = "profile_id"
        case topicGoal = "topic_goal"
        case modelID = "model_id"
        case startedAt = "started_at"
    }
}

/// Speaker role for a persisted conversation turn (`tutor_turn.role`).
public enum TurnRole: String, Codable, Sendable, Equatable, Hashable, CaseIterable, DatabaseValueConvertible {
    case system
    case user
    case assistant
    case tool
}

/// A single turn in a tutoring session (`tutor_turn`), with optional gold-dataset promotion.
public struct TutorTurn: Codable, FetchableRecord, PersistableRecord, Sendable, Equatable, Identifiable {
    public static let databaseTableName = "tutor_turn"

    public var id: String
    public var sessionID: String
    public var conceptID: String?
    public var role: TurnRole
    public var phase: String?
    public var content: String
    public var toolCallsJSON: String?
    public var learnerConfidence: Int?
    public var isGoldExample: Bool
    public var editedGoldContent: String?
    public var createdAt: Date

    public init(
        id: String = UUID().uuidString,
        sessionID: String,
        conceptID: String? = nil,
        role: TurnRole,
        phase: String? = nil,
        content: String,
        toolCallsJSON: String? = nil,
        learnerConfidence: Int? = nil,
        isGoldExample: Bool = false,
        editedGoldContent: String? = nil,
        createdAt: Date = Date()
    ) {
        self.id = id
        self.sessionID = sessionID
        self.conceptID = conceptID
        self.role = role
        self.phase = phase
        self.content = content
        self.toolCallsJSON = toolCallsJSON
        self.learnerConfidence = learnerConfidence
        self.isGoldExample = isGoldExample
        self.editedGoldContent = editedGoldContent
        self.createdAt = createdAt
    }

    enum CodingKeys: String, CodingKey {
        case id
        case sessionID = "session_id"
        case conceptID = "concept_id"
        case role
        case phase
        case content
        case toolCallsJSON = "tool_calls_json"
        case learnerConfidence = "learner_confidence"
        case isGoldExample = "is_gold_example"
        case editedGoldContent = "edited_gold_content"
        case createdAt = "created_at"
    }
}
