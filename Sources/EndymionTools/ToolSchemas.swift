import Foundation

// MARK: - Tool Identifiers & Shared Domain Types

/// Canonical names of the 8 typed Endymion tutor tools (strict `ToolCallFormat.qwen35`).
public enum EndymionToolName: String, Sendable, Codable, Equatable, Hashable, CaseIterable {
    case readLearnerProfile = "read_learner_profile"
    case updateLearnerPreference = "update_learner_preference"
    case getConceptState = "get_concept_state"
    case recordLearningEvent = "record_learning_event"
    case searchStudySources = "search_study_sources"
    case emitVisualArtifact = "emit_visual_artifact"
    case verifyCodeSnippet = "verify_code_snippet"
    case fetchLatestDocs = "fetch_latest_docs"

    /// Whether executing this tool requires the user's explicit online-docs opt-in.
    public var requiresOnlineAccess: Bool {
        self == .fetchLatestDocs
    }
}

/// Allowed preference axes on `LearnerProfile` that the tutor may update via tool calls.
public enum LearnerPreferenceField: String, Sendable, Codable, Equatable, Hashable, CaseIterable {
    case anchorDomains = "anchor_domains"
    case abstractionDirection = "abstraction_direction"
    case pacingMode = "pacing_mode"
    case depthTarget = "depth_target"
    case cognitiveBudget = "cognitive_budget"
    case effectiveAnalogies = "effective_analogies"

    /// Allowed raw values for discrete preference axes (matching `EndymionMemory`),
    /// or `nil` for open-ended list/text fields (`anchor_domains`, `effective_analogies`).
    public var allowedValues: [String]? {
        switch self {
        case .abstractionDirection:
            return ["bottom_up", "top_down"]
        case .pacingMode:
            return ["socratic", "guided", "rapid_review"]
        case .depthTarget:
            return ["practical_intuition", "engineering_implementation", "cs_rigor_and_proofs"]
        case .cognitiveBudget:
            return ["short", "deep_focus"]
        case .anchorDomains, .effectiveAnalogies:
            return nil
        }
    }
}

/// Pedagogical phases matching Endymion's cognitive tutor state machine.
public enum LearningEventPhase: String, Sendable, Codable, Equatable, Hashable, CaseIterable {
    case warmUpReview = "warm_up_review"
    case diagnosePrior = "diagnose_prior"
    case intuitionAndAnchor = "intuition_and_anchor"
    case concreteTrace = "concrete_trace"
    case activeCheck = "active_check"
    case hintLadder = "hint_ladder"
    case repairMisconception = "repair_misconception"
    case formalizeAndName = "formalize_and_name"
    case transferChallenge = "transfer_challenge"
    case consolidate = "consolidate"
}

/// Outcome recorded for a learner turn or active check.
public enum LearningEventOutcome: String, Sendable, Codable, Equatable, Hashable, CaseIterable {
    case correct
    case partial
    case incorrect
    case misconception
    case skipped
}

/// Dual-coding visual artifact types rendered in Endymion's side canvas.
public enum VisualArtifactKind: String, Sendable, Codable, Equatable, Hashable, CaseIterable {
    case mermaid
    case memoryLayout = "memory_layout"
    case traceTable = "trace_table"
    case codeDiff = "code_diff"
    case comparisonTable = "comparison_table"
}

/// Structured dual-coding block emitted by `emit_visual_artifact`.
public struct VisualArtifact: Sendable, Codable, Equatable, Hashable {
    public let kind: VisualArtifactKind
    public let title: String
    public let body: String

    public init(kind: VisualArtifactKind, title: String, body: String) {
        self.kind = kind
        self.title = title
        self.body = body
    }
}

/// Languages supported by the sandboxed local `verify_code_snippet` runner.
public enum CodeLanguage: String, Sendable, Codable, Equatable, Hashable, CaseIterable {
    case swift
    case c
    case python
}

// MARK: - Tool Argument Protocol & Typed Argument Structs

/// Common validation and schema-key contract implemented by all 8 Endymion tool argument structs.
public protocol EndymionToolArguments: Sendable, Codable, Equatable {
    static var toolName: EndymionToolName { get }
    static var allowedJSONKeys: Set<String> { get }
    static var requiredJSONKeys: Set<String> { get }
    func validate() throws
}

/// Arguments for `read_learner_profile()`. Takes no parameters.
public struct ReadLearnerProfileArguments: EndymionToolArguments {
    public static let toolName: EndymionToolName = .readLearnerProfile
    public static let allowedJSONKeys: Set<String> = []
    public static let requiredJSONKeys: Set<String> = []

    public init() {}

    public func validate() throws {}
}

/// Arguments for `update_learner_preference(field, value, reason)`.
public struct UpdateLearnerPreferenceArguments: EndymionToolArguments {
    public static let toolName: EndymionToolName = .updateLearnerPreference
    public static let allowedJSONKeys: Set<String> = ["field", "value", "reason"]
    public static let requiredJSONKeys: Set<String> = ["field", "value", "reason"]

    public let field: LearnerPreferenceField
    public let value: String
    public let reason: String

    public init(field: LearnerPreferenceField, value: String, reason: String) {
        self.field = field
        self.value = value
        self.reason = reason
    }

    public func validate() throws {
        try requireNonBlank(value, field: "value", tool: Self.toolName)
        try requireNonBlank(reason, field: "reason", tool: Self.toolName)
        if let allowed = field.allowedValues, !allowed.contains(value) {
            throw ToolArgumentError.validationFailed(
                tool: Self.toolName,
                field: "value",
                reason: "for field '\(field.rawValue)' must be one of: \(allowed.joined(separator: ", ")) (got '\(value)')"
            )
        }
    }
}

/// Arguments for `get_concept_state(concept_query)`.
public struct GetConceptStateArguments: EndymionToolArguments {
    public static let toolName: EndymionToolName = .getConceptState
    public static let allowedJSONKeys: Set<String> = ["concept_query"]
    public static let requiredJSONKeys: Set<String> = ["concept_query"]

    public let conceptQuery: String

    enum CodingKeys: String, CodingKey {
        case conceptQuery = "concept_query"
    }

    public init(conceptQuery: String) {
        self.conceptQuery = conceptQuery
    }

    public func validate() throws {
        try requireNonBlank(conceptQuery, field: "concept_query", tool: Self.toolName)
    }
}

/// Arguments for `record_learning_event(concept_id, phase, outcome, learner_confidence?, misconception?, analogy_that_clicked?)`.
public struct RecordLearningEventArguments: EndymionToolArguments {
    public static let toolName: EndymionToolName = .recordLearningEvent
    public static let allowedJSONKeys: Set<String> = [
        "concept_id",
        "phase",
        "outcome",
        "learner_confidence",
        "misconception",
        "analogy_that_clicked"
    ]
    public static let requiredJSONKeys: Set<String> = [
        "concept_id",
        "phase",
        "outcome"
    ]

    public static let validConfidenceRange: ClosedRange<Int> = 1...3

    public let conceptID: String
    public let phase: LearningEventPhase
    public let outcome: LearningEventOutcome
    public let learnerConfidence: Int?
    public let misconception: String?
    public let analogyThatClicked: String?

    enum CodingKeys: String, CodingKey {
        case conceptID = "concept_id"
        case phase
        case outcome
        case learnerConfidence = "learner_confidence"
        case misconception
        case analogyThatClicked = "analogy_that_clicked"
    }

    public init(
        conceptID: String,
        phase: LearningEventPhase,
        outcome: LearningEventOutcome,
        learnerConfidence: Int? = nil,
        misconception: String? = nil,
        analogyThatClicked: String? = nil
    ) {
        self.conceptID = conceptID
        self.phase = phase
        self.outcome = outcome
        self.learnerConfidence = learnerConfidence
        self.misconception = misconception
        self.analogyThatClicked = analogyThatClicked
    }

    public func validate() throws {
        try requireNonBlank(conceptID, field: "concept_id", tool: Self.toolName)
        if let learnerConfidence, !Self.validConfidenceRange.contains(learnerConfidence) {
            throw ToolArgumentError.validationFailed(
                tool: Self.toolName,
                field: "learner_confidence",
                reason: "must be between 1 and 3 inclusive (got \(learnerConfidence))"
            )
        }
        if let misconception {
            try requireNonBlank(misconception, field: "misconception", tool: Self.toolName)
        }
        if let analogyThatClicked {
            try requireNonBlank(analogyThatClicked, field: "analogy_that_clicked", tool: Self.toolName)
        }
    }
}

/// Arguments for `search_study_sources(query, domain?, tool_version?, top_k)`.
public struct SearchStudySourcesArguments: EndymionToolArguments {
    public static let toolName: EndymionToolName = .searchStudySources
    public static let allowedJSONKeys: Set<String> = [
        "query",
        "domain",
        "tool_version",
        "top_k"
    ]
    public static let requiredJSONKeys: Set<String> = ["query"]

    public static let defaultTopK = 5
    public static let validTopKRange: ClosedRange<Int> = 1...20

    public let query: String
    public let domain: String?
    public let toolVersion: String?
    public let topK: Int

    enum CodingKeys: String, CodingKey {
        case query
        case domain
        case toolVersion = "tool_version"
        case topK = "top_k"
    }

    public init(
        query: String,
        domain: String? = nil,
        toolVersion: String? = nil,
        topK: Int = SearchStudySourcesArguments.defaultTopK
    ) {
        self.query = query
        self.domain = domain
        self.toolVersion = toolVersion
        self.topK = topK
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.query = try container.decode(String.self, forKey: .query)
        self.domain = try container.decodeIfPresent(String.self, forKey: .domain)
        self.toolVersion = try container.decodeIfPresent(String.self, forKey: .toolVersion)
        self.topK = try container.decodeIfPresent(Int.self, forKey: .topK) ?? Self.defaultTopK
    }

    public func validate() throws {
        try requireNonBlank(query, field: "query", tool: Self.toolName)
        if !Self.validTopKRange.contains(topK) {
            throw ToolArgumentError.validationFailed(
                tool: Self.toolName,
                field: "top_k",
                reason: "must be between 1 and 20 inclusive (got \(topK))"
            )
        }
        if let domain {
            try requireNonBlank(domain, field: "domain", tool: Self.toolName)
        }
        if let toolVersion {
            try requireNonBlank(toolVersion, field: "tool_version", tool: Self.toolName)
        }
    }
}

/// Arguments for `emit_visual_artifact(kind, title, body)`.
public struct EmitVisualArtifactArguments: EndymionToolArguments {
    public static let toolName: EndymionToolName = .emitVisualArtifact
    public static let allowedJSONKeys: Set<String> = ["kind", "title", "body"]
    public static let requiredJSONKeys: Set<String> = ["kind", "title", "body"]

    public let kind: VisualArtifactKind
    public let title: String
    public let body: String

    public init(kind: VisualArtifactKind, title: String, body: String) {
        self.kind = kind
        self.title = title
        self.body = body
    }

    public var artifact: VisualArtifact {
        VisualArtifact(kind: kind, title: title, body: body)
    }

    public func validate() throws {
        try requireNonBlank(title, field: "title", tool: Self.toolName)
        try requireNonBlank(body, field: "body", tool: Self.toolName)
    }
}

/// Arguments for `verify_code_snippet(language, code, expected_output?)`.
public struct VerifyCodeSnippetArguments: EndymionToolArguments {
    public static let toolName: EndymionToolName = .verifyCodeSnippet
    public static let allowedJSONKeys: Set<String> = ["language", "code", "expected_output"]
    public static let requiredJSONKeys: Set<String> = ["language", "code"]

    public let language: CodeLanguage
    public let code: String
    public let expectedOutput: String?

    enum CodingKeys: String, CodingKey {
        case language
        case code
        case expectedOutput = "expected_output"
    }

    public init(language: CodeLanguage, code: String, expectedOutput: String? = nil) {
        self.language = language
        self.code = code
        self.expectedOutput = expectedOutput
    }

    public func validate() throws {
        try requireNonBlank(code, field: "code", tool: Self.toolName)
    }
}

/// Arguments for `fetch_latest_docs(url_or_query, tool_name, tool_version)`.
public struct FetchLatestDocsArguments: EndymionToolArguments {
    public static let toolName: EndymionToolName = .fetchLatestDocs
    public static let allowedJSONKeys: Set<String> = ["url_or_query", "tool_name", "tool_version"]
    public static let requiredJSONKeys: Set<String> = ["url_or_query", "tool_name", "tool_version"]

    public let urlOrQuery: String
    public let toolName: String
    public let toolVersion: String

    enum CodingKeys: String, CodingKey {
        case urlOrQuery = "url_or_query"
        case toolName = "tool_name"
        case toolVersion = "tool_version"
    }

    public init(urlOrQuery: String, toolName: String, toolVersion: String) {
        self.urlOrQuery = urlOrQuery
        self.toolName = toolName
        self.toolVersion = toolVersion
    }

    public func validate() throws {
        try requireNonBlank(urlOrQuery, field: "url_or_query", tool: Self.toolName)
        try requireNonBlank(toolName, field: "tool_name", tool: Self.toolName)
        try requireNonBlank(toolVersion, field: "tool_version", tool: Self.toolName)
    }
}

/// Type-safe discriminated union of any validated Endymion tool invocation.
public enum DecodedToolCall: Sendable, Equatable {
    case readLearnerProfile(ReadLearnerProfileArguments)
    case updateLearnerPreference(UpdateLearnerPreferenceArguments)
    case getConceptState(GetConceptStateArguments)
    case recordLearningEvent(RecordLearningEventArguments)
    case searchStudySources(SearchStudySourcesArguments)
    case emitVisualArtifact(EmitVisualArtifactArguments)
    case verifyCodeSnippet(VerifyCodeSnippetArguments)
    case fetchLatestDocs(FetchLatestDocsArguments)

    public var toolName: EndymionToolName {
        switch self {
        case .readLearnerProfile: return .readLearnerProfile
        case .updateLearnerPreference: return .updateLearnerPreference
        case .getConceptState: return .getConceptState
        case .recordLearningEvent: return .recordLearningEvent
        case .searchStudySources: return .searchStudySources
        case .emitVisualArtifact: return .emitVisualArtifact
        case .verifyCodeSnippet: return .verifyCodeSnippet
        case .fetchLatestDocs: return .fetchLatestDocs
        }
    }
}

// MARK: - JSON Schema Representation & Catalog

/// Codable JSON Schema property descriptor compatible with OpenAI / Qwen 3.5 / `MLXLMCommon`.
public struct ToolPropertySchema: Sendable, Codable, Equatable {
    public let type: String
    public let description: String
    public let enumValues: [String]?
    public let minimum: Int?
    public let maximum: Int?
    public let minLength: Int?
    public let defaultInt: Int?

    enum CodingKeys: String, CodingKey {
        case type
        case description
        case enumValues = "enum"
        case minimum
        case maximum
        case minLength
        case defaultInt = "default"
    }

    public init(
        type: String,
        description: String,
        enumValues: [String]? = nil,
        minimum: Int? = nil,
        maximum: Int? = nil,
        minLength: Int? = nil,
        defaultInt: Int? = nil
    ) {
        self.type = type
        self.description = description
        self.enumValues = enumValues
        self.minimum = minimum
        self.maximum = maximum
        self.minLength = minLength
        self.defaultInt = defaultInt
    }

    public func toSendableDictionary() -> [String: any Sendable] {
        var dict: [String: any Sendable] = [
            "type": type,
            "description": description
        ]
        if let enumValues {
            dict["enum"] = enumValues
        }
        if let minimum {
            dict["minimum"] = minimum
        }
        if let maximum {
            dict["maximum"] = maximum
        }
        if let minLength {
            dict["minLength"] = minLength
        }
        if let defaultInt {
            dict["default"] = defaultInt
        }
        return dict
    }
}

/// JSON Schema object describing a tool's `parameters` block.
public struct ToolParametersSchema: Sendable, Codable, Equatable {
    public let type: String
    public let properties: [String: ToolPropertySchema]
    public let required: [String]
    public let additionalProperties: Bool

    public init(
        properties: [String: ToolPropertySchema],
        required: [String],
        additionalProperties: Bool = false
    ) {
        self.type = "object"
        self.properties = properties
        self.required = required.sorted()
        self.additionalProperties = additionalProperties
    }

    public func toSendableDictionary() -> [String: any Sendable] {
        var encodedProperties: [String: any Sendable] = [:]
        for (key, value) in properties {
            encodedProperties[key] = value.toSendableDictionary()
        }
        return [
            "type": type,
            "properties": encodedProperties,
            "required": required,
            "additionalProperties": additionalProperties
        ]
    }
}

/// Function declaration inside an OpenAI/Qwen3.5 tool envelope.
public struct ToolFunctionSchema: Sendable, Codable, Equatable {
    public let name: String
    public let description: String
    public let parameters: ToolParametersSchema

    public init(name: String, description: String, parameters: ToolParametersSchema) {
        self.name = name
        self.description = description
        self.parameters = parameters
    }

    public func toSendableDictionary() -> [String: any Sendable] {
        [
            "name": name,
            "description": description,
            "parameters": parameters.toSendableDictionary()
        ]
    }
}

/// Codable OpenAI/Qwen3.5-compatible tool JSON schema envelope (`{"type": "function", "function": ...}`).
public struct ToolJSONSchema: Sendable, Codable, Equatable {
    public let type: String
    public let function: ToolFunctionSchema

    public init(function: ToolFunctionSchema) {
        self.type = "function"
        self.function = function
    }

    public var toolName: EndymionToolName? {
        EndymionToolName(rawValue: function.name)
    }

    public func toSendableDictionary() -> [String: any Sendable] {
        [
            "type": type,
            "function": function.toSendableDictionary()
        ]
    }
}

/// Single source of truth for Endymion's 8 typed tool JSON schemas.
public enum EndymionToolCatalog {
    /// Returns the typed `ToolJSONSchema` list, omitting `fetch_latest_docs` when `includeOnlineTools == false`.
    public static func schemas(includeOnlineTools: Bool = false) -> [ToolJSONSchema] {
        EndymionToolName.allCases
            .filter { includeOnlineTools || !$0.requiresOnlineAccess }
            .map(schema(for:))
    }

    /// Returns OpenAI/Qwen3.5-compatible `[[String: any Sendable]]` tool specs for `mlx-swift-lm`.
    public static func toolSpecs(includeOnlineTools: Bool = false) -> [[String: any Sendable]] {
        schemas(includeOnlineTools: includeOnlineTools).map { $0.toSendableDictionary() }
    }

    /// Returns the JSON schema for a specific Endymion tool.
    public static func schema(for tool: EndymionToolName) -> ToolJSONSchema {
        switch tool {
        case .readLearnerProfile:
            return ToolJSONSchema(
                function: ToolFunctionSchema(
                    name: tool.rawValue,
                    description: "Fetch the learner's anchor domains, pacing, depth target, cognitive budget, and effective past analogies.",
                    parameters: ToolParametersSchema(properties: [:], required: [])
                )
            )

        case .updateLearnerPreference:
            return ToolJSONSchema(
                function: ToolFunctionSchema(
                    name: tool.rawValue,
                    description: "Update a preference field on the learner profile when the learner states a preference or shows a consistent pattern.",
                    parameters: ToolParametersSchema(
                        properties: [
                            "field": ToolPropertySchema(
                                type: "string",
                                description: "Learner profile field to update.",
                                enumValues: LearnerPreferenceField.allCases.map(\.rawValue)
                            ),
                            "value": ToolPropertySchema(
                                type: "string",
                                description: "New preference value. Allowed enum values — abstraction_direction: [bottom_up, top_down]; pacing_mode: [socratic, guided, rapid_review]; depth_target: [practical_intuition, engineering_implementation, cs_rigor_and_proofs]; cognitive_budget: [short, deep_focus]; anchor_domains and effective_analogies accept any non-empty string or JSON list.",
                                minLength: 1
                            ),
                            "reason": ToolPropertySchema(
                                type: "string",
                                description: "Brief explanation of why this learner preference is being updated.",
                                minLength: 1
                            )
                        ],
                        required: Array(UpdateLearnerPreferenceArguments.requiredJSONKeys)
                    )
                )
            )

        case .getConceptState:
            return ToolJSONSchema(
                function: ToolFunctionSchema(
                    name: tool.rawValue,
                    description: "Fetch mastery score, prerequisite concepts, unresolved misconceptions, and due FSRS cards for a concept and its neighbors.",
                    parameters: ToolParametersSchema(
                        properties: [
                            "concept_query": ToolPropertySchema(
                                type: "string",
                                description: "Concept identifier or natural-language concept name to look up.",
                                minLength: 1
                            )
                        ],
                        required: Array(GetConceptStateArguments.requiredJSONKeys)
                    )
                )
            )

        case .recordLearningEvent:
            return ToolJSONSchema(
                function: ToolFunctionSchema(
                    name: tool.rawValue,
                    description: "Atomically update concept mastery, log misconceptions or effective analogies, and update the FSRS schedule.",
                    parameters: ToolParametersSchema(
                        properties: [
                            "concept_id": ToolPropertySchema(
                                type: "string",
                                description: "Identifier of the target concept node.",
                                minLength: 1
                            ),
                            "phase": ToolPropertySchema(
                                type: "string",
                                description: "Pedagogical state machine phase during which this event occurred.",
                                enumValues: LearningEventPhase.allCases.map(\.rawValue)
                            ),
                            "outcome": ToolPropertySchema(
                                type: "string",
                                description: "Learner performance outcome for the check or explanation.",
                                enumValues: LearningEventOutcome.allCases.map(\.rawValue)
                            ),
                            "learner_confidence": ToolPropertySchema(
                                type: "integer",
                                description: "Optional self-reported confidence rating before feedback (1 = guessing, 2 = somewhat sure, 3 = very sure).",
                                minimum: RecordLearningEventArguments.validConfidenceRange.lowerBound,
                                maximum: RecordLearningEventArguments.validConfidenceRange.upperBound
                            ),
                            "misconception": ToolPropertySchema(
                                type: "string",
                                description: "Optional concise description of a diagnosed false belief.",
                                minLength: 1
                            ),
                            "analogy_that_clicked": ToolPropertySchema(
                                type: "string",
                                description: "Optional analogy that noticeably helped the learner grasp the concept.",
                                minLength: 1
                            )
                        ],
                        required: Array(RecordLearningEventArguments.requiredJSONKeys)
                    )
                )
            )

        case .searchStudySources:
            return ToolJSONSchema(
                function: ToolFunctionSchema(
                    name: tool.rawValue,
                    description: "Search indexed local PDFs, Markdown/DocC notes, and cached docs using hybrid BM25 + vector search.",
                    parameters: ToolParametersSchema(
                        properties: [
                            "query": ToolPropertySchema(
                                type: "string",
                                description: "Search query for concepts, APIs, invariants, or examples.",
                                minLength: 1
                            ),
                            "domain": ToolPropertySchema(
                                type: "string",
                                description: "Optional subject domain filter (e.g. concurrency, distributed-systems).",
                                minLength: 1
                            ),
                            "tool_version": ToolPropertySchema(
                                type: "string",
                                description: "Optional SDK or tool version filter (e.g. swift-6.0).",
                                minLength: 1
                            ),
                            "top_k": ToolPropertySchema(
                                type: "integer",
                                description: "Maximum number of cited passages to return (1-20, default 5).",
                                minimum: SearchStudySourcesArguments.validTopKRange.lowerBound,
                                maximum: SearchStudySourcesArguments.validTopKRange.upperBound,
                                defaultInt: SearchStudySourcesArguments.defaultTopK
                            )
                        ],
                        required: Array(SearchStudySourcesArguments.requiredJSONKeys)
                    )
                )
            )

        case .emitVisualArtifact:
            return ToolJSONSchema(
                function: ToolFunctionSchema(
                    name: tool.rawValue,
                    description: "Emit a structured dual-coding visual artifact for Endymion's side canvas.",
                    parameters: ToolParametersSchema(
                        properties: [
                            "kind": ToolPropertySchema(
                                type: "string",
                                description: "Visual artifact rendering format.",
                                enumValues: VisualArtifactKind.allCases.map(\.rawValue)
                            ),
                            "title": ToolPropertySchema(
                                type: "string",
                                description: "Concise heading for the visual artifact.",
                                minLength: 1
                            ),
                            "body": ToolPropertySchema(
                                type: "string",
                                description: "Structured body content (Mermaid graph, memory layout box, trace table, diff, or comparison table).",
                                minLength: 1
                            )
                        ],
                        required: Array(EmitVisualArtifactArguments.requiredJSONKeys)
                    )
                )
            )

        case .verifyCodeSnippet:
            return ToolJSONSchema(
                function: ToolFunctionSchema(
                    name: tool.rawValue,
                    description: "Compile and run a Swift, C, or Python code snippet in an isolated local sandbox before presenting it to the learner.",
                    parameters: ToolParametersSchema(
                        properties: [
                            "language": ToolPropertySchema(
                                type: "string",
                                description: "Programming language toolchain to run.",
                                enumValues: CodeLanguage.allCases.map(\.rawValue)
                            ),
                            "code": ToolPropertySchema(
                                type: "string",
                                description: "Complete self-contained source snippet to compile and execute.",
                                minLength: 1
                            ),
                            "expected_output": ToolPropertySchema(
                                type: "string",
                                description: "Optional expected stdout to check against actual execution output."
                            )
                        ],
                        required: Array(VerifyCodeSnippetArguments.requiredJSONKeys)
                    )
                )
            )

        case .fetchLatestDocs:
            return ToolJSONSchema(
                function: ToolFunctionSchema(
                    name: tool.rawValue,
                    description: "Opt-in online tool (disabled in Offline Mode) that fetches official HTTPS documentation or release notes for caching locally.",
                    parameters: ToolParametersSchema(
                        properties: [
                            "url_or_query": ToolPropertySchema(
                                type: "string",
                                description: "Official HTTPS documentation URL to fetch.",
                                minLength: 1
                            ),
                            "tool_name": ToolPropertySchema(
                                type: "string",
                                description: "Name of the framework, language, or CLI tool being documented.",
                                minLength: 1
                            ),
                            "tool_version": ToolPropertySchema(
                                type: "string",
                                description: "Version identifier associated with the fetched documentation.",
                                minLength: 1
                            )
                        ],
                        required: Array(FetchLatestDocsArguments.requiredJSONKeys)
                    )
                )
            )
        }
    }
}

// MARK: - Strict Tool Argument Decoding & Retryable Errors

/// Structured validation and decoding errors with model-actionable retry descriptions.
public enum ToolArgumentError: Error, LocalizedError, Sendable, Equatable, CustomStringConvertible {
    case unknownTool(name: String, allowedTools: [String])
    case toolDisabledOffline(tool: EndymionToolName)
    case malformedJSON(tool: EndymionToolName, detail: String)
    case notJSONObject(tool: EndymionToolName)
    case unknownKeys(tool: EndymionToolName, keys: [String], allowedKeys: [String])
    case missingRequiredKeys(tool: EndymionToolName, keys: [String])
    case invalidEnumValue(tool: EndymionToolName, field: String, allowedValues: [String])
    case decodingFailed(tool: EndymionToolName, field: String?, detail: String)
    case validationFailed(tool: EndymionToolName, field: String, reason: String)

    /// Concise, retryable correction feedback safe to return directly to the model.
    public var retryPromptMessage: String {
        switch self {
        case .unknownTool(let name, let allowedTools):
            return "Unknown tool '\(name)'. Allowed tools: \(allowedTools.joined(separator: ", "))."
        case .toolDisabledOffline(let tool):
            return "Tool '\(tool.rawValue)' is disabled in Offline Mode. Use local study sources instead."
        case .malformedJSON(let tool, let detail):
            return "Invalid JSON arguments for '\(tool.rawValue)': \(detail). Return a single valid JSON object."
        case .notJSONObject(let tool):
            return "Arguments for '\(tool.rawValue)' must be a JSON object."
        case .unknownKeys(let tool, let keys, let allowedKeys):
            let allowedDescription = allowedKeys.isEmpty ? "none (pass {})" : allowedKeys.joined(separator: ", ")
            return "Unknown argument key(s) \(keys.joined(separator: ", ")) for '\(tool.rawValue)'. Allowed keys: \(allowedDescription)."
        case .missingRequiredKeys(let tool, let keys):
            return "Missing required argument(s) \(keys.joined(separator: ", ")) for '\(tool.rawValue)'."
        case .invalidEnumValue(let tool, let field, let allowedValues):
            return "Invalid value for '\(field)' in '\(tool.rawValue)'. Allowed values: \(allowedValues.joined(separator: ", "))."
        case .decodingFailed(let tool, let field, let detail):
            if let field {
                return "Invalid argument '\(field)' for '\(tool.rawValue)': \(detail)."
            }
            return "Could not decode arguments for '\(tool.rawValue)': \(detail)."
        case .validationFailed(let tool, let field, let reason):
            return "Validation failed for '\(field)' in '\(tool.rawValue)': \(reason)."
        }
    }

    public var description: String { retryPromptMessage }
    public var errorDescription: String? { retryPromptMessage }
}

/// Strictly parses and validates raw JSON tool arguments, rejecting unknown keys,
/// missing required fields, type mismatches, and domain invariant violations.
public struct ToolArgumentDecoder: Sendable {
    public init() {}

    /// Decodes and validates a specific strongly-typed tool argument payload from raw JSON bytes.
    public func decode<T: EndymionToolArguments>(_ type: T.Type, from data: Data) throws -> T {
        let jsonObject: Any
        do {
            jsonObject = try JSONSerialization.jsonObject(with: data, options: [])
        } catch {
            throw ToolArgumentError.malformedJSON(tool: T.toolName, detail: error.localizedDescription)
        }

        guard let rawDictionary = jsonObject as? [String: Any] else {
            throw ToolArgumentError.notJSONObject(tool: T.toolName)
        }

        let unknownKeys = Set(rawDictionary.keys).subtracting(T.allowedJSONKeys).sorted()
        if !unknownKeys.isEmpty {
            throw ToolArgumentError.unknownKeys(
                tool: T.toolName,
                keys: unknownKeys,
                allowedKeys: T.allowedJSONKeys.sorted()
            )
        }

        let missingKeys = T.requiredJSONKeys.filter { key in
            guard let value = rawDictionary[key] else { return true }
            return value is NSNull
        }.sorted()
        if !missingKeys.isEmpty {
            throw ToolArgumentError.missingRequiredKeys(tool: T.toolName, keys: missingKeys)
        }

        let decoded: T
        do {
            decoded = try JSONDecoder().decode(T.self, from: data)
        } catch let error as DecodingError {
            throw mapDecodingError(error, for: T.toolName)
        } catch {
            throw ToolArgumentError.decodingFailed(
                tool: T.toolName,
                field: nil,
                detail: error.localizedDescription
            )
        }

        try decoded.validate()
        return decoded
    }

    /// Decodes and validates a specific strongly-typed tool argument payload from a UTF-8 JSON string.
    public func decode<T: EndymionToolArguments>(_ type: T.Type, fromJSON json: String) throws -> T {
        guard let data = json.data(using: .utf8) else {
            throw ToolArgumentError.malformedJSON(tool: T.toolName, detail: "Arguments string is not valid UTF-8")
        }
        return try decode(type, from: data)
    }

    /// Decodes any tool call by tool name and raw JSON bytes, enforcing the offline/online tool gate.
    public func decodeCall(
        name: String,
        argumentsData: Data,
        includeOnlineTools: Bool = false
    ) throws -> DecodedToolCall {
        guard let toolName = EndymionToolName(rawValue: name) else {
            let allowed = EndymionToolCatalog.schemas(includeOnlineTools: includeOnlineTools).map(\.function.name)
            throw ToolArgumentError.unknownTool(name: name, allowedTools: allowed)
        }

        if toolName.requiresOnlineAccess && !includeOnlineTools {
            throw ToolArgumentError.toolDisabledOffline(tool: toolName)
        }

        switch toolName {
        case .readLearnerProfile:
            return .readLearnerProfile(try decode(ReadLearnerProfileArguments.self, from: argumentsData))
        case .updateLearnerPreference:
            return .updateLearnerPreference(try decode(UpdateLearnerPreferenceArguments.self, from: argumentsData))
        case .getConceptState:
            return .getConceptState(try decode(GetConceptStateArguments.self, from: argumentsData))
        case .recordLearningEvent:
            return .recordLearningEvent(try decode(RecordLearningEventArguments.self, from: argumentsData))
        case .searchStudySources:
            return .searchStudySources(try decode(SearchStudySourcesArguments.self, from: argumentsData))
        case .emitVisualArtifact:
            return .emitVisualArtifact(try decode(EmitVisualArtifactArguments.self, from: argumentsData))
        case .verifyCodeSnippet:
            return .verifyCodeSnippet(try decode(VerifyCodeSnippetArguments.self, from: argumentsData))
        case .fetchLatestDocs:
            return .fetchLatestDocs(try decode(FetchLatestDocsArguments.self, from: argumentsData))
        }
    }

    /// Decodes any tool call by tool name and UTF-8 JSON string, enforcing the offline/online tool gate.
    public func decodeCall(
        name: String,
        argumentsJSON: String,
        includeOnlineTools: Bool = false
    ) throws -> DecodedToolCall {
        let data = Data(argumentsJSON.utf8)
        return try decodeCall(name: name, argumentsData: data, includeOnlineTools: includeOnlineTools)
    }

    private func mapDecodingError(_ error: DecodingError, for tool: EndymionToolName) -> ToolArgumentError {
        let schemaProperties = EndymionToolCatalog.schema(for: tool).function.parameters.properties

        switch error {
        case .keyNotFound(let key, _):
            return .missingRequiredKeys(tool: tool, keys: [key.stringValue])

        case .valueNotFound(let expectedType, let context):
            let field = context.codingPath.last?.stringValue
            return .decodingFailed(
                tool: tool,
                field: field,
                detail: "expected \(expectedType) value but found null"
            )

        case .typeMismatch(let expectedType, let context):
            let field = context.codingPath.last?.stringValue
            return .decodingFailed(
                tool: tool,
                field: field,
                detail: "expected type \(expectedType)"
            )

        case .dataCorrupted(let context):
            let field = context.codingPath.last?.stringValue
            if let field, let enumValues = schemaProperties[field]?.enumValues {
                return .invalidEnumValue(tool: tool, field: field, allowedValues: enumValues)
            }
            return .decodingFailed(
                tool: tool,
                field: field,
                detail: context.debugDescription
            )

        @unknown default:
            return .decodingFailed(tool: tool, field: nil, detail: error.localizedDescription)
        }
    }
}

// MARK: - Internal Validation Helpers

private func requireNonBlank(_ value: String, field: String, tool: EndymionToolName) throws {
    if value.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
        throw ToolArgumentError.validationFailed(
            tool: tool,
            field: field,
            reason: "must not be empty or whitespace-only"
        )
    }
}
