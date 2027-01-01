import EndymionCore
import EndymionInference
import EndymionMemory
import EndymionPedagogy
import EndymionRAG
import EndymionTools
import Foundation

// MARK: - Router DTOs (Requests & Responses)

/// Minimal liveness response returned on unauthenticated `GET /health` when bearer auth is enabled.
public struct MinimalHealthResponse: Sendable, Codable, Equatable {
    public let status: String

    public init(status: String = "ok") {
        self.status = status
    }
}

/// Full server diagnostics response for `GET /health`.
public struct HealthResponse: Sendable, Codable, Equatable {
    public let status: String
    public let hardwareTier: String
    public let physicalMemoryBytes: UInt64
    public let physicalMemoryGiB: Double
    public let modelID: String
    public let memoryPressure: String
    public let sqliteHealthy: Bool
    public let allowOnlineDocs: Bool

    enum CodingKeys: String, CodingKey {
        case status
        case hardwareTier = "hardware_tier"
        case physicalMemoryBytes = "physical_memory_bytes"
        case physicalMemoryGiB = "physical_memory_gib"
        case modelID = "model_id"
        case memoryPressure = "memory_pressure"
        case sqliteHealthy = "sqlite_healthy"
        case allowOnlineDocs = "allow_online_docs"
    }
}

/// Partial update body for `PATCH /api/profile`.
public struct PatchProfileRequest: Sendable, Codable, Equatable {
    public let profileID: String?
    public let anchorDomains: [String]?
    public let abstractionDirection: String?
    public let pacingMode: String?
    public let depthTarget: String?
    public let cognitiveBudget: String?

    enum CodingKeys: String, CodingKey {
        case profileID = "profile_id"
        case anchorDomains = "anchor_domains"
        case abstractionDirection = "abstraction_direction"
        case pacingMode = "pacing_mode"
        case depthTarget = "depth_target"
        case cognitiveBudget = "cognitive_budget"
    }

    public init(
        profileID: String? = nil,
        anchorDomains: [String]? = nil,
        abstractionDirection: String? = nil,
        pacingMode: String? = nil,
        depthTarget: String? = nil,
        cognitiveBudget: String? = nil
    ) {
        self.profileID = profileID
        self.anchorDomains = anchorDomains
        self.abstractionDirection = abstractionDirection
        self.pacingMode = pacingMode
        self.depthTarget = depthTarget
        self.cognitiveBudget = cognitiveBudget
    }
}

/// Response wrapper for `GET /api/concepts`.
public struct ConceptsListResponse: Sendable, Codable, Equatable {
    public let concepts: [ConceptNode]
}

/// Enriched FSRS warm-up queue item for `GET /api/reviews/due`.
public struct DueReviewEntryResponse: Sendable, Codable, Equatable {
    public let card: ReviewCard
    public let conceptTitle: String
    public let conceptDomain: String
    public let masteryScore: Double
    public let currentPhase: String
    public let overdueDays: Double

    enum CodingKeys: String, CodingKey {
        case card
        case conceptTitle = "concept_title"
        case conceptDomain = "concept_domain"
        case masteryScore = "mastery_score"
        case currentPhase = "current_phase"
        case overdueDays = "overdue_days"
    }
}

/// Response wrapper for `GET /api/reviews/due`.
public struct DueReviewsResponse: Sendable, Codable, Equatable {
    public let dueReviews: [DueReviewEntryResponse]

    enum CodingKeys: String, CodingKey {
        case dueReviews = "due_reviews"
    }
}

/// Response wrapper for `GET /api/documents`.
public struct DocumentsListResponse: Sendable, Codable, Equatable {
    public let documents: [StudyDocument]
}

/// Request body for `POST /api/documents/search`.
public struct SearchDocumentsRequest: Sendable, Codable, Equatable {
    public let query: String
    public let domain: String?
    public let toolVersion: String?
    public let topK: Int?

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
        topK: Int? = nil
    ) {
        self.query = query
        self.domain = domain
        self.toolVersion = toolVersion
        self.topK = topK
    }
}

/// Cited hybrid RAG hit returned by `POST /api/documents/search`.
public struct DocumentSearchHitResponse: Sendable, Codable, Equatable {
    public let chunkID: String
    public let documentID: String
    public let documentTitle: String
    public let headingPath: String
    public let pageNumber: Int?
    public let toolVersion: String?
    public let sourceURL: String?
    public let content: String
    public let citationHeader: String
    public let rrfScore: Double
    public let bm25Rank: Int?
    public let vectorRank: Int?

    enum CodingKeys: String, CodingKey {
        case chunkID = "chunk_id"
        case documentID = "document_id"
        case documentTitle = "document_title"
        case headingPath = "heading_path"
        case pageNumber = "page_number"
        case toolVersion = "tool_version"
        case sourceURL = "source_url"
        case content
        case citationHeader = "citation_header"
        case rrfScore = "rrf_score"
        case bm25Rank = "bm25_rank"
        case vectorRank = "vector_rank"
    }

    init(hit: RAGSearchHit) {
        self.chunkID = hit.chunkID
        self.documentID = hit.documentID
        self.documentTitle = hit.documentTitle
        self.headingPath = hit.headingPath
        self.pageNumber = hit.pageNumber
        self.toolVersion = hit.toolVersion
        self.sourceURL = hit.sourceURL
        self.content = hit.content
        self.citationHeader = hit.citationHeader
        self.rrfScore = hit.rrfScore
        self.bm25Rank = hit.bm25Rank
        self.vectorRank = hit.vectorRank
    }
}

/// Response wrapper for `POST /api/documents/search`.
public struct SearchDocumentsResponse: Sendable, Codable, Equatable {
    public let query: String
    public let results: [DocumentSearchHitResponse]
}

/// Response wrapper for `GET /api/sessions`.
public struct SessionsListResponse: Sendable, Codable, Equatable {
    public let sessions: [TutorSession]
}

/// Request body for `POST /api/sessions`.
public struct CreateSessionRequest: Sendable, Codable, Equatable {
    public let topicGoal: String
    public let conceptID: String?
    public let profileID: String?

    enum CodingKeys: String, CodingKey {
        case topicGoal = "topic_goal"
        case conceptID = "concept_id"
        case profileID = "profile_id"
    }

    public init(
        topicGoal: String,
        conceptID: String? = nil,
        profileID: String? = nil
    ) {
        self.topicGoal = topicGoal
        self.conceptID = conceptID
        self.profileID = profileID
    }
}

/// Response body for `POST /api/sessions`.
public struct CreateSessionResponse: Sendable, Codable, Equatable {
    public let session: TutorSession
    public let conceptID: String
    public let phase: String

    enum CodingKeys: String, CodingKey {
        case session
        case conceptID = "concept_id"
        case phase
    }
}

/// Request body for `POST /api/sessions/:id/turns`.
public struct SendTurnRequest: Sendable, Codable, Equatable {
    public let content: String
    public let learnerConfidence: Int?

    enum CodingKeys: String, CodingKey {
        case content
        case learnerConfidence = "learner_confidence"
    }

    public init(content: String, learnerConfidence: Int? = nil) {
        self.content = content
        self.learnerConfidence = learnerConfidence
    }
}

/// Tool execution summary returned in `POST /api/sessions/:id/turns`.
public struct ExecutedToolSummary: Sendable, Codable, Equatable {
    public let toolCallID: String
    public let toolName: String
    public let succeeded: Bool
    public let retryable: Bool
    public let payloadJSON: String

    enum CodingKeys: String, CodingKey {
        case toolCallID = "tool_call_id"
        case toolName = "tool_name"
        case succeeded
        case retryable
        case payloadJSON = "payload_json"
    }

    init(_ executed: ExecutedToolCall) {
        self.toolCallID = executed.call.id
        self.toolName = executed.call.name
        self.succeeded = executed.outcome.succeeded
        self.retryable = executed.outcome.retryable
        self.payloadJSON = executed.outcome.payloadJSON
    }
}

/// Snake-case inference telemetry returned in `POST /api/sessions/:id/turns`.
public struct TurnTelemetryResponse: Sendable, Codable, Equatable {
    public let promptTokens: Int
    public let cachedPromptTokens: Int
    public let generatedTokens: Int
    public let promptTokensPerSecond: Double
    public let generationTokensPerSecond: Double
    public let peakMemoryBytes: Int
    public let prefixSnapshotReused: Bool

    enum CodingKeys: String, CodingKey {
        case promptTokens = "prompt_tokens"
        case cachedPromptTokens = "cached_prompt_tokens"
        case generatedTokens = "generated_tokens"
        case promptTokensPerSecond = "prompt_tokens_per_second"
        case generationTokensPerSecond = "generation_tokens_per_second"
        case peakMemoryBytes = "peak_memory_bytes"
        case prefixSnapshotReused = "prefix_snapshot_reused"
    }

    init(_ telemetry: InferenceTelemetry) {
        self.promptTokens = telemetry.promptTokens
        self.cachedPromptTokens = telemetry.cachedPromptTokens
        self.generatedTokens = telemetry.generatedTokens
        self.promptTokensPerSecond = telemetry.promptTokensPerSecond
        self.generationTokensPerSecond = telemetry.generationTokensPerSecond
        self.peakMemoryBytes = telemetry.peakMemoryBytes
        self.prefixSnapshotReused = telemetry.prefixSnapshotReused
    }
}

/// Response body for `POST /api/sessions/:id/turns`.
public struct SendTurnResponse: Sendable, Codable, Equatable {
    public let sessionID: String
    public let turnID: String
    public let userTurnID: String
    public let conceptID: String
    public let reply: String
    public let reasoning: String
    public let phase: String
    public let visualArtifacts: [VisualArtifact]
    public let executedTools: [ExecutedToolSummary]
    public let telemetry: TurnTelemetryResponse

    enum CodingKeys: String, CodingKey {
        case sessionID = "session_id"
        case turnID = "turn_id"
        case userTurnID = "user_turn_id"
        case conceptID = "concept_id"
        case reply
        case reasoning
        case phase
        case visualArtifacts = "visual_artifacts"
        case executedTools = "executed_tools"
        case telemetry
    }
}

/// Request body for `POST /api/turns/:id/gold`.
public struct MarkGoldTurnRequest: Sendable, Codable, Equatable {
    public let editedContent: String?

    enum CodingKeys: String, CodingKey {
        case editedContent = "edited_content"
    }

    public init(editedContent: String? = nil) {
        self.editedContent = editedContent
    }
}

/// Response body for `POST /api/turns/:id/gold`.
public struct MarkGoldTurnResponse: Sendable, Codable, Equatable {
    public let turnID: String
    public let isGoldExample: Bool
    public let editedGoldContent: String?

    enum CodingKeys: String, CodingKey {
        case turnID = "turn_id"
        case isGoldExample = "is_gold_example"
        case editedGoldContent = "edited_gold_content"
    }
}

// MARK: - EndymionServerRouter Actor

/// Socket-free HTTP/1.1 JSON router for Endymion's local companion API.
///
/// Handles authentication, body-size limits, route dispatch, active `TutorOrchestrator`
/// session management, hybrid RAG search, and Gold JSONL export deterministically so
/// every route can be unit-tested without opening network sockets.
public actor EndymionServerRouter {
    public static let defaultMaxRequestBodyBytes: Int = 1_048_576 // 1 MiB
    public static let defaultMaxCachedOrchestrators: Int = 32

    nonisolated public let memoryStore: MemoryStore
    nonisolated public let ragPipeline: RAGPipeline
    nonisolated public let engine: any InferenceEngine
    nonisolated public let codeVerifier: CodeSnippetVerifier
    nonisolated public let webDocsFetcher: WebDocsFetcher
    nonisolated public let hardwareProfile: HardwareProfile
    nonisolated public let watchdog: MemoryPressureWatchdog?
    nonisolated public let modelID: String
    nonisolated public let allowOnlineDocs: Bool
    nonisolated public let bearerToken: String?
    nonisolated public let requireAuthForHealth: Bool
    nonisolated public let maxRequestBodyBytes: Int
    nonisolated public let maxCachedOrchestrators: Int

    private let toolRouter: ToolRouter
    private var orchestrators: [String: TutorOrchestrator] = [:]
    private var orchestratorLRUOrder: [String] = []

    public init(
        memoryStore: MemoryStore,
        ragPipeline: RAGPipeline,
        engine: any InferenceEngine,
        codeVerifier: CodeSnippetVerifier = CodeSnippetVerifier(),
        webDocsFetcher: WebDocsFetcher? = nil,
        hardwareProfile: HardwareProfile = .detect(),
        watchdog: MemoryPressureWatchdog? = nil,
        modelID: String? = nil,
        allowOnlineDocs: Bool = false,
        bearerToken: String? = nil,
        requireAuthForHealth: Bool = false,
        maxRequestBodyBytes: Int = EndymionServerRouter.defaultMaxRequestBodyBytes,
        maxCachedOrchestrators: Int = EndymionServerRouter.defaultMaxCachedOrchestrators
    ) {
        let trimmedToken = bearerToken?.trimmingCharacters(in: .whitespacesAndNewlines)
        let normalizedToken = (trimmedToken?.isEmpty == false) ? trimmedToken : nil
        let resolvedFetcher = webDocsFetcher ?? WebDocsFetcher(
            policy: DocsPolicy(allowOnlineDocs: allowOnlineDocs)
        )
        let searcher = RAGStudySourceSearcher(pipeline: ragPipeline)

        self.memoryStore = memoryStore
        self.ragPipeline = ragPipeline
        self.engine = engine
        self.codeVerifier = codeVerifier
        self.webDocsFetcher = resolvedFetcher
        self.hardwareProfile = hardwareProfile
        self.watchdog = watchdog
        self.modelID = modelID ?? hardwareProfile.defaultInteractiveModelID
        self.allowOnlineDocs = allowOnlineDocs
        self.bearerToken = normalizedToken
        self.requireAuthForHealth = requireAuthForHealth
        self.maxRequestBodyBytes = max(1, maxRequestBodyBytes)
        self.maxCachedOrchestrators = max(1, maxCachedOrchestrators)
        self.toolRouter = ToolRouter(
            memoryStore: memoryStore,
            codeVerifier: codeVerifier,
            webDocsFetcher: resolvedFetcher,
            studySourceSearcher: searcher
        )
    }

    /// Waits for asynchronous post-turn bookkeeping across all active session orchestrators.
    public func flushAllBookkeeping() async {
        for orchestrator in orchestrators.values {
            await orchestrator.flushBookkeeping()
        }
    }

    /// Handles one parsed HTTP request and returns a complete JSON or NDJSON `HTTPResponse`.
    public func handle(_ request: HTTPRequest, now: Date = Date()) async -> HTTPResponse {
        // 1. Enforce request body size limit before auth/decoding.
        if request.body.count > maxRequestBodyBytes {
            return .error(
                .payloadTooLarge,
                code: "payload_too_large",
                message: "Request body (\(request.body.count) bytes) exceeds the \(maxRequestBodyBytes)-byte limit."
            )
        }

        // 2. Enforce constant-time bearer-token authentication when configured.
        let isHealthGet = request.path == "/health" && request.method == "GET"
        var healthIsAuthenticated = true

        if let expectedToken = bearerToken {
            let authResult = BearerTokenAuthenticator.verify(
                authorizationHeader: request.header("authorization"),
                expectedToken: expectedToken
            )
            switch authResult {
            case .authorized:
                healthIsAuthenticated = true
            case .missingHeader:
                if isHealthGet && !requireAuthForHealth {
                    healthIsAuthenticated = false
                } else {
                    return Self.unauthorizedResponse()
                }
            case .invalidHeaderOrToken:
                return Self.unauthorizedResponse()
            }
        }

        // 3. Match route pattern and enforce HTTP method.
        guard let matchedRoute = RoutePattern.match(path: request.path) else {
            return .error(
                .notFound,
                code: "not_found",
                message: "Route '\(request.path)' was not found."
            )
        }

        guard matchedRoute.allowedMethods.contains(request.method) else {
            let allowHeader = matchedRoute.allowedMethods.joined(separator: ", ")
            return .error(
                .methodNotAllowed,
                code: "method_not_allowed",
                message: "Method '\(request.method)' is not allowed for '\(request.path)'.",
                extraHeaders: ["Allow": allowHeader]
            )
        }

        // 4. Dispatch route handler.
        do {
            switch matchedRoute {
            case .health:
                return handleHealth(authenticated: healthIsAuthenticated)

            case .profile:
                switch request.method {
                case "GET":
                    return try handleGetProfile(request: request, now: now)
                case "PATCH":
                    return try handlePatchProfile(request: request, now: now)
                default:
                    return methodNotAllowed(matchedRoute, request: request)
                }

            case .concepts:
                return try handleGetConcepts(request: request)

            case .reviewsDue:
                return try handleGetDueReviews(request: request, now: now)

            case .documents:
                return try handleGetDocuments()

            case .documentsSearch:
                return try await handleSearchDocuments(request: request)

            case .sessions:
                switch request.method {
                case "GET":
                    return try handleListSessions(request: request)
                case "POST":
                    return try await handleCreateSession(request: request, now: now)
                default:
                    return methodNotAllowed(matchedRoute, request: request)
                }

            case .sessionTurns(let sessionID):
                return try await handleSendTurn(sessionID: sessionID, request: request, now: now)

            case .turnGold(let turnID):
                return try handleMarkTurnGold(turnID: turnID, request: request)

            case .exportGold:
                return try handleExportGold()
            }
        } catch let error as RouterClientError {
            return error.toResponse()
        } catch let error as MemoryStoreError {
            switch error {
            case .turnNotFound(let id):
                return .error(.notFound, code: "turn_not_found", message: "Tutor turn '\(id)' was not found.")
            case .conceptNotFound(let id):
                return .error(.notFound, code: "concept_not_found", message: "Concept '\(id)' was not found.")
            case .profileNotFound(let id):
                return .error(.notFound, code: "profile_not_found", message: "Learner profile '\(id)' was not found.")
            case .invalidPreferenceField, .invalidPreferenceValue:
                return .error(.badRequest, code: "invalid_preference", message: error.localizedDescription)
            default:
                fputs("[endymion-server] MemoryStore error on \(request.method) \(request.path): \(error)\n", stderr)
                return .error(.internalServerError, code: "internal_server_error", message: "Internal server error.")
            }
        } catch is CancellationError {
            return .error(
                .internalServerError,
                code: "request_cancelled",
                message: "Request cancelled."
            )
        } catch {
            fputs("[endymion-server] Unhandled error on \(request.method) \(request.path): \(error)\n", stderr)
            return .error(
                .internalServerError,
                code: "internal_server_error",
                message: "Internal server error."
            )
        }
    }

    // MARK: - Route Handlers

    private func handleHealth(authenticated: Bool) -> HTTPResponse {
        guard authenticated else {
            return .json(MinimalHealthResponse(status: "ok"))
        }

        let sqliteHealthy = (try? memoryStore.database.verifyConnection()) ?? false
        let pressureLabel: String = switch watchdog?.currentLevel ?? .normal {
        case .normal: "normal"
        case .warning: "warning"
        case .critical: "critical"
        }

        let payload = HealthResponse(
            status: sqliteHealthy ? "ok" : "degraded",
            hardwareTier: hardwareProfile.tier.rawValue,
            physicalMemoryBytes: hardwareProfile.physicalMemoryBytes,
            physicalMemoryGiB: hardwareProfile.physicalMemoryGiB,
            modelID: modelID,
            memoryPressure: pressureLabel,
            sqliteHealthy: sqliteHealthy,
            allowOnlineDocs: allowOnlineDocs
        )
        return .json(payload)
    }

    private func handleGetProfile(request: HTTPRequest, now: Date) throws -> HTTPResponse {
        let profileID = resolvedProfileID(fromQuery: request.queryItem("profile_id"))
        if profileID == LearnerProfile.defaultID {
            let profile = try memoryStore.fetchOrCreateDefaultProfile(now: now)
            return .json(profile)
        }
        guard let existing = try memoryStore.fetchProfile(id: profileID) else {
            throw RouterClientError.notFound(
                code: "profile_not_found",
                message: "Learner profile '\(profileID)' was not found."
            )
        }
        return .json(existing)
    }

    private func handlePatchProfile(request: HTTPRequest, now: Date) throws -> HTTPResponse {
        let patch: PatchProfileRequest = try decodeRequiredJSONBody(request.body)
        let hasAnyField = patch.anchorDomains != nil
            || patch.abstractionDirection != nil
            || patch.pacingMode != nil
            || patch.depthTarget != nil
            || patch.cognitiveBudget != nil
        guard hasAnyField else {
            throw RouterClientError.badRequest(
                code: "empty_patch",
                message: "At least one learner profile field must be provided."
            )
        }

        let rawProfileID = patch.profileID ?? request.queryItem("profile_id")
        let profileID = resolvedProfileID(fromQuery: rawProfileID)
        var profile = try memoryStore.fetchOrCreateProfile(id: profileID, now: now)

        if let domains = patch.anchorDomains {
            var seen = Set<String>()
            var cleaned: [String] = []
            for item in domains {
                let trimmed = item.trimmingCharacters(in: .whitespacesAndNewlines)
                guard !trimmed.isEmpty else { continue }
                if seen.insert(trimmed).inserted {
                    cleaned.append(trimmed)
                }
            }
            profile.anchorDomains = cleaned
        }

        if let rawDirection = patch.abstractionDirection {
            guard let direction = EndymionMemory.AbstractionDirection(rawValue: rawDirection) else {
                throw RouterClientError.badRequest(
                    code: "invalid_abstraction_direction",
                    message: "Invalid abstraction_direction '\(rawDirection)'."
                )
            }
            profile.abstractionDirection = direction
        }

        if let rawPacing = patch.pacingMode {
            guard let pacing = EndymionMemory.PacingMode(rawValue: rawPacing) else {
                throw RouterClientError.badRequest(
                    code: "invalid_pacing_mode",
                    message: "Invalid pacing_mode '\(rawPacing)'."
                )
            }
            profile.pacingMode = pacing
        }

        if let rawDepth = patch.depthTarget {
            guard let depth = EndymionMemory.DepthTarget(rawValue: rawDepth) else {
                throw RouterClientError.badRequest(
                    code: "invalid_depth_target",
                    message: "Invalid depth_target '\(rawDepth)'."
                )
            }
            profile.depthTarget = depth
        }

        if let rawBudget = patch.cognitiveBudget {
            guard let budget = EndymionMemory.CognitiveBudget(rawValue: rawBudget) else {
                throw RouterClientError.badRequest(
                    code: "invalid_cognitive_budget",
                    message: "Invalid cognitive_budget '\(rawBudget)'."
                )
            }
            profile.cognitiveBudget = budget
        }

        profile.updatedAt = now
        try memoryStore.saveProfile(profile)
        return .json(profile)
    }

    private func handleGetConcepts(request: HTTPRequest) throws -> HTTPResponse {
        let domainFilter = request.queryItem("domain")?
            .trimmingCharacters(in: .whitespacesAndNewlines)
        let effectiveDomain = (domainFilter?.isEmpty == false) ? domainFilter : nil
        let ordered = try memoryStore.topologicalOrder(forDomain: effectiveDomain)
        return .json(ConceptsListResponse(concepts: ordered))
    }

    private func handleGetDueReviews(request: HTTPRequest, now: Date) throws -> HTTPResponse {
        var limit: Int? = nil
        if let rawLimit = request.queryItem("limit")?.trimmingCharacters(in: .whitespacesAndNewlines),
           !rawLimit.isEmpty
        {
            guard let parsed = Int(rawLimit), parsed > 0, parsed <= 200 else {
                throw RouterClientError.badRequest(
                    code: "invalid_limit",
                    message: "Query parameter 'limit' must be an integer between 1 and 200."
                )
            }
            limit = parsed
        }

        let cards = try memoryStore.dueReviewCards(asOf: now, limit: limit)
        let entries = try cards.map { card -> DueReviewEntryResponse in
            let concept = try memoryStore.fetchConcept(id: card.conceptID)
            let overdueDays = max(0.0, now.timeIntervalSince(card.dueAt) / 86_400.0)
            return DueReviewEntryResponse(
                card: card,
                conceptTitle: concept?.title ?? card.conceptID,
                conceptDomain: concept?.domain ?? "general",
                masteryScore: concept?.masteryScore ?? 0.0,
                currentPhase: concept?.currentPhase ?? PedagogicalPhase.warmUpReview.storageRawValue,
                overdueDays: overdueDays
            )
        }
        return .json(DueReviewsResponse(dueReviews: entries))
    }

    private func handleGetDocuments() throws -> HTTPResponse {
        let docs = try memoryStore.listStudyDocuments()
        return .json(DocumentsListResponse(documents: docs))
    }

    private func handleSearchDocuments(request: HTTPRequest) async throws -> HTTPResponse {
        let body: SearchDocumentsRequest = try decodeRequiredJSONBody(request.body)
        let trimmedQuery = body.query.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmedQuery.isEmpty else {
            throw RouterClientError.badRequest(
                code: "empty_query",
                message: "Field 'query' must be a non-empty string."
            )
        }

        let topK = body.topK ?? RAGPipeline.defaultTopK
        guard (1...20).contains(topK) else {
            throw RouterClientError.badRequest(
                code: "invalid_top_k",
                message: "Field 'top_k' must be between 1 and 20."
            )
        }

        let hits = try await ragPipeline.search(
            query: trimmedQuery,
            domain: body.domain,
            toolVersion: body.toolVersion,
            topK: topK
        )
        return .json(
            SearchDocumentsResponse(
                query: trimmedQuery,
                results: hits.map(DocumentSearchHitResponse.init)
            )
        )
    }

    private func handleListSessions(request: HTTPRequest) throws -> HTTPResponse {
        let profileFilter = request.queryItem("profile_id")?
            .trimmingCharacters(in: .whitespacesAndNewlines)
        let effectiveProfile = (profileFilter?.isEmpty == false) ? profileFilter : nil
        let sessions = try memoryStore.listSessions(profileID: effectiveProfile)
        return .json(SessionsListResponse(sessions: sessions))
    }

    private func handleCreateSession(request: HTTPRequest, now: Date) async throws -> HTTPResponse {
        let body: CreateSessionRequest = try decodeRequiredJSONBody(request.body)
        let topicGoal = body.topicGoal.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !topicGoal.isEmpty else {
            throw RouterClientError.badRequest(
                code: "empty_topic_goal",
                message: "Field 'topic_goal' must be a non-empty string."
            )
        }

        let profileID = resolvedProfileID(fromQuery: body.profileID)
        let conceptID = Self.resolveConceptID(explicit: body.conceptID, topicGoal: topicGoal)
        let session = TutorSession(
            profileID: profileID,
            topicGoal: topicGoal,
            modelID: modelID,
            startedAt: now
        )

        let orchestrator = try makeOrchestrator(
            session: session,
            initialConceptID: conceptID,
            initialPhase: nil,
            initialHistory: [],
            now: now
        )
        cacheOrchestrator(orchestrator, forSessionID: session.id)

        let initialPhase = await orchestrator.currentPedagogicalState.phase.storageRawValue
        return .json(
            CreateSessionResponse(
                session: session,
                conceptID: conceptID,
                phase: initialPhase
            ),
            status: .created
        )
    }

    private func handleSendTurn(
        sessionID: String,
        request: HTTPRequest,
        now: Date
    ) async throws -> HTTPResponse {
        let body: SendTurnRequest = try decodeRequiredJSONBody(request.body)
        let content = body.content.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !content.isEmpty else {
            throw RouterClientError.badRequest(
                code: "empty_content",
                message: "Field 'content' must be a non-empty string."
            )
        }

        if let confidence = body.learnerConfidence, !(1...3).contains(confidence) {
            throw RouterClientError.badRequest(
                code: "invalid_learner_confidence",
                message: "Field 'learner_confidence' must be between 1 and 3."
            )
        }

        let orchestrator = try resolveOrRehydrateOrchestrator(sessionID: sessionID, now: now)
        let result = try await orchestrator.handleUserMessage(
            content,
            learnerConfidence: body.learnerConfidence,
            now: now
        )

        let response = SendTurnResponse(
            sessionID: sessionID,
            turnID: result.assistantTurn.id,
            userTurnID: result.userTurn.id,
            conceptID: result.pedagogicalState.conceptID,
            reply: result.answerText,
            reasoning: result.reasoningText,
            phase: result.pedagogicalState.phase.storageRawValue,
            visualArtifacts: result.visualArtifacts,
            executedTools: result.executedToolCalls.map(ExecutedToolSummary.init),
            telemetry: TurnTelemetryResponse(result.telemetry)
        )
        return .json(response)
    }

    private func handleMarkTurnGold(turnID: String, request: HTTPRequest) throws -> HTTPResponse {
        var editedContent: String? = nil
        if !request.body.isEmpty {
            guard let rawUTF8 = String(data: request.body, encoding: .utf8) else {
                throw RouterClientError.badRequest(
                    code: "invalid_utf8",
                    message: "Request body must be valid UTF-8 JSON."
                )
            }
            let trimmedRaw = rawUTF8.trimmingCharacters(in: .whitespacesAndNewlines)
            if !trimmedRaw.isEmpty {
                let payload: MarkGoldTurnRequest = try decodeRequiredJSONBody(request.body)
                if let rawEdited = payload.editedContent {
                    let trimmed = rawEdited.trimmingCharacters(in: .whitespacesAndNewlines)
                    guard !trimmed.isEmpty else {
                        throw RouterClientError.badRequest(
                            code: "empty_edited_content",
                            message: "Field 'edited_content' must be non-empty when supplied."
                        )
                    }
                    editedContent = trimmed
                }
            }
        }

        try memoryStore.markTurnGold(turnID: turnID, editedContent: editedContent)
        return .json(
            MarkGoldTurnResponse(
                turnID: turnID,
                isGoldExample: true,
                editedGoldContent: editedContent
            )
        )
    }

    private func handleExportGold() throws -> HTTPResponse {
        let jsonl = try memoryStore.exportGoldSessionsJSONL()
        return .ndjson(jsonl)
    }

    // MARK: - Helpers

    private func makeOrchestrator(
        session: TutorSession,
        initialConceptID: String,
        initialPhase: PedagogicalPhase?,
        initialHistory: [InferenceMessage],
        now: Date
    ) throws -> TutorOrchestrator {
        let config = TutorOrchestratorConfiguration(
            allowOnlineDocs: allowOnlineDocs,
            hardwareProfile: hardwareProfile
        )
        return try TutorOrchestrator(
            session: session,
            initialConceptID: initialConceptID,
            initialPhase: initialPhase,
            initialHistory: initialHistory,
            memoryStore: memoryStore,
            toolRouter: toolRouter,
            engine: engine,
            watchdog: watchdog,
            configuration: config,
            now: now
        )
    }

    private func resolveOrRehydrateOrchestrator(
        sessionID: String,
        now: Date
    ) throws -> TutorOrchestrator {
        if let existing = orchestrators[sessionID] {
            touchOrchestratorLRU(sessionID)
            return existing
        }

        guard let session = try memoryStore.fetchSession(id: sessionID) else {
            throw RouterClientError.notFound(
                code: "session_not_found",
                message: "Tutor session '\(sessionID)' was not found."
            )
        }

        let priorTurns = try memoryStore.turns(forSession: sessionID)
        let conceptID = priorTurns.last?.conceptID
            ?? Self.resolveConceptID(explicit: nil, topicGoal: session.topicGoal)

        // Prefer the persisted post-turn phase on ConceptNode (updated by bookkeeping)
        // so server restarts never regress one pedagogical step back to the turn-start phase.
        let conceptPhase = try memoryStore.fetchConcept(id: conceptID)
            .flatMap { PedagogicalPhase(storageRawValue: $0.currentPhase) }
        let priorTurnPhase = priorTurns.last?.phase
            .flatMap(PedagogicalPhase.init(storageRawValue:))
        let resolvedPhase = conceptPhase ?? priorTurnPhase ?? .diagnosePrior

        let priorHistory: [InferenceMessage] = priorTurns.compactMap { turn in
            switch turn.role {
            case .user:
                return .user(turn.content)
            case .assistant:
                return .assistant(turn.content)
            case .system, .tool:
                return nil
            }
        }

        let rebuilt = try makeOrchestrator(
            session: session,
            initialConceptID: conceptID,
            initialPhase: resolvedPhase,
            initialHistory: priorHistory,
            now: now
        )
        cacheOrchestrator(rebuilt, forSessionID: sessionID)
        return rebuilt
    }

    private func cacheOrchestrator(_ orchestrator: TutorOrchestrator, forSessionID sessionID: String) {
        orchestrators[sessionID] = orchestrator
        touchOrchestratorLRU(sessionID)

        while orchestrators.count > maxCachedOrchestrators, let oldestID = orchestratorLRUOrder.first {
            orchestratorLRUOrder.removeFirst()
            if oldestID == sessionID {
                continue
            }
            if let evicted = orchestrators.removeValue(forKey: oldestID) {
                Task {
                    await evicted.flushBookkeeping()
                }
            }
        }
    }

    private func touchOrchestratorLRU(_ sessionID: String) {
        orchestratorLRUOrder.removeAll { $0 == sessionID }
        orchestratorLRUOrder.append(sessionID)
    }

    private func decodeRequiredJSONBody<T: Decodable>(_ data: Data) throws -> T {
        guard !data.isEmpty else {
            throw RouterClientError.badRequest(
                code: "empty_body",
                message: "Expected a JSON request body."
            )
        }
        let decoder = EndymionServerJSON.makeDecoder()
        do {
            return try decoder.decode(T.self, from: data)
        } catch {
            throw RouterClientError.badRequest(
                code: "invalid_json",
                message: "Failed to decode JSON request body: \(error.localizedDescription)"
            )
        }
    }

    private func resolvedProfileID(fromQuery raw: String?) -> String {
        let trimmed = raw?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        return trimmed.isEmpty ? LearnerProfile.defaultID : trimmed
    }

    private static func resolveConceptID(explicit: String?, topicGoal: String) -> String {
        if let explicit = explicit?.trimmingCharacters(in: .whitespacesAndNewlines),
           !explicit.isEmpty
        {
            return explicit
        }
        let lowered = topicGoal.lowercased()
        var slug = ""
        var previousWasDash = false
        for scalar in lowered.unicodeScalars {
            if CharacterSet.alphanumerics.contains(scalar) {
                slug.unicodeScalars.append(scalar)
                previousWasDash = false
            } else if !previousWasDash && !slug.isEmpty {
                slug.append("-")
                previousWasDash = true
            }
        }
        while slug.hasSuffix("-") {
            slug.removeLast()
        }
        return slug.isEmpty ? "general-concept" : String(slug.prefix(64))
    }

    private static func unauthorizedResponse() -> HTTPResponse {
        .error(
            .unauthorized,
            code: "unauthorized",
            message: "Valid 'Authorization: Bearer <token>' header is required.",
            extraHeaders: ["WWW-Authenticate": "Bearer"]
        )
    }

    private func methodNotAllowed(_ route: RoutePattern, request: HTTPRequest) -> HTTPResponse {
        .error(
            .methodNotAllowed,
            code: "method_not_allowed",
            message: "Method '\(request.method)' is not allowed for '\(request.path)'.",
            extraHeaders: ["Allow": route.allowedMethods.joined(separator: ", ")]
        )
    }
}

// MARK: - Internal Route Matcher & Client Error

private enum RouterClientError: Error {
    case badRequest(code: String, message: String)
    case notFound(code: String, message: String)

    func toResponse() -> HTTPResponse {
        switch self {
        case .badRequest(let code, let message):
            return .error(.badRequest, code: code, message: message)
        case .notFound(let code, let message):
            return .error(.notFound, code: code, message: message)
        }
    }
}

private enum RoutePattern {
    case health
    case profile
    case concepts
    case reviewsDue
    case documents
    case documentsSearch
    case sessions
    case sessionTurns(sessionID: String)
    case turnGold(turnID: String)
    case exportGold

    var allowedMethods: [String] {
        switch self {
        case .health: ["GET"]
        case .profile: ["GET", "PATCH"]
        case .concepts: ["GET"]
        case .reviewsDue: ["GET"]
        case .documents: ["GET"]
        case .documentsSearch: ["POST"]
        case .sessions: ["GET", "POST"]
        case .sessionTurns: ["POST"]
        case .turnGold: ["POST"]
        case .exportGold: ["GET"]
        }
    }

    static func match(path: String) -> RoutePattern? {
        let segments = path.split(separator: "/", omittingEmptySubsequences: true).map(String.init)

        switch segments.count {
        case 1:
            if segments[0] == "health" {
                return .health
            }
            return nil

        case 2 where segments[0] == "api":
            switch segments[1] {
            case "profile": return .profile
            case "concepts": return .concepts
            case "documents": return .documents
            case "sessions": return .sessions
            default: return nil
            }

        case 3 where segments[0] == "api":
            switch (segments[1], segments[2]) {
            case ("reviews", "due"): return .reviewsDue
            case ("documents", "search"): return .documentsSearch
            case ("export", "gold"): return .exportGold
            default: return nil
            }

        case 4 where segments[0] == "api":
            if segments[1] == "sessions", segments[3] == "turns",
               let sessionID = decodePathComponent(segments[2])
            {
                return .sessionTurns(sessionID: sessionID)
            }
            if segments[1] == "turns", segments[3] == "gold",
               let turnID = decodePathComponent(segments[2])
            {
                return .turnGold(turnID: turnID)
            }
            return nil

        default:
            return nil
        }
    }

    private static func decodePathComponent(_ raw: String) -> String? {
        let decoded = (raw.removingPercentEncoding ?? raw)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        return decoded.isEmpty ? nil : decoded
    }
}
