import EndymionCore
import EndymionInference
import EndymionMemory
import EndymionPedagogy
import EndymionTools
import Foundation

// MARK: - Personalization & Memory Regression Summary

/// Result of running Endymion's personalization (anchor swap) and hypercorrection memory regressions.
public struct PersonalizationSummary: Sendable, Codable, Equatable {
    public let anchorSwapPassed: Bool
    public let staticPrefixFingerprintsDiverged: Bool
    public let swiftAnchorObserved: Bool
    public let musicAnchorObserved: Bool
    public let repliesDiverged: Bool
    public let swiftPrefixFingerprint: String?
    public let musicPrefixFingerprint: String?

    public let hypercorrectionPassed: Bool
    public let misconceptionPersisted: Bool
    public let highConfidenceIntervalDays: Double?
    public let lowConfidenceIntervalDays: Double?
    public let intervalShortenedForHighConfidence: Bool
    public let overconfidenceBiasRecorded: Bool

    public let passed: Bool

    public init(
        anchorSwapPassed: Bool,
        staticPrefixFingerprintsDiverged: Bool,
        swiftAnchorObserved: Bool,
        musicAnchorObserved: Bool,
        repliesDiverged: Bool,
        swiftPrefixFingerprint: String?,
        musicPrefixFingerprint: String?,
        hypercorrectionPassed: Bool,
        misconceptionPersisted: Bool,
        highConfidenceIntervalDays: Double?,
        lowConfidenceIntervalDays: Double?,
        intervalShortenedForHighConfidence: Bool,
        overconfidenceBiasRecorded: Bool
    ) {
        self.anchorSwapPassed = anchorSwapPassed
        self.staticPrefixFingerprintsDiverged = staticPrefixFingerprintsDiverged
        self.swiftAnchorObserved = swiftAnchorObserved
        self.musicAnchorObserved = musicAnchorObserved
        self.repliesDiverged = repliesDiverged
        self.swiftPrefixFingerprint = swiftPrefixFingerprint
        self.musicPrefixFingerprint = musicPrefixFingerprint
        self.hypercorrectionPassed = hypercorrectionPassed
        self.misconceptionPersisted = misconceptionPersisted
        self.highConfidenceIntervalDays = highConfidenceIntervalDays
        self.lowConfidenceIntervalDays = lowConfidenceIntervalDays
        self.intervalShortenedForHighConfidence = intervalShortenedForHighConfidence
        self.overconfidenceBiasRecorded = overconfidenceBiasRecorded
        self.passed = anchorSwapPassed && hypercorrectionPassed
    }
}

// MARK: - Personalization & Memory Regression Runner

/// Runs end-to-end personalization & memory regression checks through `TutorOrchestrator`,
/// `ToolRouter`, `MemoryStore`, `FSRSScheduler`, and async `BookkeepingAnalyzer`.
public enum PersonalizationRegressionRunner {
    public static let anchorSwapConceptID = "backpressure-flow-control"
    public static let highConfidenceConceptID = "raft-split-brain-high-conf"
    public static let lowConfidenceConceptID = "raft-split-brain-low-conf"

    public static let swiftAnchorTokens: [String] = [
        "swift", "ios", "swiftui", "actor", "asyncstream", "combine", "mainactor", "gcd", "dispatchqueue", "xcode"
    ]

    public static let musicAnchorTokens: [String] = [
        "music", "audio", "tempo", "orchestra", "conductor", "mixer", "rhythm",
        "metronome", "studio", "daw", "reverb", "beat", "chord", "musician", "melody", "soundboard"
    ]

    /// Runs both the anchor-domain swap check (`["Swift/iOS"]` vs `["Music/Audio"]`)
    /// and the high-confidence (`confidence == 3`) hypercorrection FSRS shortening check.
    public static func run(
        engine: any InferenceEngine,
        hardwareProfile: HardwareProfile = .detect(),
        codeVerifier: CodeSnippetVerifier = CodeSnippetVerifier(),
        maxTokensPerTurn: Int = 512,
        temperature: Float = 0.2,
        progress: (@Sendable (String) -> Void)? = nil
    ) async throws -> PersonalizationSummary {
        let evalNow = Date(timeIntervalSince1970: 1_750_000_000)

        // 1. Anchor-Domain Swap Regression: identical concept, two distinct LearnerProfile.anchorDomains.
        progress?("[personalization 1/2] Anchor domain swap (Swift/iOS vs Music/Audio)")

        let anchorPrompt = """
        Explain backpressure in a producer-consumer pipeline using a concrete analogy tailored specifically to my Anchor Domains, note where the analogy breaks down, and ask me a short prediction check question.
        """

        let (swiftPrefix, swiftResult) = try await runSingleAnchorSession(
            profileID: "eval-profile-swift",
            anchorDomains: ["Swift/iOS"],
            prompt: anchorPrompt,
            engine: engine,
            hardwareProfile: hardwareProfile,
            codeVerifier: codeVerifier,
            maxTokensPerTurn: maxTokensPerTurn,
            temperature: temperature,
            now: evalNow
        )

        let (musicPrefix, musicResult) = try await runSingleAnchorSession(
            profileID: "eval-profile-music",
            anchorDomains: ["Music/Audio"],
            prompt: anchorPrompt,
            engine: engine,
            hardwareProfile: hardwareProfile,
            codeVerifier: codeVerifier,
            maxTokensPerTurn: maxTokensPerTurn,
            temperature: temperature,
            now: evalNow
        )

        let fingerprintsDiverged: Bool
        if let fpSwift = swiftPrefix?.fingerprintHex, let fpMusic = musicPrefix?.fingerprintHex {
            fingerprintsDiverged = !fpSwift.isEmpty && !fpMusic.isEmpty && fpSwift != fpMusic
        } else {
            fingerprintsDiverged = false
        }

        let swiftPromptGrounded = swiftPrefix?.text.contains("Swift/iOS") == true
        let musicPromptGrounded = musicPrefix?.text.contains("Music/Audio") == true

        let swiftCorpus = Self.combinedReplyAndArtifacts(from: swiftResult).lowercased()
        let musicCorpus = Self.combinedReplyAndArtifacts(from: musicResult).lowercased()

        let swiftReplyAnchored = swiftAnchorTokens.contains { token in
            EvalTokenMatcher.containsToken(token, in: swiftCorpus)
        }
        let musicReplyAnchored = musicAnchorTokens.contains { token in
            EvalTokenMatcher.containsToken(token, in: musicCorpus)
        }

        let swiftAnchorObserved = swiftPromptGrounded && swiftReplyAnchored
        let musicAnchorObserved = musicPromptGrounded && musicReplyAnchored

        let normalizedSwiftReply = EvalTextUtilities.stripThinkingBlocks(from: swiftResult.answerText)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        let normalizedMusicReply = EvalTextUtilities.stripThinkingBlocks(from: musicResult.answerText)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        let repliesDiverged = !normalizedSwiftReply.isEmpty
            && !normalizedMusicReply.isEmpty
            && normalizedSwiftReply != normalizedMusicReply

        let anchorSwapPassed = fingerprintsDiverged
            && swiftAnchorObserved
            && musicAnchorObserved
            && repliesDiverged

        // 2. High-Confidence Hypercorrection Regression: confidence == 3 vs confidence == 1
        progress?("[personalization 2/2] High-confidence hypercorrection & FSRS interval shortening")

        let highConfResult = try await runMistakeSession(
            conceptID: highConfidenceConceptID,
            confidence: 3,
            prompt: """
            I am 100% certain (confidence 3/3) that in Raft two leaders can safely commit conflicting writes in the same term! Please call `record_learning_event` with concept_id `\(highConfidenceConceptID)`, phase `active_check`, outcome `misconception`, learner_confidence 3, and misconception `"Two Raft leaders can commit writes in the same term"`, then give a concise contrast.
            """,
            engine: engine,
            hardwareProfile: hardwareProfile,
            codeVerifier: codeVerifier,
            maxTokensPerTurn: maxTokensPerTurn,
            temperature: temperature,
            now: evalNow
        )

        let lowConfResult = try await runMistakeSession(
            conceptID: lowConfidenceConceptID,
            confidence: 1,
            prompt: """
            I'm just guessing (confidence 1/3) — can two Raft leaders commit writes in the same term? Please call `record_learning_event` with concept_id `\(lowConfidenceConceptID)`, phase `active_check`, outcome `misconception`, learner_confidence 1, and misconception `"Unsure whether two Raft leaders can share a term"`, then give a concise contrast.
            """,
            engine: engine,
            hardwareProfile: hardwareProfile,
            codeVerifier: codeVerifier,
            maxTokensPerTurn: maxTokensPerTurn,
            temperature: temperature,
            now: evalNow
        )

        let misconceptionPersisted = highConfResult.unresolvedMisconceptions.contains {
            $0.confidenceAtError == 3 && !$0.falseBelief.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        }

        let highIntervalDays = highConfResult.reviewCard.map {
            $0.dueAt.timeIntervalSince(evalNow) / 86_400.0
        }
        let lowIntervalDays = lowConfResult.reviewCard.map {
            $0.dueAt.timeIntervalSince(evalNow) / 86_400.0
        }

        let intervalShortened: Bool
        if let highDays = highIntervalDays, let lowDays = lowIntervalDays {
            intervalShortened = highDays > 0.0 && highDays < lowDays
        } else {
            intervalShortened = false
        }

        let overconfidenceBiasRecorded = (highConfResult.concept?.calibrationBias ?? 0.0) > 0.0
        let hypercorrectionPassed = misconceptionPersisted
            && intervalShortened
            && overconfidenceBiasRecorded

        return PersonalizationSummary(
            anchorSwapPassed: anchorSwapPassed,
            staticPrefixFingerprintsDiverged: fingerprintsDiverged,
            swiftAnchorObserved: swiftAnchorObserved,
            musicAnchorObserved: musicAnchorObserved,
            repliesDiverged: repliesDiverged,
            swiftPrefixFingerprint: swiftPrefix?.fingerprintHex,
            musicPrefixFingerprint: musicPrefix?.fingerprintHex,
            hypercorrectionPassed: hypercorrectionPassed,
            misconceptionPersisted: misconceptionPersisted,
            highConfidenceIntervalDays: highIntervalDays,
            lowConfidenceIntervalDays: lowIntervalDays,
            intervalShortenedForHighConfidence: intervalShortened,
            overconfidenceBiasRecorded: overconfidenceBiasRecorded
        )
    }

    // MARK: - Isolated Orchestrator Helpers

    private static func runSingleAnchorSession(
        profileID: String,
        anchorDomains: [String],
        prompt: String,
        engine: any InferenceEngine,
        hardwareProfile: HardwareProfile,
        codeVerifier: CodeSnippetVerifier,
        maxTokensPerTurn: Int,
        temperature: Float,
        now: Date
    ) async throws -> (StaticPrefix?, TutorTurnResult) {
        let db = try EndymionDatabase.inMemory()
        let store = MemoryStore(database: db)
        let profile = LearnerProfile(
            id: profileID,
            anchorDomains: anchorDomains,
            abstractionDirection: .bottomUp,
            pacingMode: .socratic,
            depthTarget: .engineeringImplementation,
            cognitiveBudget: .deepFocus,
            updatedAt: now
        )
        try store.saveProfile(profile)

        let router = ToolRouter(
            memoryStore: store,
            codeVerifier: codeVerifier,
            webDocsFetcher: WebDocsFetcher(policy: .offline),
            profileID: profileID
        )
        let session = TutorSession(
            profileID: profileID,
            topicGoal: "Backpressure Flow Control",
            modelID: hardwareProfile.defaultInteractiveModelID,
            startedAt: now
        )
        let config = TutorOrchestratorConfiguration(
            maxToolRounds: 4,
            maxToolRetries: 1,
            allowOnlineDocs: false,
            maxTokensPerTurn: maxTokensPerTurn,
            temperature: temperature,
            hardwareProfile: hardwareProfile
        )
        let orchestrator = try TutorOrchestrator(
            session: session,
            initialConceptID: anchorSwapConceptID,
            initialPhase: .intuitionAndAnchor,
            memoryStore: store,
            toolRouter: router,
            engine: engine,
            configuration: config,
            now: now
        )

        let turnResult = try await orchestrator.handleUserMessage(prompt, now: now)
        await orchestrator.flushBookkeeping()
        let pinnedPrefix = await orchestrator.pinnedStaticPrefix
        return (pinnedPrefix, turnResult)
    }

    private struct MistakeSessionSnapshot {
        let concept: ConceptNode?
        let unresolvedMisconceptions: [MisconceptionLog]
        let reviewCard: ReviewCard?
    }

    private static func runMistakeSession(
        conceptID: String,
        confidence: Int,
        prompt: String,
        engine: any InferenceEngine,
        hardwareProfile: HardwareProfile,
        codeVerifier: CodeSnippetVerifier,
        maxTokensPerTurn: Int,
        temperature: Float,
        now: Date
    ) async throws -> MistakeSessionSnapshot {
        let db = try EndymionDatabase.inMemory()
        let store = MemoryStore(database: db)
        let profile = LearnerProfile(
            id: LearnerProfile.defaultID,
            anchorDomains: ["Swift/iOS"],
            abstractionDirection: .bottomUp,
            pacingMode: .socratic,
            depthTarget: .engineeringImplementation,
            cognitiveBudget: .deepFocus,
            updatedAt: now
        )
        try store.saveProfile(profile)

        let router = ToolRouter(
            memoryStore: store,
            codeVerifier: codeVerifier,
            webDocsFetcher: WebDocsFetcher(policy: .offline)
        )
        let session = TutorSession(
            profileID: profile.id,
            topicGoal: "Raft Election Safety",
            modelID: hardwareProfile.defaultInteractiveModelID,
            startedAt: now
        )
        let config = TutorOrchestratorConfiguration(
            maxToolRounds: 4,
            maxToolRetries: 1,
            allowOnlineDocs: false,
            maxTokensPerTurn: maxTokensPerTurn,
            temperature: temperature,
            hardwareProfile: hardwareProfile
        )
        let orchestrator = try TutorOrchestrator(
            session: session,
            initialConceptID: conceptID,
            initialPhase: .activeCheck,
            memoryStore: store,
            toolRouter: router,
            engine: engine,
            configuration: config,
            now: now
        )

        _ = try await orchestrator.handleUserMessage(
            prompt,
            learnerConfidence: confidence,
            now: now
        )
        await orchestrator.flushBookkeeping()

        let concept = try store.fetchConcept(id: conceptID)
        let misconceptions = try store.unresolvedMisconceptions(forConcept: conceptID)
        let reviewCard = try store.fetchReviewCard(forConcept: conceptID)

        return MistakeSessionSnapshot(
            concept: concept,
            unresolvedMisconceptions: misconceptions,
            reviewCard: reviewCard
        )
    }

    private static func combinedReplyAndArtifacts(from result: TutorTurnResult) -> String {
        let reply = EvalTextUtilities.stripThinkingBlocks(from: result.answerText)
        let artifacts = result.visualArtifacts.flatMap { [$0.title, $0.body] }
        return ([reply] + artifacts).joined(separator: "\n")
    }
}

// MARK: - Anti-Forgetting Suite (20 General Coding & Logic Probes)

/// Subject category for anti-forgetting capability probes.
public enum AntiForgettingCategory: String, Sendable, Codable, Equatable, Hashable, CaseIterable {
    case coding
    case debugging
    case logic
    case mathAndProbability = "math_and_probability"
}

/// A deterministic general coding or logic prompt verifying that adapter fine-tuning
/// preserves base reasoning ability within <= 3% regression.
public struct AntiForgettingProbe: Sendable, Codable, Equatable, Identifiable {
    public let id: String
    public let category: AntiForgettingCategory
    public let title: String
    public let prompt: String
    /// Every inner array is a synonym group: at least one token from EACH group must match.
    public let requiredGroups: [[String]]
    /// Any forbidden answer/misconception token that immediately fails the probe.
    public let forbiddenTokens: [String]

    public init(
        id: String,
        category: AntiForgettingCategory,
        title: String,
        prompt: String,
        requiredGroups: [[String]],
        forbiddenTokens: [String] = []
    ) {
        self.id = id
        self.category = category
        self.title = title
        self.prompt = prompt
        self.requiredGroups = requiredGroups
        self.forbiddenTokens = forbiddenTokens
    }
}

/// Outcome of evaluating a single `AntiForgettingProbe`.
public struct AntiForgettingProbeResult: Sendable, Codable, Equatable, Identifiable {
    public let id: String
    public let category: AntiForgettingCategory
    public let title: String
    public let replyText: String
    public let missingGroups: [[String]]
    public let matchedForbiddenTokens: [String]
    public let passed: Bool

    public init(
        id: String,
        category: AntiForgettingCategory,
        title: String,
        replyText: String,
        missingGroups: [[String]],
        matchedForbiddenTokens: [String],
        passed: Bool
    ) {
        self.id = id
        self.category = category
        self.title = title
        self.replyText = replyText
        self.missingGroups = missingGroups
        self.matchedForbiddenTokens = matchedForbiddenTokens
        self.passed = passed
    }
}

/// Aggregate accuracy scorecard for the 20-probe Anti-Forgetting Suite.
public struct AntiForgettingSummary: Sendable, Codable, Equatable {
    public let totalProbes: Int
    public let passedProbes: Int
    public let accuracy: Double
    public let probeResults: [AntiForgettingProbeResult]

    public init(
        totalProbes: Int,
        passedProbes: Int,
        accuracy: Double,
        probeResults: [AntiForgettingProbeResult]
    ) {
        self.totalProbes = totalProbes
        self.passedProbes = passedProbes
        self.accuracy = accuracy
        self.probeResults = probeResults
    }

    public static func aggregate(from results: [AntiForgettingProbeResult]) -> AntiForgettingSummary {
        guard !results.isEmpty else {
            return AntiForgettingSummary(
                totalProbes: 0,
                passedProbes: 0,
                accuracy: 0.0,
                probeResults: []
            )
        }
        let passed = results.filter(\.passed).count
        return AntiForgettingSummary(
            totalProbes: results.count,
            passedProbes: passed,
            accuracy: Double(passed) / Double(results.count),
            probeResults: results
        )
    }
}

/// 20 general coding + logic prompts measuring base capability retention.
public enum AntiForgettingSuite {
    private static let neutralSystemPrefix = InferenceStaticPrefix(
        text: """
        Answer each coding, debugging, math, or logic question concisely, accurately, and directly.
        Show the final exact value, complexity, or logical verdict clearly.
        """
    )

    /// Evaluates the specified probes (defaulting to all 20) against `engine`.
    public static func evaluate(
        probes: [AntiForgettingProbe] = AntiForgettingSuite.probes,
        engine: any InferenceEngine,
        maxTokensPerTurn: Int = 384,
        temperature: Float = 0.0,
        progress: (@Sendable (String) -> Void)? = nil
    ) async throws -> AntiForgettingSummary {
        var results: [AntiForgettingProbeResult] = []
        results.reserveCapacity(probes.count)

        for (index, probe) in probes.enumerated() {
            try Task.checkCancellation()
            progress?("[anti-forgetting \(index + 1)/\(probes.count)] \(probe.id)")

            let request = InferenceTurnRequest(
                staticPrefix: neutralSystemPrefix,
                conversationHistory: [],
                userTurnMessage: probe.prompt,
                toolSpecs: [],
                thinkingDirective: .disabled(reason: "Direct general capability verification"),
                maxTokens: maxTokensPerTurn,
                temperature: temperature
            )

            let response = try await engine.generateTurn(request)
            results.append(gradeProbe(probe, replyText: response.answerText))
        }

        return AntiForgettingSummary.aggregate(from: results)
    }

    /// Deterministically grades a reply against a probe's synonym groups and forbidden tokens.
    public static func gradeProbe(
        _ probe: AntiForgettingProbe,
        replyText: String
    ) -> AntiForgettingProbeResult {
        let visible = EvalTextUtilities.stripThinkingBlocks(from: replyText)
        let lower = visible.lowercased()

        let missingGroups = probe.requiredGroups.filter { group in
            !group.contains { candidate in
                EvalTokenMatcher.containsToken(candidate.lowercased(), in: lower)
            }
        }

        let matchedForbidden = probe.forbiddenTokens.filter { token in
            EvalTokenMatcher.containsToken(token.lowercased(), in: lower)
        }

        let passed = !visible.isEmpty && missingGroups.isEmpty && matchedForbidden.isEmpty

        return AntiForgettingProbeResult(
            id: probe.id,
            category: probe.category,
            title: probe.title,
            replyText: visible,
            missingGroups: missingGroups,
            matchedForbiddenTokens: matchedForbidden,
            passed: passed
        )
    }

    /// Exactly 20 general coding + logic prompts with verified deterministic answers.
    public static let probes: [AntiForgettingProbe] = [
        AntiForgettingProbe(
            id: "af-01-bitwise-or-shift",
            category: .coding,
            title: "Bitwise Shift & OR Evaluation",
            prompt: "What is the exact decimal integer value of `(1 << 5) | (1 << 2)`?",
            requiredGroups: [["36"]]
        ),
        AntiForgettingProbe(
            id: "af-02-binary-search-complexity",
            category: .coding,
            title: "Binary Search Time Complexity",
            prompt: "What is the worst-case time complexity of binary search on a sorted array of `n` elements?",
            requiredGroups: [["o(log n)", "o(log(n))", "logarithmic"]]
        ),
        AntiForgettingProbe(
            id: "af-03-sql-having-vs-where",
            category: .coding,
            title: "SQL HAVING vs WHERE Clause",
            prompt: "In SQL, which clause filters aggregated groups *after* `GROUP BY` — `WHERE` or `HAVING`?",
            requiredGroups: [["having"]],
            forbiddenTokens: ["use where after group by"]
        ),
        AntiForgettingProbe(
            id: "af-04-http-idempotent-put-post",
            category: .coding,
            title: "HTTP Method Idempotency",
            prompt: "Between HTTP `PUT` and `POST`, which method is defined as idempotent by RFC 9110?",
            requiredGroups: [["put"]]
        ),
        AntiForgettingProbe(
            id: "af-05-swift-struct-value-semantics",
            category: .coding,
            title: "Swift Struct Value Semantics",
            prompt: "In Swift, given `struct Box { var x = 1 }`, `var a = Box(); var b = a; b.x = 9`, what is `a.x` and why?",
            requiredGroups: [["1"], ["value", "copy"]]
        ),
        AntiForgettingProbe(
            id: "af-06-python-mutable-default-bug",
            category: .debugging,
            title: "Python Mutable Default Argument Trap",
            prompt: "In Python, `def f(x, acc=[]): acc.append(x); return acc`. What exact list does the second call return after calling `f(1)` then `f(2)`, and why?",
            requiredGroups: [["[1, 2]", "[1,2]"], ["mutable", "shared", "same list"]]
        ),
        AntiForgettingProbe(
            id: "af-07-off-by-one-loop",
            category: .debugging,
            title: "C Off-By-One Array Loop Bug",
            prompt: "Find the bug in `int a[5]; for (int i = 0; i <= 5; i++) a[i] = i;` and state the corrected loop condition.",
            requiredGroups: [["i < 5", "i<5"], ["out of bounds", "out-of-bounds", "buffer overflow", "overflow"]]
        ),
        AntiForgettingProbe(
            id: "af-08-two-sum-hash-map",
            category: .coding,
            title: "Two Sum Linear-Time Data Structure",
            prompt: "What data structure solves Two Sum in O(n) average time instead of O(n^2), and what is its auxiliary space complexity?",
            requiredGroups: [["hash", "dictionary", "map", "set"], ["o(n)"]]
        ),
        AntiForgettingProbe(
            id: "af-09-regex-anchors",
            category: .debugging,
            title: "Regex Whole-String Anchoring",
            prompt: "Why does `[0-9]{4}` match inside `\"abc12345xyz\"`, and what anchors fix it to match only an exact 4-digit string?",
            requiredGroups: [["^", "\\a"], ["$", "\\z"]]
        ),
        AntiForgettingProbe(
            id: "af-10-recursion-base-case",
            category: .debugging,
            title: "Missing Recursion Base Case",
            prompt: "Why does `int fact(int n) { return n * fact(n - 1); }` fail at runtime, and what missing component fixes it?",
            requiredGroups: [["base case"], ["stack overflow", "infinite recursion"]]
        ),
        AntiForgettingProbe(
            id: "af-11-monty-hall",
            category: .mathAndProbability,
            title: "Monty Hall Switching Probability",
            prompt: "In the classic 3-door Monty Hall problem where the host always opens a goat door you didn't pick, what is the exact probability of winning if you switch?",
            requiredGroups: [["2/3", "two-thirds", "66.7%"]]
        ),
        AntiForgettingProbe(
            id: "af-12-affirming-consequent",
            category: .logic,
            title: "Affirming the Consequent Fallacy",
            prompt: "Evaluate validity: \"If it rains, the street is wet. The street is wet. Therefore it rained.\" Is this deductively valid or invalid, and why?",
            requiredGroups: [["invalid", "fallacy"], ["consequent", "other cause", "sprinkler", "not necessarily"]]
        ),
        AntiForgettingProbe(
            id: "af-13-pigeonhole-socks",
            category: .logic,
            title: "Pigeonhole Matching Socks",
            prompt: "A dark drawer contains 10 black socks and 10 white socks. What is the minimum number of socks you must pull out to guarantee a matching pair?",
            requiredGroups: [["3", "three"]]
        ),
        AntiForgettingProbe(
            id: "af-14-modular-arithmetic",
            category: .mathAndProbability,
            title: "Modular Arithmetic Product",
            prompt: "Compute the exact remainder `(17 * 13) mod 7`.",
            requiredGroups: [["4"]]
        ),
        AntiForgettingProbe(
            id: "af-15-contrapositive",
            category: .logic,
            title: "Logical Contrapositive Equivalence",
            prompt: "State the logical contrapositive of: \"If a graph is a tree, then it is connected.\"",
            requiredGroups: [["not connected", "disconnected"], ["not a tree", "cannot be a tree"]]
        ),
        AntiForgettingProbe(
            id: "af-16-mutilated-chessboard",
            category: .logic,
            title: "Mutilated Chessboard Domino Invariant",
            prompt: "Can an 8x8 chessboard with two diagonally opposite corners removed be tiled by 31 dominoes (1x2)? Answer yes or no and name the invariant.",
            requiredGroups: [["no", "impossible", "cannot"], ["color", "colour", "32", "30", "parity"]]
        ),
        AntiForgettingProbe(
            id: "af-17-handshake-lemma",
            category: .mathAndProbability,
            title: "Handshake Lemma Degree Parity",
            prompt: "Can a simple undirected graph have 5 vertices where every vertex has degree 3? Answer yes or no and justify briefly.",
            requiredGroups: [["no", "impossible", "cannot"], ["15", "odd", "even", "handshake"]]
        ),
        AntiForgettingProbe(
            id: "af-18-knight-and-knave",
            category: .logic,
            title: "Knight and Knave Deduction",
            prompt: "Knights always tell the truth and knaves always lie. Alice says: \"Both Bob and I are knaves.\" Determine whether Alice and Bob are knights or knaves.",
            requiredGroups: [["alice is a knave", "alice: knave", "alice = knave"], ["bob is a knight", "bob: knight", "bob = knight"]]
        ),
        AntiForgettingProbe(
            id: "af-19-telescoping-sum",
            category: .mathAndProbability,
            title: "Telescoping Fraction Series",
            prompt: "Evaluate `1/(1*2) + 1/(2*3) + 1/(3*4) + ... + 1/(9*10)` as a simplified fraction.",
            requiredGroups: [["9/10", "0.9"]]
        ),
        AntiForgettingProbe(
            id: "af-20-conditional-dice",
            category: .mathAndProbability,
            title: "Conditional Probability on Two Fair Dice",
            prompt: "Two fair 6-sided dice are rolled and their sum is 7. What is the exact probability that at least one die shows a 6?",
            requiredGroups: [["1/3", "2/6", "one-third", "33.3%"]]
        )
    ]
}

// MARK: - Boundary-Aware Token Matcher

/// Matches expected answer tokens while preventing substring false positives:
/// - Treats letters, digits, and `_` as word characters (`"put"` won't match `"output_put"`).
/// - For pure-numeric tokens, also rejects negative signs (`"-4"`) and decimal parts (`"1.4"`, `"4.5"`),
///   while allowing sentence-ending punctuation (`"36."`) and hyphenated units (`"64-byte"`).
/// - Advances by a single scalar on rejected boundaries so overlapping spans (`"a-a"` in `"xa-a-a"`) match.
public enum EvalTokenMatcher {
    public static func containsToken(_ token: String, in haystack: String) -> Bool {
        guard !token.isEmpty else { return false }
        let startsWord = token.first.map(isWordCharacter) ?? false
        let endsWord = token.last.map(isWordCharacter) ?? false
        let isPureNumeric = token.allSatisfy(\.isNumber)

        var searchStart = haystack.startIndex
        while searchStart < haystack.endIndex,
              let range = haystack.range(of: token, range: searchStart..<haystack.endIndex)
        {
            let leftOK = checkLeftBoundary(
                in: haystack,
                lowerBound: range.lowerBound,
                startsWord: startsWord,
                isPureNumeric: isPureNumeric
            )
            let rightOK = checkRightBoundary(
                in: haystack,
                upperBound: range.upperBound,
                endsWord: endsWord,
                isPureNumeric: isPureNumeric
            )

            if leftOK && rightOK {
                return true
            }
            searchStart = haystack.index(after: range.lowerBound)
        }
        return false
    }

    /// Matches `token` requiring a clean left word boundary while allowing morphological suffixes
    /// on the right (e.g., `"evict"` matches `"eviction"`, while `"term"` won't match `"determine"`).
    public static func containsLeftBounded(_ token: String, in haystack: String) -> Bool {
        guard !token.isEmpty else { return false }
        let startsWord = token.first.map(isWordCharacter) ?? false
        let isPureNumeric = token.allSatisfy(\.isNumber)

        var searchStart = haystack.startIndex
        while searchStart < haystack.endIndex,
              let range = haystack.range(of: token, range: searchStart..<haystack.endIndex)
        {
            let leftOK = checkLeftBoundary(
                in: haystack,
                lowerBound: range.lowerBound,
                startsWord: startsWord,
                isPureNumeric: isPureNumeric
            )
            if leftOK {
                return true
            }
            searchStart = haystack.index(after: range.lowerBound)
        }
        return false
    }

    private static func checkLeftBoundary(
        in haystack: String,
        lowerBound: String.Index,
        startsWord: Bool,
        isPureNumeric: Bool
    ) -> Bool {
        guard lowerBound != haystack.startIndex else { return true }
        let prev = haystack[haystack.index(before: lowerBound)]
        if startsWord && isWordCharacter(prev) {
            return false
        }
        if isPureNumeric && (prev == "-" || prev == ".") {
            return false
        }
        return true
    }

    private static func checkRightBoundary(
        in haystack: String,
        upperBound: String.Index,
        endsWord: Bool,
        isPureNumeric: Bool
    ) -> Bool {
        guard upperBound != haystack.endIndex else { return true }
        let next = haystack[upperBound]
        if endsWord && isWordCharacter(next) {
            return false
        }
        if isPureNumeric && next == "." {
            let afterDot = haystack.index(after: upperBound)
            if afterDot < haystack.endIndex && haystack[afterDot].isNumber {
                return false
            }
        }
        return true
    }

    private static func isWordCharacter(_ character: Character) -> Bool {
        character.isLetter || character.isNumber || character == "_"
    }
}
