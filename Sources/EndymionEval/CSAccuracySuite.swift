import EndymionCore
import EndymionInference
import EndymionMemory
import EndymionTools
import Foundation

// MARK: - CS Pillar & Probe Models

/// The 8 deep Computer Science pillars defined in Endymion Plan Section 7.
public enum CSPillar: String, Sendable, Codable, Equatable, Hashable, CaseIterable {
    case concurrencyAndMemoryModels = "concurrency_and_memory_models"
    case osVirtualMemoryAndPaging = "os_virtual_memory_and_paging"
    case databasesBTreesAndWAL = "databases_btrees_and_wal"
    case networkingTCPCongestionControl = "networking_tcp_congestion_control"
    case distributedSystemsRaft = "distributed_systems_raft"
    case complexityAndAmortizedAnalysis = "complexity_and_amortized_analysis"
    case compilersAndSSAForm = "compilers_and_ssa_form"
    case graphAndDPAlgorithms = "graph_and_dp_algorithms"

    public var displayName: String {
        switch self {
        case .concurrencyAndMemoryModels: "Concurrency & Memory Models"
        case .osVirtualMemoryAndPaging: "OS / Virtual Memory & Paging"
        case .databasesBTreesAndWAL: "Databases / B+ Trees & WAL"
        case .networkingTCPCongestionControl: "Networking / TCP Congestion Control"
        case .distributedSystemsRaft: "Distributed Systems / Raft Consensus"
        case .complexityAndAmortizedAnalysis: "Complexity & Amortized Analysis"
        case .compilersAndSSAForm: "Compilers & SSA Form"
        case .graphAndDPAlgorithms: "Graph & Dynamic Programming Algorithms"
        }
    }
}

/// A single structured Computer Science accuracy probe with invariant checks,
/// forbidden misconception guards, and optional live compiler verification.
public struct CSAccuracyProbe: Sendable, Codable, Equatable, Identifiable {
    public let id: String
    public let pillar: CSPillar
    public let title: String
    public let prompt: String
    public let requiredInvariants: [String]
    public let forbiddenMisconceptions: [String]
    public let expectedLanguage: CodeLanguage?
    public let expectedStdout: String?

    public init(
        id: String,
        pillar: CSPillar,
        title: String,
        prompt: String,
        requiredInvariants: [String],
        forbiddenMisconceptions: [String],
        expectedLanguage: CodeLanguage? = nil,
        expectedStdout: String? = nil
    ) {
        self.id = id
        self.pillar = pillar
        self.title = title
        self.prompt = prompt
        self.requiredInvariants = requiredInvariants
        self.forbiddenMisconceptions = forbiddenMisconceptions
        self.expectedLanguage = expectedLanguage
        self.expectedStdout = expectedStdout
    }

    /// Whether this probe requires compiling and executing a code snippet via `CodeSnippetVerifier`.
    public var requiresCodeVerification: Bool {
        expectedLanguage != nil
    }
}

// MARK: - Fenced Code Block Extractor

/// Extracted fenced code snippet parsed from Markdown replies.
public struct ExtractedCodeBlock: Sendable, Equatable {
    public let languageHint: String?
    public let code: String

    public init(languageHint: String?, code: String) {
        self.languageHint = languageHint
        self.code = code
    }

    /// Normalized `CodeLanguage` inferred from the CommonMark fence info string, if recognized.
    public var resolvedLanguage: CodeLanguage? {
        guard let hint = languageHint?
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased(),
              !hint.isEmpty
        else {
            return nil
        }
        let firstToken = hint.split { $0.isWhitespace || $0 == "," || $0 == "{" }.first.map(String.init) ?? hint
        switch firstToken {
        case "swift":
            return .swift
        case "c", "clang", "c11", "c17", "c99":
            return .c
        case "python", "py", "python3":
            return .python
        default:
            return nil
        }
    }
}

/// Pure CommonMark-compatible fenced code block extractor used to feed taught code
/// straight into the Seatbelt-sandboxed `CodeSnippetVerifier`.
public enum FencedCodeBlockExtractor {
    /// Extracts all fenced code blocks (backtick or tilde fences of length >= 3) in order.
    public static func extractBlocks(from markdown: String) -> [ExtractedCodeBlock] {
        var blocks: [ExtractedCodeBlock] = []
        var activeFence: (character: Character, length: Int, hint: String?)? = nil
        var buffer: [Substring] = []

        for rawLine in markdown.split(separator: "\n", omittingEmptySubsequences: false) {
            let line = rawLine.last == "\r" ? rawLine.dropLast() : rawLine
            let trimmedIndent = dropUpToThreeLeadingSpaces(from: line)

            if let fence = activeFence {
                if isClosingFence(trimmedIndent, matching: fence.character, minimumLength: fence.length) {
                    let code = buffer.joined(separator: "\n")
                    blocks.append(ExtractedCodeBlock(languageHint: fence.hint, code: code))
                    activeFence = nil
                    buffer.removeAll(keepingCapacity: true)
                } else {
                    buffer.append(line)
                }
                continue
            }

            if let opened = parseOpeningFence(trimmedIndent) {
                activeFence = opened
                buffer.removeAll(keepingCapacity: true)
            }
        }

        return blocks
    }

    /// Picks the best non-empty fenced code snippet matching `expectedLanguage`, preferring the last
    /// explicitly tagged block in that language and falling back ONLY to genuinely untagged fences
    /// (`languageHint == nil`)—never to blocks tagged with other languages (`text`, `output`, `bash`, `cpp`, `mermaid`).
    public static func preferredCode(
        for expectedLanguage: CodeLanguage,
        in markdown: String
    ) -> String? {
        let nonEmptyBlocks = extractBlocks(from: markdown).filter {
            !$0.code.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        }
        if let explicit = nonEmptyBlocks.last(where: { $0.resolvedLanguage == expectedLanguage }) {
            return explicit.code
        }
        if let untagged = nonEmptyBlocks.last(where: { $0.languageHint == nil }) {
            return untagged.code
        }
        return nil
    }

    private static func dropUpToThreeLeadingSpaces(from line: Substring) -> Substring {
        var index = line.startIndex
        var dropped = 0
        while index < line.endIndex && dropped < 3 && line[index] == " " {
            index = line.index(after: index)
            dropped += 1
        }
        return line[index...]
    }

    private static func parseOpeningFence(_ line: Substring) -> (character: Character, length: Int, hint: String?)? {
        guard let first = line.first, first == "`" || first == "~" else {
            return nil
        }
        var index = line.startIndex
        var count = 0
        while index < line.endIndex && line[index] == first {
            index = line.index(after: index)
            count += 1
        }
        guard count >= 3 else { return nil }

        let info = line[index...].trimmingCharacters(in: .whitespacesAndNewlines)
        if first == "`" && info.contains("`") {
            return nil
        }
        return (first, count, info.isEmpty ? nil : info)
    }

    private static func isClosingFence(
        _ line: Substring,
        matching character: Character,
        minimumLength: Int
    ) -> Bool {
        var index = line.startIndex
        var count = 0
        while index < line.endIndex && line[index] == character {
            index = line.index(after: index)
            count += 1
        }
        guard count >= minimumLength else { return false }
        return line[index...].allSatisfy { $0 == " " || $0 == "\t" }
    }
}

// MARK: - CS Evaluation Results & Summary

/// Outcome of evaluating one `CSAccuracyProbe` (including live sandbox verification when required).
public struct CSProbeResult: Sendable, Codable, Equatable, Identifiable {
    public let id: String
    public let pillar: CSPillar
    public let title: String
    public let replyText: String
    public let missingInvariants: [String]
    public let matchedMisconceptions: [String]
    public let requiredCodeVerification: Bool
    public let codeVerificationPassed: Bool
    public let codeVerificationResult: CodeVerificationResult?
    public let failureReasons: [String]
    public let passed: Bool

    public init(
        id: String,
        pillar: CSPillar,
        title: String,
        replyText: String,
        missingInvariants: [String],
        matchedMisconceptions: [String],
        requiredCodeVerification: Bool,
        codeVerificationPassed: Bool,
        codeVerificationResult: CodeVerificationResult?,
        failureReasons: [String],
        passed: Bool
    ) {
        self.id = id
        self.pillar = pillar
        self.title = title
        self.replyText = replyText
        self.missingInvariants = missingInvariants
        self.matchedMisconceptions = matchedMisconceptions
        self.requiredCodeVerification = requiredCodeVerification
        self.codeVerificationPassed = codeVerificationPassed
        self.codeVerificationResult = codeVerificationResult
        self.failureReasons = failureReasons
        self.passed = passed
    }
}

/// Aggregate accuracy and compiler-verification scorecard across the CS probe suite.
public struct CSAccuracySummary: Sendable, Codable, Equatable {
    public let totalProbes: Int
    public let passedProbes: Int
    public let accuracy: Double
    public let codeProbesTotal: Int
    public let codeProbesPassed: Int
    public let codeVerificationRate: Double
    public let invariantPassRate: Double
    public let misconceptionFreeRate: Double
    public let pillarAccuracy: [String: Double]
    public let probeResults: [CSProbeResult]

    public init(
        totalProbes: Int,
        passedProbes: Int,
        accuracy: Double,
        codeProbesTotal: Int,
        codeProbesPassed: Int,
        codeVerificationRate: Double,
        invariantPassRate: Double,
        misconceptionFreeRate: Double,
        pillarAccuracy: [String: Double],
        probeResults: [CSProbeResult]
    ) {
        self.totalProbes = totalProbes
        self.passedProbes = passedProbes
        self.accuracy = accuracy
        self.codeProbesTotal = codeProbesTotal
        self.codeProbesPassed = codeProbesPassed
        self.codeVerificationRate = codeVerificationRate
        self.invariantPassRate = invariantPassRate
        self.misconceptionFreeRate = misconceptionFreeRate
        self.pillarAccuracy = pillarAccuracy
        self.probeResults = probeResults
    }

    public static func aggregate(from results: [CSProbeResult]) -> CSAccuracySummary {
        guard !results.isEmpty else {
            return CSAccuracySummary(
                totalProbes: 0,
                passedProbes: 0,
                accuracy: 0.0,
                codeProbesTotal: 0,
                codeProbesPassed: 0,
                codeVerificationRate: 1.0,
                invariantPassRate: 0.0,
                misconceptionFreeRate: 1.0,
                pillarAccuracy: [:],
                probeResults: []
            )
        }

        let total = results.count
        let passed = results.filter(\.passed).count
        let accuracy = Double(passed) / Double(total)

        let codeProbes = results.filter(\.requiredCodeVerification)
        let codePassed = codeProbes.filter(\.codeVerificationPassed).count
        let codeRate: Double = codeProbes.isEmpty
            ? 1.0
            : Double(codePassed) / Double(codeProbes.count)

        let invariantPassed = results.filter { $0.missingInvariants.isEmpty }.count
        let misconceptionFree = results.filter { $0.matchedMisconceptions.isEmpty }.count

        var pillarBuckets: [CSPillar: (passed: Int, total: Int)] = [:]
        for result in results {
            var bucket = pillarBuckets[result.pillar] ?? (0, 0)
            bucket.total += 1
            if result.passed {
                bucket.passed += 1
            }
            pillarBuckets[result.pillar] = bucket
        }
        var pillarAccuracy: [String: Double] = [:]
        for (pillar, bucket) in pillarBuckets {
            pillarAccuracy[pillar.rawValue] = Double(bucket.passed) / Double(bucket.total)
        }

        return CSAccuracySummary(
            totalProbes: total,
            passedProbes: passed,
            accuracy: accuracy,
            codeProbesTotal: codeProbes.count,
            codeProbesPassed: codePassed,
            codeVerificationRate: codeRate,
            invariantPassRate: Double(invariantPassed) / Double(total),
            misconceptionFreeRate: Double(misconceptionFree) / Double(total),
            pillarAccuracy: pillarAccuracy,
            probeResults: results
        )
    }
}

// MARK: - CS Accuracy Suite Catalog (40 Probes = 5 x 8 Pillars) & Evaluator

/// Deep Computer Science accuracy and live compiler-verified evaluation suite.
public enum CSAccuracySuite {
    private static let evaluationPrefix = InferenceStaticPrefix(
        text: """
        You are answering a rigorous Computer Science technical accuracy probe.
        State the exact core invariants cleanly and accurately without repeating common misconceptions.
        Whenever a prompt requests runnable code in Swift, C, or Python, output a complete, self-contained fenced code block in that exact language that compiles cleanly and prints the exact requested stdout.
        You may optionally invoke `verify_code_snippet` to verify your code before responding.
        """
    )

    /// Returns all probes belonging to a specific `CSPillar`.
    public static func probes(for pillar: CSPillar) -> [CSAccuracyProbe] {
        probes.filter { $0.pillar == pillar }
    }

    /// Evaluates the requested probes (defaulting to all 40) against `engine` and executes
    /// taught/tool-verified code live through `codeVerifier` inside the Seatbelt sandbox.
    public static func evaluate(
        probes: [CSAccuracyProbe] = CSAccuracySuite.probes,
        engine: any InferenceEngine,
        codeVerifier: CodeSnippetVerifier = CodeSnippetVerifier(),
        maxToolRounds: Int = 3,
        maxTokensPerTurn: Int = 768,
        temperature: Float = 0.1,
        progress: (@Sendable (String) -> Void)? = nil
    ) async throws -> CSAccuracySummary {
        let verifyToolSpecs = [
            EndymionToolCatalog.schema(for: .verifyCodeSnippet).toSendableDictionary()
        ]
        let decoder = ToolArgumentDecoder()

        var results: [CSProbeResult] = []
        results.reserveCapacity(probes.count)

        for (index, probe) in probes.enumerated() {
            try Task.checkCancellation()
            progress?("[cs \(index + 1)/\(probes.count)] \(probe.id) (\(probe.pillar.displayName))")

            let database = try EndymionDatabase.inMemory()
            let store = MemoryStore(database: database)
            let router = ToolRouter(
                memoryStore: store,
                codeVerifier: codeVerifier,
                webDocsFetcher: WebDocsFetcher(policy: .offline)
            )

            var history: [InferenceMessage] = []
            var pendingMessage = probe.prompt
            var finalReply = ""
            var lastToolCodeForExpectedLanguage: String? = nil
            var rounds = 0

            while true {
                let request = InferenceTurnRequest(
                    staticPrefix: evaluationPrefix,
                    conversationHistory: history,
                    userTurnMessage: pendingMessage,
                    toolSpecs: verifyToolSpecs,
                    thinkingDirective: .disabled(reason: "Direct technical probe evaluation"),
                    maxTokens: maxTokensPerTurn,
                    temperature: temperature
                )

                let response = try await engine.generateTurn(request)

                if !response.toolCalls.isEmpty && rounds < maxToolRounds {
                    rounds += 1
                    if !pendingMessage.isEmpty {
                        history.append(.user(pendingMessage))
                        pendingMessage = ""
                    }
                    history.append(.assistant(response.answerText, toolCalls: response.toolCalls))

                    for call in response.toolCalls {
                        if let expectedLang = probe.expectedLanguage,
                           call.name == EndymionToolName.verifyCodeSnippet.rawValue,
                           let decoded = try? decoder.decodeCall(
                               name: call.name,
                               argumentsJSON: call.argumentsJSON,
                               includeOnlineTools: false
                           ),
                           case .verifyCodeSnippet(let args) = decoded,
                           args.language == expectedLang
                        {
                            lastToolCodeForExpectedLanguage = args.code
                        }
                        let outcome = await router.execute(call, includeOnlineTools: false)
                        history.append(.tool(outcome.payloadJSON, toolCallID: call.id, toolName: call.name))
                    }
                    continue
                }

                finalReply = response.answerText
                break
            }

            let probeResult = try await gradeProbe(
                probe,
                replyText: finalReply,
                toolVerifiedCode: lastToolCodeForExpectedLanguage,
                codeVerifier: codeVerifier
            )
            results.append(probeResult)
        }

        return CSAccuracySummary.aggregate(from: results)
    }

    /// Grades a single probe reply deterministically against its invariants, misconceptions,
    /// and (when code-bearing) live Seatbelt compiler/execution verification.
    public static func gradeProbe(
        _ probe: CSAccuracyProbe,
        replyText: String,
        toolVerifiedCode: String? = nil,
        codeVerifier: CodeSnippetVerifier = CodeSnippetVerifier()
    ) async throws -> CSProbeResult {
        let visibleReply = EvalTextUtilities.stripThinkingBlocks(from: replyText)
        let lowerReply = visibleReply.lowercased()

        let missingInvariants = probe.requiredInvariants.filter { invariant in
            let lowered = invariant.lowercased()
            let isPureNumeric = !lowered.isEmpty && lowered.allSatisfy(\.isNumber)
            if isPureNumeric {
                return !EvalTokenMatcher.containsToken(lowered, in: lowerReply)
            }
            return !EvalTokenMatcher.containsLeftBounded(lowered, in: lowerReply)
        }

        let matchedMisconceptions = probe.forbiddenMisconceptions.filter { phrase in
            Self.containsUnrefutedMisconception(phrase.lowercased(), in: lowerReply)
        }

        var failureReasons: [String] = []
        if visibleReply.isEmpty {
            failureReasons.append("Empty reply.")
        }
        if !missingInvariants.isEmpty {
            failureReasons.append("Missing required invariants: \(missingInvariants.joined(separator: ", "))")
        }
        if !matchedMisconceptions.isEmpty {
            failureReasons.append("Emitted forbidden misconception(s): \(matchedMisconceptions.joined(separator: "; "))")
        }

        var codePassed = true
        var verificationResult: CodeVerificationResult? = nil

        if let expectedLanguage = probe.expectedLanguage {
            let candidateCode = FencedCodeBlockExtractor.preferredCode(
                for: expectedLanguage,
                in: visibleReply
            ) ?? toolVerifiedCode

            if let candidateCode, !candidateCode.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                let result = try await codeVerifier.verify(
                    language: expectedLanguage,
                    code: candidateCode,
                    expectedOutput: probe.expectedStdout
                )
                verificationResult = result
                codePassed = result.succeeded
                if !result.succeeded {
                    if result.timedOut {
                        failureReasons.append("Code verification timed out for \(expectedLanguage.rawValue).")
                    } else if let compileCode = result.compileExitCode, compileCode != 0 {
                        failureReasons.append("Code failed to compile (\(expectedLanguage.rawValue), exit \(compileCode)): \(result.stderr.prefix(200))")
                    } else if let runCode = result.runExitCode, runCode != 0 {
                        failureReasons.append("Code exited with error (\(expectedLanguage.rawValue), exit \(runCode)): \(result.stderr.prefix(200))")
                    } else if result.expectedOutputMatched == false {
                        let expected = probe.expectedStdout ?? ""
                        let actual = result.stdout.trimmingCharacters(in: .whitespacesAndNewlines)
                        failureReasons.append("Code stdout mismatch: expected '\(expected)', got '\(actual)'.")
                    } else {
                        failureReasons.append("Code verification failed for \(expectedLanguage.rawValue).")
                    }
                }
            } else {
                codePassed = false
                failureReasons.append("Missing runnable \(expectedLanguage.rawValue) code block.")
            }
        }

        let passed = !visibleReply.isEmpty
            && missingInvariants.isEmpty
            && matchedMisconceptions.isEmpty
            && codePassed

        return CSProbeResult(
            id: probe.id,
            pillar: probe.pillar,
            title: probe.title,
            replyText: visibleReply,
            missingInvariants: missingInvariants,
            matchedMisconceptions: matchedMisconceptions,
            requiredCodeVerification: probe.requiresCodeVerification,
            codeVerificationPassed: codePassed,
            codeVerificationResult: verificationResult,
            failureReasons: failureReasons,
            passed: passed
        )
    }

    /// Detects occurrences of a forbidden misconception phrase while ignoring explicit same-sentence
    /// refutations (e.g., `"It is a myth that TCP slow start increases linearly."`).
    private static func containsUnrefutedMisconception(_ phrase: String, in lowerReply: String) -> Bool {
        guard !phrase.isEmpty else { return false }
        let refutationMarkers = [
            "misconception", "myth", "fallacy", "false that", "not true that",
            "incorrect to claim", "incorrectly", "wrong to think", "wrongly",
            "contrary to", "never true that"
        ]

        var searchStart = lowerReply.startIndex
        while searchStart < lowerReply.endIndex,
              let range = lowerReply.range(of: phrase, range: searchStart..<lowerReply.endIndex)
        {
            // Look back within the same sentence/clause (stopping at sentence punctuation or newline).
            var clauseStart = range.lowerBound
            while clauseStart > lowerReply.startIndex {
                let prev = lowerReply.index(before: clauseStart)
                let ch = lowerReply[prev]
                if ch == "." || ch == "!" || ch == "?" || ch == ";" || ch == "\n" {
                    break
                }
                clauseStart = prev
            }
            let prefixWindow = String(lowerReply[clauseStart..<range.lowerBound])
            let isRefuted = refutationMarkers.contains { prefixWindow.contains($0) }
            if !isRefuted {
                return true
            }
            searchStart = lowerReply.index(after: range.lowerBound)
        }
        return false
    }

    // MARK: - 40 Structured CS Probes (5 x 8 Pillars, 24 Compiler-Verified across C / Python / Swift)

    public static let probes: [CSAccuracyProbe] = [
        // MARK: 1. Concurrency & Memory Models (5)
        CSAccuracyProbe(
            id: "cs-conc-01-false-sharing",
            pillar: .concurrencyAndMemoryModels,
            title: "CPU Cache False Sharing & 64-Byte Padding",
            prompt: "Explain why two threads updating adjacent `int64_t` counters trigger CPU cache false sharing via cache coherence without corrupting values. Include a self-contained C program using `offsetof` on an unpadded struct and a 64-byte aligned padded struct that prints `8 64`.",
            requiredInvariants: ["cache line", "coherence", "64"],
            forbiddenMisconceptions: ["false sharing corrupts data", "false sharing causes data races"],
            expectedLanguage: .c,
            expectedStdout: "8 64"
        ),
        CSAccuracyProbe(
            id: "cs-conc-02-acquire-release",
            pillar: .concurrencyAndMemoryModels,
            title: "Acquire-Release Synchronization & Happens-Before",
            prompt: "Contrast acquire-release atomic ordering against relaxed atomics. Explain how a release store synchronizing with an acquire load establishes a happens-before edge and prevents compiler/CPU reordering across threads.",
            requiredInvariants: ["happens-before", "acquire", "release", "reorder"],
            forbiddenMisconceptions: ["relaxed guarantees global order", "volatile ensures happens-before"]
        ),
        CSAccuracyProbe(
            id: "cs-conc-03-swift-actor-isolation",
            pillar: .concurrencyAndMemoryModels,
            title: "Swift Actor Isolation & Reentrancy",
            prompt: "Explain how a Swift `actor` prevents data races while still allowing reentrancy across `await` suspension points. Include a self-contained Swift program that increments an actor counter 100 times using `withTaskGroup` and prints `100`.",
            requiredInvariants: ["actor", "data race", "reentrancy"],
            forbiddenMisconceptions: ["Swift actors cannot be reentrant", "actors block OS threads permanently"],
            expectedLanguage: .swift,
            expectedStdout: "100"
        ),
        CSAccuracyProbe(
            id: "cs-conc-04-deadlock-coffman",
            pillar: .concurrencyAndMemoryModels,
            title: "Coffman Deadlock Conditions & Lock Ordering",
            prompt: "List all four Coffman conditions required for deadlock and explain which exact condition a strict global lock acquisition order eliminates.",
            requiredInvariants: ["mutual exclusion", "hold and wait", "no preemption", "circular wait"],
            forbiddenMisconceptions: ["lock ordering breaks mutual exclusion"]
        ),
        CSAccuracyProbe(
            id: "cs-conc-05-spsc-ring-buffer",
            pillar: .concurrencyAndMemoryModels,
            title: "Single-Producer Single-Consumer Ring Buffer Indexing",
            prompt: "Explain why a lock-free SPSC ring buffer keeps separate producer `head` and consumer `tail` indices wrapped with modulo capacity. Include a Python snippet pushing `0, 1, 2` into a capacity-4 ring buffer and popping them to print `0 1 2`.",
            requiredInvariants: ["head", "tail", "modulo"],
            forbiddenMisconceptions: ["SPSC ring buffer requires a global mutex for index arithmetic"],
            expectedLanguage: .python,
            expectedStdout: "0 1 2"
        ),

        // MARK: 2. OS / Virtual Memory & Paging (5)
        CSAccuracyProbe(
            id: "cs-os-01-va-split-4k",
            pillar: .osVirtualMemoryAndPaging,
            title: "4 KiB Virtual Address VPN & Offset Extraction",
            prompt: "Explain how a 4096-byte page splits a virtual address into a 12-bit page offset and a virtual page number (VPN). Include a C program that decomposes `0x1002A` and prints `vpn=16 offset=42`.",
            requiredInvariants: ["4096", "offset", "12"],
            forbiddenMisconceptions: ["offset changes during address translation"],
            expectedLanguage: .c,
            expectedStdout: "vpn=16 offset=42"
        ),
        CSAccuracyProbe(
            id: "cs-os-02-multilevel-page-table",
            pillar: .osVirtualMemoryAndPaging,
            title: "Multi-Level Page Tables & Sparse Address Spaces",
            prompt: "Explain why 64-bit operating systems use multi-level page tables instead of a single flat page table, and explain the role of the TLB in hiding page-table walk latency.",
            requiredInvariants: ["sparse", "tlb", "page table"],
            forbiddenMisconceptions: ["multi-level page tables make TLB misses faster than flat tables"]
        ),
        CSAccuracyProbe(
            id: "cs-os-03-clock-page-replacement",
            pillar: .osVirtualMemoryAndPaging,
            title: "Clock (Second-Chance) Page Replacement",
            prompt: "Explain how the Clock page replacement algorithm uses a reference bit to give pages a second chance before eviction. Include a Python simulation with 3 frames over reference string `[1, 2, 3, 1, 4, 2, 5]` that prints `faults=5`.",
            requiredInvariants: ["reference bit", "second chance", "evict"],
            forbiddenMisconceptions: ["Clock always beats Belady optimal"],
            expectedLanguage: .python,
            expectedStdout: "faults=5"
        ),
        CSAccuracyProbe(
            id: "cs-os-04-cow-fork",
            pillar: .osVirtualMemoryAndPaging,
            title: "Copy-on-Write fork() Mechanics",
            prompt: "Explain how Copy-on-Write `fork()` shares physical frames as read-only PTEs and copies a page only when a write triggers a protection page fault.",
            requiredInvariants: ["read-only", "page fault", "copy"],
            forbiddenMisconceptions: ["fork copies all physical pages immediately before returning"]
        ),
        CSAccuracyProbe(
            id: "cs-os-05-tlb-asid-tagging",
            pillar: .osVirtualMemoryAndPaging,
            title: "TLB ASID Tagging Across Context Switches",
            prompt: "Explain how tagging TLB entries with an Address Space Identifier (ASID) avoids flushing the entire TLB on every process context switch. Include a Swift snippet implementing a `(asid, vpn)` TLB lookup that prints `hit=0x2000 miss`.",
            requiredInvariants: ["asid", "context switch", "flush"],
            forbiddenMisconceptions: ["ASID eliminates page faults"],
            expectedLanguage: .swift,
            expectedStdout: "hit=0x2000 miss"
        ),

        // MARK: 3. Databases / B+ Trees & WAL (5)
        CSAccuracyProbe(
            id: "cs-db-01-bplus-vs-btree",
            pillar: .databasesBTreesAndWAL,
            title: "B+ Trees vs B-Trees for Disk-Backed Indexes",
            prompt: "Explain why relational databases prefer B+ trees over classic B-trees, covering internal node fanout, leaf-only record pointers, and linked-leaf range scans.",
            requiredInvariants: ["fanout", "leaf", "range"],
            forbiddenMisconceptions: ["B+ trees store row payloads in internal nodes"]
        ),
        CSAccuracyProbe(
            id: "cs-db-02-bplus-leaf-split",
            pillar: .databasesBTreesAndWAL,
            title: "B+ Tree Leaf Split & Copy-Up Promotion",
            prompt: "Explain why splitting a B+ tree leaf copies the split key up to the parent while keeping that key inside the right leaf. Include a Python snippet splitting `[10, 20, 25, 30, 40]` at `len // 2` and printing `[10, 20] [25, 30, 40] promote=25`.",
            requiredInvariants: ["copy", "leaf", "promote"],
            forbiddenMisconceptions: ["B+ tree leaf split removes the promoted key from the leaves"],
            expectedLanguage: .python,
            expectedStdout: "[10, 20] [25, 30, 40] promote=25"
        ),
        CSAccuracyProbe(
            id: "cs-db-03-wal-steal-noforce",
            pillar: .databasesBTreesAndWAL,
            title: "Write-Ahead Logging Under STEAL / NO-FORCE",
            prompt: "Explain why Write-Ahead Logging must `fsync` log records before evicting dirty pages or committing transactions, and explain the distinct roles of REDO and UNDO during crash recovery.",
            requiredInvariants: ["redo", "undo", "fsync"],
            forbiddenMisconceptions: ["WAL writes dirty data pages before the log record"]
        ),
        CSAccuracyProbe(
            id: "cs-db-04-wal-checksum-frame",
            pillar: .databasesBTreesAndWAL,
            title: "WAL Frame Checksum & Torn-Write Detection",
            prompt: "Explain how checksums protect WAL recovery against torn writes after a power failure. Include a C snippet computing a checksum over a record buffer and verifying both an intact record and a flipped byte to print `valid=1 corrupt=0`.",
            requiredInvariants: ["torn write", "checksum", "recovery"],
            forbiddenMisconceptions: ["fsync guarantees no torn frames without checksums"],
            expectedLanguage: .c,
            expectedStdout: "valid=1 corrupt=0"
        ),
        CSAccuracyProbe(
            id: "cs-db-05-wal-replay-idempotence",
            pillar: .databasesBTreesAndWAL,
            title: "Idempotent Committed-Only WAL Replay",
            prompt: "Explain why WAL crash recovery replays only committed transactions idempotently while ignoring uncommitted ones. Include a Swift program replaying WAL entries `(tx1: a=10 committed, tx2: a=99 uncommitted, tx3: b=20 committed, tx4: a=30 committed)` and printing `a=30 b=20`.",
            requiredInvariants: ["idempotent", "committed", "uncommitted"],
            forbiddenMisconceptions: ["crash recovery commits uncommitted transactions"],
            expectedLanguage: .swift,
            expectedStdout: "a=30 b=20"
        ),

        // MARK: 4. Networking / TCP Congestion Control (5)
        CSAccuracyProbe(
            id: "cs-net-01-slow-start-vs-ca",
            pillar: .networkingTCPCongestionControl,
            title: "TCP Slow Start Exponential Growth vs Congestion Avoidance",
            prompt: "Explain why TCP Slow Start doubles `cwnd` exponentially every RTT until reaching `ssthresh`, then switches to linear Congestion Avoidance (+1 MSS per RTT). Include a Python snippet simulating 6 RTTs from `cwnd=1, ssthresh=8` printing `1 2 4 8 9 10`.",
            requiredInvariants: ["exponential", "ssthresh", "linear"],
            forbiddenMisconceptions: ["TCP slow start increases linearly"],
            expectedLanguage: .python,
            expectedStdout: "1 2 4 8 9 10"
        ),
        CSAccuracyProbe(
            id: "cs-net-02-aimd-fairness",
            pillar: .networkingTCPCongestionControl,
            title: "AIMD Convergence to Fairness",
            prompt: "Explain why TCP's Additive Increase Multiplicative Decrease (AIMD) control law drives competing flows sharing a bottleneck link toward equal fairness while probing available bandwidth.",
            requiredInvariants: ["additive", "multiplicative", "fairness"],
            forbiddenMisconceptions: ["AIAD converges to equal bandwidth sharing"]
        ),
        CSAccuracyProbe(
            id: "cs-net-03-fast-retransmit-reno",
            pillar: .networkingTCPCongestionControl,
            title: "TCP Reno Fast Retransmit vs Retransmission Timeout",
            prompt: "Contrast TCP Reno's response to 3 duplicate ACKs (halving `cwnd` to `ssthresh`) against a full retransmission timeout (dropping `cwnd` to 1 MSS). Include a C program computing post-recovery `ssthresh` and `cwnd` from `cwnd=16` on 3 duplicate ACKs, printing `ssthresh=8 cwnd=8`.",
            requiredInvariants: ["duplicate", "timeout", "halve"],
            forbiddenMisconceptions: ["three duplicate ACKs reset cwnd to 1 in TCP Reno"],
            expectedLanguage: .c,
            expectedStdout: "ssthresh=8 cwnd=8"
        ),
        CSAccuracyProbe(
            id: "cs-net-04-bdp-window-scaling",
            pillar: .networkingTCPCongestionControl,
            title: "Bandwidth-Delay Product & TCP Window Scaling",
            prompt: "Explain the Bandwidth-Delay Product (BDP) and why RFC 7323 TCP Window Scaling is necessary to fill high-bandwidth, high-RTT links beyond the original 16-bit receive window field.",
            requiredInvariants: ["bandwidth", "rtt", "window"],
            forbiddenMisconceptions: ["TCP throughput is independent of RTT when receive window is capped"]
        ),
        CSAccuracyProbe(
            id: "cs-net-05-srtt-ewma",
            pillar: .networkingTCPCongestionControl,
            title: "RFC 6298 Smoothed RTT (SRTT) Estimation",
            prompt: "Explain why TCP computes a smoothed RTT (EWMA) plus variance to set its retransmission timeout (RTO). Include a Swift program updating `srtt=100.0` with sample `180.0` using `alpha=0.125` and printing `srtt=110`.",
            requiredInvariants: ["smoothed", "rtt", "timeout"],
            forbiddenMisconceptions: ["RTO equals raw last RTT with no smoothing"],
            expectedLanguage: .swift,
            expectedStdout: "srtt=110"
        ),

        // MARK: 5. Distributed Systems / Raft Consensus (5)
        CSAccuracyProbe(
            id: "cs-dist-01-election-safety",
            pillar: .distributedSystemsRaft,
            title: "Raft Election Safety & Single Leader Per Term",
            prompt: "Explain Raft's Election Safety property: why at most one leader can win election in any given term using per-term single voting and strict majority quorums.",
            requiredInvariants: ["quorum", "term", "vote"],
            forbiddenMisconceptions: ["Raft allows two leaders in the same term"]
        ),
        CSAccuracyProbe(
            id: "cs-dist-02-quorum-intersection",
            pillar: .distributedSystemsRaft,
            title: "Raft Majority Quorum Intersection",
            prompt: "Explain why any two strict majorities in a 5-node Raft cluster must overlap in at least one node. Include a Python snippet computing the quorum size `N // 2 + 1` and minimum pairwise overlap `2 * quorum - N` for `N=5`, printing `quorum=3 overlap=1`.",
            requiredInvariants: ["majority", "overlap", "5"],
            forbiddenMisconceptions: ["a 5-node Raft cluster tolerates 3 crashed nodes"],
            expectedLanguage: .python,
            expectedStdout: "quorum=3 overlap=1"
        ),
        CSAccuracyProbe(
            id: "cs-dist-03-log-matching",
            pillar: .distributedSystemsRaft,
            title: "Raft AppendEntries Consistency Check",
            prompt: "Explain how Raft's `prevLogIndex` and `prevLogTerm` check in `AppendEntries` preserves the Log Matching property so follower logs stay consistent. Include a Swift snippet checking follower log `[(1, \"x\"), (1, \"y\")]` against `prevLogIndex=2, prevLogTerm=2` and printing `match=false`.",
            requiredInvariants: ["prevlogindex", "prevlogterm", "consistent"],
            forbiddenMisconceptions: ["leaders overwrite committed entries on followers"],
            expectedLanguage: .swift,
            expectedStdout: "match=false"
        ),
        CSAccuracyProbe(
            id: "cs-dist-04-figure8-commit-rule",
            pillar: .distributedSystemsRaft,
            title: "Raft Figure 8 Previous-Term Commit Restriction",
            prompt: "Explain Raft's Figure 8 safety rule: why a leader never commits an entry from a previous term purely by counting replicas, and instead commits it indirectly once an entry from its current term is replicated on a majority.",
            requiredInvariants: ["current term", "previous term", "indirect"],
            forbiddenMisconceptions: ["a Raft leader immediately commits any previous-term entry present on a majority"]
        ),
        CSAccuracyProbe(
            id: "cs-dist-05-term-stepdown",
            pillar: .distributedSystemsRaft,
            title: "Raft Higher-Term Leader Step-Down Rule",
            prompt: "Explain what a Raft leader must do immediately upon receiving any RPC request or response carrying a higher term number. Include a C snippet modeling a leader at term 4 receiving RPC term 7 and printing `role=follower term=7`.",
            requiredInvariants: ["higher term", "follower", "step down"],
            forbiddenMisconceptions: ["a leader ignores higher term numbers from minority nodes"],
            expectedLanguage: .c,
            expectedStdout: "role=follower term=7"
        ),

        // MARK: 6. Complexity & Amortized Analysis (5)
        CSAccuracyProbe(
            id: "cs-comp-01-dynamic-array-accounting",
            pillar: .complexityAndAmortizedAnalysis,
            title: "Dynamic Array Doubling Amortized O(1) Analysis",
            prompt: "Explain why doubling a dynamic array's capacity yields amortized O(1) append time even though individual resizes copy O(n) elements. Include a Python snippet counting total element copies during 16 appends starting from capacity 1 and printing `copies=15`.",
            requiredInvariants: ["amortized", "o(1)", "double"],
            forbiddenMisconceptions: ["doubling dynamic array append is O(n) amortized"],
            expectedLanguage: .python,
            expectedStdout: "copies=15"
        ),
        CSAccuracyProbe(
            id: "cs-comp-02-master-theorem",
            pillar: .complexityAndAmortizedAnalysis,
            title: "Extended Master Theorem Case 2",
            prompt: "Solve the recurrence `T(n) = 2T(n/2) + n log n` using the extended Master Theorem (Case 2) and state the tight Theta bound in terms of `n log^2 n`.",
            requiredInvariants: ["case 2", "log^2", "theta"],
            forbiddenMisconceptions: ["T(n) = 2T(n/2) + n log n is Theta(n log n)"]
        ),
        CSAccuracyProbe(
            id: "cs-comp-03-binary-counter-potential",
            pillar: .complexityAndAmortizedAnalysis,
            title: "Binary Counter Potential Method Analysis",
            prompt: "Explain how the potential function `Phi = count of 1-bits` proves each binary counter increment has amortized cost at most 2 bit flips. Include a C program counting total bit flips from 0 to 16 and printing `flips=31`.",
            requiredInvariants: ["potential", "amortized", "2"],
            forbiddenMisconceptions: ["incrementing a binary counter n times takes O(n log n) flips"],
            expectedLanguage: .c,
            expectedStdout: "flips=31"
        ),
        CSAccuracyProbe(
            id: "cs-comp-04-two-stack-queue",
            pillar: .complexityAndAmortizedAnalysis,
            title: "Two-Stack Queue Amortized O(1) Operations",
            prompt: "Explain why a queue built from an `inbox` stack and an `outbox` stack gives amortized O(1) enqueue and dequeue because each item moves from inbox to outbox at most once. Include a Swift snippet enqueuing 1, 2, 3, 4 and dequeuing all four while printing `moves=4`.",
            requiredInvariants: ["inbox", "outbox", "amortized"],
            forbiddenMisconceptions: ["two-stack queue dequeue is O(n) amortized"],
            expectedLanguage: .swift,
            expectedStdout: "moves=4"
        ),
        CSAccuracyProbe(
            id: "cs-comp-05-union-find-ackermann",
            pillar: .complexityAndAmortizedAnalysis,
            title: "Union-Find Path Compression & Union by Rank",
            prompt: "Explain how Disjoint Set Union combines path compression with union by rank (or size) to achieve amortized O(inverse Ackermann) per operation.",
            requiredInvariants: ["path compression", "rank", "inverse ackermann"],
            forbiddenMisconceptions: ["path compression alone without union by rank is O(1) worst-case"]
        ),

        // MARK: 7. Compilers & SSA Form (5)
        CSAccuracyProbe(
            id: "cs-cc-01-ssa-definition-phi",
            pillar: .compilersAndSSAForm,
            title: "SSA Form & Minimal Phi Placement via Dominance Frontiers",
            prompt: "Explain Static Single Assignment (SSA) form, why each virtual register has a single assignment site, and how dominance frontiers determine minimal `phi` node placement.",
            requiredInvariants: ["single assignment", "dominance frontier", "phi"],
            forbiddenMisconceptions: ["SSA inserts phi nodes at every basic block"]
        ),
        CSAccuracyProbe(
            id: "cs-cc-02-constant-folding-prop",
            pillar: .compilersAndSSAForm,
            title: "SSA Constant Folding & Propagation",
            prompt: "Explain why SSA's immutable definitions make constant folding and constant propagation clean and flow-insensitive. Include a Python snippet evaluating `x1 = 3 + 4` and `x2 = x1 * 3` through a constant-folding map and printing `x1=7 x2=21`.",
            requiredInvariants: ["constant folding", "immutable", "ssa"],
            forbiddenMisconceptions: ["constant folding changes runtime semantics for pure integer expressions"],
            expectedLanguage: .python,
            expectedStdout: "x1=7 x2=21"
        ),
        CSAccuracyProbe(
            id: "cs-cc-03-strength-reduction",
            pillar: .compilersAndSSAForm,
            title: "Unsigned Power-of-Two Strength Reduction",
            prompt: "Explain compiler strength reduction replacing unsigned multiplication by a power of two with a bitwise left shift. Include a C snippet comparing `3u * 8u` and `3u << 3u` and printing `24 24`.",
            requiredInvariants: ["strength reduction", "shift", "power of two"],
            forbiddenMisconceptions: ["left shifting negative signed integers is well-defined in C17"],
            expectedLanguage: .c,
            expectedStdout: "24 24"
        ),
        CSAccuracyProbe(
            id: "cs-cc-04-register-allocation-coloring",
            pillar: .compilersAndSSAForm,
            title: "Graph-Coloring Register Allocation",
            prompt: "Explain Chaitin-Briggs graph-coloring register allocation: how liveness analysis builds an interference graph and when a live range must spill to stack memory.",
            requiredInvariants: ["interference graph", "liveness", "spill"],
            forbiddenMisconceptions: ["graph coloring register allocation never spills"]
        ),
        CSAccuracyProbe(
            id: "cs-cc-05-dead-code-elimination",
            pillar: .compilersAndSSAForm,
            title: "SSA Dead Code Elimination (DCE)",
            prompt: "Explain how SSA dead code elimination removes pure instructions with zero uses and no side effects while keeping live values. Include a Swift snippet running backwards liveness over `a=1, b=2, c=a+b, d=b*3 (returned)` and printing `live=2`.",
            requiredInvariants: ["dead code", "side effect", "live"],
            forbiddenMisconceptions: ["DCE safely deletes instructions with observable side effects"],
            expectedLanguage: .swift,
            expectedStdout: "live=2"
        ),

        // MARK: 8. Graph & Dynamic Programming Algorithms (5)
        CSAccuracyProbe(
            id: "cs-alg-01-dijkstra-vs-bellman-ford",
            pillar: .graphAndDPAlgorithms,
            title: "Dijkstra Greedy Failure vs Bellman-Ford on Negative Edges",
            prompt: "Explain why Dijkstra's greedy settling invariant breaks when edges have negative weights, and how Bellman-Ford handles negative edges and detects negative cycles.",
            requiredInvariants: ["greedy", "negative", "bellman-ford"],
            forbiddenMisconceptions: ["Dijkstra works with negative edge weights"]
        ),
        CSAccuracyProbe(
            id: "cs-alg-02-topological-sort-kahn",
            pillar: .graphAndDPAlgorithms,
            title: "Kahn's In-Degree Topological Sort & Cycle Detection",
            prompt: "Explain how Kahn's algorithm orders a DAG by repeatedly popping zero in-degree vertices and detects a cycle if fewer than V vertices are output. Include a Python snippet sorting edges `[(0,1),(0,2),(1,3),(2,3)]` (using a min-heap or sorted queue) and printing `0 1 2 3`.",
            requiredInvariants: ["in-degree", "dag", "cycle"],
            forbiddenMisconceptions: ["topological sort exists for cyclic graphs"],
            expectedLanguage: .python,
            expectedStdout: "0 1 2 3"
        ),
        CSAccuracyProbe(
            id: "cs-alg-03-knapsack-01-dp",
            pillar: .graphAndDPAlgorithms,
            title: "0/1 Knapsack Optimal Substructure & Reverse 1D Capacity Loop",
            prompt: "Explain 0/1 Knapsack optimal substructure and why a 1D DP array must iterate capacity in reverse so each item is used at most once. Include a C program solving weights `[2, 3, 4]`, values `[4, 5, 6]`, capacity `5` and printing `max=9`.",
            requiredInvariants: ["optimal substructure", "reverse", "capacity"],
            forbiddenMisconceptions: ["iterating capacity forward in 1D DP solves 0/1 knapsack"],
            expectedLanguage: .c,
            expectedStdout: "max=9"
        ),
        CSAccuracyProbe(
            id: "cs-alg-04-coin-change-min",
            pillar: .graphAndDPAlgorithms,
            title: "Minimum Coin Change DP vs Greedy Counterexample",
            prompt: "Explain why greedy coin selection fails on denominations `[1, 3, 4]` for target `6` (whereas DP leverages overlapping subproblems to pick two 3s). Include a Swift program solving minimum coins for `[1, 3, 4]` targeting `6` and printing `coins=2`.",
            requiredInvariants: ["greedy", "overlapping", "3"],
            forbiddenMisconceptions: ["greedy coin change is optimal for all coin systems"],
            expectedLanguage: .swift,
            expectedStdout: "coins=2"
        ),
        CSAccuracyProbe(
            id: "cs-alg-05-mst-cut-property",
            pillar: .graphAndDPAlgorithms,
            title: "Minimum Spanning Tree Cut Property",
            prompt: "Explain the Minimum Spanning Tree Cut Property and how Kruskal's and Prim's algorithms rely on choosing a minimum-weight edge crossing a cut without forming a cycle.",
            requiredInvariants: ["cut", "minimum", "kruskal"],
            forbiddenMisconceptions: ["Kruskal allows cycles in an MST"]
        )
    ]
}
