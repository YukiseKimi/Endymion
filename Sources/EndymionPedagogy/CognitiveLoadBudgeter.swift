import Foundation

/// Learner's preferred entry order between concrete artifacts and abstract mental models.
public enum AbstractionDirection: String, Sendable, Equatable, Hashable, Codable, CaseIterable {
    /// Concrete code, memory layout, or worked trace first -> generalized theory.
    case bottomUp
    /// High-level mental model and invariants first -> concrete code trace.
    case topDown
}

/// Interactive friction and check-in cadence.
public enum PacingMode: String, Sendable, Equatable, Hashable, Codable, CaseIterable {
    /// Frequent retrieval checks and strict 4-rung hint ladder.
    case socratic
    /// Moderately larger guided steps with concise verification checks.
    case guided
    /// High-speed active recall drill focused on spaced consolidation.
    case rapidReview
}

/// Desired conceptual depth for explanations and transfer problems.
public enum DepthTarget: String, Sendable, Equatable, Hashable, Codable, CaseIterable {
    case practicalIntuition
    case engineeringImplementation
    case csRigorAndProofs
}

/// Working-memory energy budget for the active session.
public enum CognitiveBudget: String, Sendable, Equatable, Hashable, Codable, CaseIterable {
    /// Micro-chunks (~80–120 words, 1 idea per turn) for fatigued or short sessions.
    case shortTired
    /// Standard Cognitive Load Theory budget (~120–180 words, 2 ideas per turn).
    case balanced
    /// Full derivations, multi-step traces, and denser chunks (~140–220+ words).
    case deepFocus
}

/// Pure-Swift projection of the learner's stable cognitive preferences.
///
/// Decoupled from `EndymionMemory` / GRDB so pedagogy, prompt compilation,
/// and evaluation stay fast and independent of persistence.
public struct LearnerCognitivePreferences: Sendable, Equatable, Codable {
    public let anchorDomains: [String]
    public let abstractionDirection: AbstractionDirection
    public let pacingMode: PacingMode
    public let depthTarget: DepthTarget
    public let cognitiveBudget: CognitiveBudget
    public let effectiveAnalogies: [String]

    public static let `default` = LearnerCognitivePreferences()

    public init(
        anchorDomains: [String] = ["Everyday Systems"],
        abstractionDirection: AbstractionDirection = .bottomUp,
        pacingMode: PacingMode = .socratic,
        depthTarget: DepthTarget = .engineeringImplementation,
        cognitiveBudget: CognitiveBudget = .balanced,
        effectiveAnalogies: [String] = []
    ) {
        self.anchorDomains = anchorDomains
        self.abstractionDirection = abstractionDirection
        self.pacingMode = pacingMode
        self.depthTarget = depthTarget
        self.cognitiveBudget = cognitiveBudget
        self.effectiveAnalogies = effectiveAnalogies
    }
}

/// Concrete per-turn working-memory and dual-coding constraints passed to the
/// prompt compiler and verified by ``TurnComplianceAuditor``.
public struct TurnBudget: Sendable, Equatable, Codable {
    public let maxNewIdeas: Int
    public let minWords: Int
    public let maxWords: Int
    public let requiresVisualArtifact: Bool
    public let requiresCheckInQuestion: Bool
    public let toneGuidance: String

    public init(
        maxNewIdeas: Int,
        minWords: Int,
        maxWords: Int,
        requiresVisualArtifact: Bool,
        requiresCheckInQuestion: Bool,
        toneGuidance: String
    ) {
        let clampedMin = max(minWords, 1)
        let clampedMax = max(maxWords, clampedMin)
        self.maxNewIdeas = min(max(maxNewIdeas, 1), 3)
        self.minWords = clampedMin
        self.maxWords = clampedMax
        self.requiresVisualArtifact = requiresVisualArtifact
        self.requiresCheckInQuestion = requiresCheckInQuestion
        self.toneGuidance = toneGuidance
    }

    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.init(
            maxNewIdeas: try container.decode(Int.self, forKey: .maxNewIdeas),
            minWords: try container.decode(Int.self, forKey: .minWords),
            maxWords: try container.decode(Int.self, forKey: .maxWords),
            requiresVisualArtifact: try container.decode(Bool.self, forKey: .requiresVisualArtifact),
            requiresCheckInQuestion: try container.decode(Bool.self, forKey: .requiresCheckInQuestion),
            toneGuidance: try container.decode(String.self, forKey: .toneGuidance)
        )
    }
}

/// Computes per-turn cognitive-load budgets grounded in Sweller's Cognitive Load Theory
/// (including the expertise reversal effect) and Paivio & Mayer's Dual Coding Theory.
public enum CognitiveLoadBudgeter {
    /// Mastery threshold at or above which scaffolding expands (*expertise reversal effect*).
    public static let expertiseReversalMasteryThreshold: Double = 0.8

    /// Computes a ``TurnBudget`` for the active pedagogical state, preferences, and concept mastery (`0.0...1.0`).
    public static func budget(
        for state: PedagogicalState,
        preferences: LearnerCognitivePreferences,
        conceptMastery: Double = 0.0
    ) -> TurnBudget {
        let mastery = conceptMastery.isFinite ? min(max(conceptMastery, 0.0), 1.0) : 0.0
        let isStruggling = state.phase == .hintLadder || state.phase == .repairMisconception
        let isRepairOrEscalatedHint = state.phase == .repairMisconception
            || (state.phase == .hintLadder && state.hintRung >= HintRung.rung2Analogy.rawValue)
        let isOverloaded = preferences.cognitiveBudget == .shortTired
            || state.consecutiveErrors >= 1
            || isRepairOrEscalatedHint
        let isHighMastery = !isOverloaded && !isStruggling && mastery >= expertiseReversalMasteryThreshold

        let maxNewIdeas: Int
        var minWords: Int
        var maxWords: Int
        let loadTone: String

        if isOverloaded {
            maxNewIdeas = 1
            minWords = 80
            maxWords = 120
            if state.consecutiveErrors >= 1 && preferences.cognitiveBudget == .shortTired {
                loadTone = "Ultra-concise, encouraging, single micro-step; learner is both fatigued and hitting errors."
            } else if state.consecutiveErrors >= 1 {
                loadTone = "Calm, reassuring, isolate one single invariant; learner hit recent errors."
            } else if isRepairOrEscalatedHint {
                loadTone = "Calm, micro-stepped scaffolding; isolate one single invariant during repair or escalated hints."
            } else {
                loadTone = "Micro-chunked, gentle pace, zero fluff; learner selected Short/Tired budget."
            }
        } else if isHighMastery {
            maxNewIdeas = 3
            switch preferences.cognitiveBudget {
            case .deepFocus:
                minWords = 170
                maxWords = 260
            case .balanced:
                minWords = 150
                maxWords = 240
            case .shortTired:
                // Unreachable because `isOverloaded` caught `.shortTired`, kept exhaustive.
                minWords = 80
                maxWords = 120
            }
            loadTone = "Crisp, peer-level density (expertise reversal); skip elementary scaffolding and focus on subtleties, edge cases, and invariants."
        } else {
            switch preferences.cognitiveBudget {
            case .deepFocus:
                maxNewIdeas = 3
                minWords = 140
                maxWords = 220
                loadTone = "Structured deep-focus pacing; include full step-by-step invariants without wall-of-text lectures."
            case .balanced:
                maxNewIdeas = 2
                minWords = 120
                maxWords = 180
                loadTone = "Clear, plain-first pacing; pair concrete intuition with concise technical terms."
            case .shortTired:
                maxNewIdeas = 1
                minWords = 80
                maxWords = 120
                loadTone = "Micro-chunked, gentle pace, zero fluff."
            }
        }

        // Concise elicitation/nudge phases shouldn't be forced to pad prose up to an explanation word floor,
        // while keeping `maxWords` as the strict anti-info-dump ceiling.
        if isConciseElicitationPhase(state) {
            minWords = min(minWords, 40)
        }

        let requiresVisualArtifact = state.phase.requiresVisualArtifact
        let requiresCheckInQuestion = state.phase.requiresCheckInQuestion

        let directionNote: String = switch preferences.abstractionDirection {
        case .bottomUp: "Lead with concrete trace or code before naming the abstract rule."
        case .topDown: "Frame the big-picture mental model first, then ground it in a concrete trace."
        }

        let pacingNote: String = switch preferences.pacingMode {
        case .socratic: "Use Socratic questioning and never skip active recall."
        case .guided: "Guide smoothly while ending with a crisp verification check."
        case .rapidReview: "Keep prompts brisk and recall-focused."
        }

        let toneGuidance = "\(loadTone) \(directionNote) \(pacingNote)"

        return TurnBudget(
            maxNewIdeas: maxNewIdeas,
            minWords: minWords,
            maxWords: maxWords,
            requiresVisualArtifact: requiresVisualArtifact,
            requiresCheckInQuestion: requiresCheckInQuestion,
            toneGuidance: toneGuidance
        )
    }

    private static func isConciseElicitationPhase(_ state: PedagogicalState) -> Bool {
        switch state.phase {
        case .warmUpReview, .diagnosePrior, .activeCheck, .consolidate:
            true
        case .hintLadder:
            state.activeHintRung != .rung4WorkedSolutionAndTransfer
        case .intuitionAndAnchor, .concreteTrace, .repairMisconception, .formalizeAndName, .transferChallenge:
            false
        }
    }
}

/// Specific deterministic pedagogical contract violations caught by ``TurnComplianceAuditor``.
public enum TurnComplianceViolation: Sendable, Equatable, Hashable {
    case emptyReply
    case wordCeilingExceeded(actual: Int, maximum: Int)
    case missingCheckInQuestion
    case missingVisualArtifact
    case hintLadderSpoiler(rung: HintRung, matchedPhrase: String)
}

/// Deterministic audit scorecard for a single tutor turn, reused by `EndymionEval`.
public struct TurnComplianceReport: Sendable, Equatable {
    public let wordCount: Int
    public let wordFloor: Int
    public let wordCeiling: Int
    public let hasCheckInQuestion: Bool
    public let emittedArtifactCount: Int
    public let violations: [TurnComplianceViolation]

    public init(
        wordCount: Int,
        wordFloor: Int,
        wordCeiling: Int,
        hasCheckInQuestion: Bool,
        emittedArtifactCount: Int,
        violations: [TurnComplianceViolation]
    ) {
        self.wordCount = wordCount
        self.wordFloor = wordFloor
        self.wordCeiling = wordCeiling
        self.hasCheckInQuestion = hasCheckInQuestion
        self.emittedArtifactCount = emittedArtifactCount
        self.violations = violations
    }

    /// `true` when zero hard pedagogical violations were detected.
    public var isCompliant: Bool {
        violations.isEmpty
    }

    /// `true` when the visible reply is non-empty and within `budget.maxWords`.
    public var withinWordCeiling: Bool {
        wordCount > 0 && wordCount <= wordCeiling
    }
}

/// Deterministic post-generation auditor verifying Cognitive Load ceilings,
/// active check-in presence, Dual Coding artifacts, and Hint Ladder non-spoiler rules.
public enum TurnComplianceAuditor {
    /// Explicit answer-revealing phrases forbidden on hint ladder rungs 1–3.
    private static let spoilerPhrases: [String] = [
        "the final answer is",
        "the correct answer is",
        "the answer is",
        "the full solution is",
        "the complete solution is",
        "the solution is",
        "here is the full solution",
        "here's the full solution",
        "here is the complete solution",
        "here's the complete solution",
        "here is the solution",
        "here's the solution",
        "here is the fixed code",
        "here's the fixed code",
        "the exact output is",
        "the final output is",
        "full worked solution"
    ]

    /// Audits a tutor reply against its validated ``PedagogicalState``, emitted dual-coding artifacts, and ``TurnBudget``.
    public static func audit(
        replyText: String,
        emittedArtifactCount: Int,
        state: PedagogicalState,
        budget: TurnBudget
    ) -> TurnComplianceReport {
        audit(
            replyText: replyText,
            emittedArtifactCount: emittedArtifactCount,
            phase: state.phase,
            hintRung: state.hintRung,
            budget: budget
        )
    }

    /// Audits a tutor reply against its active phase, hint rung, emitted dual-coding artifacts, and ``TurnBudget``.
    public static func audit(
        replyText: String,
        emittedArtifactCount: Int,
        phase: PedagogicalPhase,
        hintRung: Int,
        budget: TurnBudget
    ) -> TurnComplianceReport {
        let visibleText = stripThinkingBlocks(from: replyText)
        let wordCount = countWords(in: visibleText)
        let hasQuestion = containsCheckInQuestion(in: visibleText)

        var violations: [TurnComplianceViolation] = []

        if wordCount == 0 {
            violations.append(.emptyReply)
        } else if wordCount > budget.maxWords {
            violations.append(.wordCeilingExceeded(actual: wordCount, maximum: budget.maxWords))
        }

        if budget.requiresCheckInQuestion && !hasQuestion {
            violations.append(.missingCheckInQuestion)
        }

        if budget.requiresVisualArtifact && emittedArtifactCount < 1 {
            violations.append(.missingVisualArtifact)
        }

        if phase == .hintLadder {
            // Clamp raw hintRung into 1...4 so passing 0 or out-of-range values
            // can never silently bypass spoiler detection.
            let clampedRungRaw = min(
                max(hintRung, HintRung.rung1ConceptualNudge.rawValue),
                HintRung.rung4WorkedSolutionAndTransfer.rawValue
            )
            if let rung = HintRung(rawValue: clampedRungRaw),
               !rung.allowsFinalSolutionReveal,
               let matchedPhrase = detectSpoilerPhrase(in: visibleText) {
                violations.append(.hintLadderSpoiler(rung: rung, matchedPhrase: matchedPhrase))
            }
        }

        return TurnComplianceReport(
            wordCount: wordCount,
            wordFloor: budget.minWords,
            wordCeiling: budget.maxWords,
            hasCheckInQuestion: hasQuestion,
            emittedArtifactCount: max(emittedArtifactCount, 0),
            violations: violations
        )
    }

    // MARK: - Text Inspection Helpers

    /// Removes `<think>...</think>` blocks—including Qwen 3.5 pre-filled `<think>\n` outputs
    /// that begin mid-thought and emit a leading `</think>`—replacing each stripped span with
    /// a space so adjacent words never concatenate.
    private static func stripThinkingBlocks(from text: String) -> String {
        var result = text

        if let firstClose = result.range(of: "</think>", options: .caseInsensitive) {
            let firstOpen = result.range(of: "<think>", options: .caseInsensitive)
            if firstOpen == nil || firstClose.lowerBound < firstOpen!.lowerBound {
                result.replaceSubrange(result.startIndex..<firstClose.upperBound, with: " ")
            }
        }

        while let openRange = result.range(of: "<think>", options: .caseInsensitive) {
            if let closeRange = result.range(
                of: "</think>",
                options: .caseInsensitive,
                range: openRange.upperBound..<result.endIndex
            ) {
                result.replaceSubrange(openRange.lowerBound..<closeRange.upperBound, with: " ")
            } else {
                // Unclosed thinking block: exclude everything from `<think>` onward from visible prose.
                result.replaceSubrange(openRange.lowerBound..<result.endIndex, with: " ")
            }
        }
        return result.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private static func countWords(in text: String) -> Int {
        text.split { $0.isWhitespace || $0.isNewline }.count
    }

    /// Checks for a question mark in visible prose outside fenced code blocks, inline code spans, and URLs.
    private static func containsCheckInQuestion(in visibleText: String) -> Bool {
        let withoutCodeFences = stripFencedCodeBlocks(from: visibleText)
        let withoutInlineCode = stripInlineCodeSpans(from: withoutCodeFences)
        let tokens = withoutInlineCode.split { $0.isWhitespace || $0.isNewline }
        for token in tokens {
            let lower = token.lowercased()
            if lower.contains("http://") || lower.contains("https://") {
                continue
            }
            if token.contains("?") || token.contains("？") {
                return true
            }
        }
        return false
    }

    /// CommonMark-accurate fenced code block stripper matching fence character (` or ~),
    /// fence length (>= 3), valid opening info string, and empty trailing closing fence.
    private static func stripFencedCodeBlocks(from text: String) -> String {
        var lines: [Substring] = []
        var activeFence: (character: Character, length: Int)? = nil

        for line in text.split(separator: "\n", omittingEmptySubsequences: false) {
            let strippedIndent = dropUpToThreeLeadingSpaces(from: line)

            if let fence = activeFence {
                if isClosingFence(strippedIndent, matching: fence.character, minimumLength: fence.length) {
                    activeFence = nil
                }
                continue
            }

            if let opened = parseOpeningFence(strippedIndent) {
                activeFence = opened
                continue
            }

            lines.append(line)
        }
        return lines.joined(separator: "\n")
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

    private static func parseOpeningFence(_ line: Substring) -> (character: Character, length: Int)? {
        guard let first = line.first, first == "`" || first == "~" else {
            return nil
        }
        var index = line.startIndex
        var count = 0
        while index < line.endIndex && line[index] == first {
            index = line.index(after: index)
            count += 1
        }
        guard count >= 3 else {
            return nil
        }
        let infoString = line[index...]
        // Per CommonMark, backtick fence info strings may not contain backtick characters.
        if first == "`" && infoString.contains("`") {
            return nil
        }
        return (first, count)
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
        guard count >= minimumLength else {
            return false
        }
        return line[index...].allSatisfy { $0 == " " || $0 == "\t" || $0 == "\r" }
    }

    /// CommonMark-accurate inline code span stripper: an opening run of N backticks closes
    /// only on an exact run of N backticks, and unmatched backtick runs remain literal prose.
    private static func stripInlineCodeSpans(from text: String) -> String {
        var result = ""
        result.reserveCapacity(text.count)
        var index = text.startIndex

        while index < text.endIndex {
            if text[index] == "`" {
                let openStart = index
                var openEnd = index
                var tickCount = 0
                while openEnd < text.endIndex && text[openEnd] == "`" {
                    openEnd = text.index(after: openEnd)
                    tickCount += 1
                }

                // Search for the next exact run of `tickCount` backticks.
                var scan = openEnd
                var closingEnd: String.Index? = nil
                while scan < text.endIndex {
                    if text[scan] == "`" {
                        var runEnd = scan
                        var runCount = 0
                        while runEnd < text.endIndex && text[runEnd] == "`" {
                            runEnd = text.index(after: runEnd)
                            runCount += 1
                        }
                        if runCount == tickCount {
                            closingEnd = runEnd
                            break
                        }
                        scan = runEnd
                    } else {
                        scan = text.index(after: scan)
                    }
                }

                if let closingEnd {
                    result.append(" ")
                    index = closingEnd
                } else {
                    // Unmatched backtick run: keep verbatim as literal prose.
                    result.append(contentsOf: text[openStart..<openEnd])
                    index = openEnd
                }
            } else {
                result.append(text[index])
                index = text.index(after: index)
            }
        }
        return result
    }

    private static func detectSpoilerPhrase(in visibleText: String) -> String? {
        let normalized = visibleText
            .lowercased()
            .replacingOccurrences(of: "’", with: "'")
            .split { $0.isWhitespace || $0.isNewline }
            .joined(separator: " ")

        for phrase in spoilerPhrases where containsPhrase(normalized, phrase: phrase) {
            return phrase
        }
        return nil
    }

    /// Ensures phrase matching respects word boundaries so substrings never falsely trigger.
    private static func containsPhrase(_ haystack: String, phrase: String) -> Bool {
        var searchStart = haystack.startIndex
        while let range = haystack.range(of: phrase, range: searchStart..<haystack.endIndex) {
            let leftOK: Bool = if range.lowerBound == haystack.startIndex {
                true
            } else {
                !haystack[haystack.index(before: range.lowerBound)].isLetter
            }
            let rightOK: Bool = if range.upperBound == haystack.endIndex {
                true
            } else {
                !haystack[range.upperBound].isLetter
            }
            if leftOK && rightOK {
                return true
            }
            searchStart = range.upperBound
        }
        return false
    }
}
