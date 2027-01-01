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
        let isOverloaded = preferences.cognitiveBudget == .shortTired || state.consecutiveErrors >= 1
        let isHighMastery = !isOverloaded && mastery >= expertiseReversalMasteryThreshold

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

        if phase == .hintLadder,
           let rung = HintRung(rawValue: hintRung),
           !rung.allowsFinalSolutionReveal,
           let matchedPhrase = detectSpoilerPhrase(in: visibleText) {
            violations.append(.hintLadderSpoiler(rung: rung, matchedPhrase: matchedPhrase))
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

    /// Removes `<think>...</think>` blocks so internal model reasoning never distorts
    /// visible word counts or question detection.
    private static func stripThinkingBlocks(from text: String) -> String {
        var result = text
        while let openRange = result.range(of: "<think>", options: .caseInsensitive) {
            if let closeRange = result.range(
                of: "</think>",
                options: .caseInsensitive,
                range: openRange.upperBound..<result.endIndex
            ) {
                result.removeSubrange(openRange.lowerBound..<closeRange.upperBound)
            } else {
                // Unclosed thinking block: exclude everything from `<think>` onward from visible prose.
                result.removeSubrange(openRange.lowerBound..<result.endIndex)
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

    private static func stripFencedCodeBlocks(from text: String) -> String {
        var lines: [Substring] = []
        var insideFence = false
        for line in text.split(separator: "\n", omittingEmptySubsequences: false) {
            let trimmed = line.trimmingCharacters(in: .whitespaces)
            if trimmed.hasPrefix("```") || trimmed.hasPrefix("~~~") {
                insideFence.toggle()
                continue
            }
            if !insideFence {
                lines.append(line)
            }
        }
        return lines.joined(separator: "\n")
    }

    private static func stripInlineCodeSpans(from text: String) -> String {
        var result = ""
        result.reserveCapacity(text.count)
        var insideBackticks = false
        for character in text {
            if character == "`" {
                insideBackticks.toggle()
                continue
            }
            if !insideBackticks {
                result.append(character)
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
