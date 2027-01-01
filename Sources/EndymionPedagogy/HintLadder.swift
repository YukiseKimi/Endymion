import Foundation

/// The four graduated scaffolding rungs applied when a learner answers incorrectly
/// or requests help during an active check or transfer challenge.
///
/// Implements Vygotsky's Zone of Proximal Development and Bjork's Desirable Difficulties:
/// rungs 1–3 strictly forbid revealing the final answer so the learner performs the
/// retrieval/reasoning step; rung 4 provides a worked solution paired with a mandatory
/// follow-up transfer check.
public enum HintRung: Int, Sendable, Equatable, Hashable, Codable, CaseIterable, Comparable {
    /// Rung 1: High-level conceptual nudge pointing attention toward the relevant invariant.
    case rung1ConceptualNudge = 1
    /// Rung 2: Bridge to one of the learner's known anchor domains (and name where the analogy breaks).
    case rung2Analogy = 2
    /// Rung 3: Walk through a partial concrete trace leaving the pivotal step blank for the learner.
    case rung3PartialTrace = 3
    /// Rung 4: Reveal the full worked solution AND pose a fresh transfer check to confirm understanding.
    case rung4WorkedSolutionAndTransfer = 4

    public static func < (lhs: HintRung, rhs: HintRung) -> Bool {
        lhs.rawValue < rhs.rawValue
    }

    /// Whether this rung is permitted to reveal the final solution.
    /// Strictly `false` on rungs 1–3; `true` only on rung 4.
    public var allowsFinalSolutionReveal: Bool {
        self == .rung4WorkedSolutionAndTransfer
    }

    /// Whether delivering this rung requires an explicit follow-up transfer check
    /// before locking formalization.
    public var requiresFollowUpTransferCheck: Bool {
        self == .rung4WorkedSolutionAndTransfer
    }

    /// Next rung in the ladder, or `nil` when already at rung 4.
    public var next: HintRung? {
        HintRung(rawValue: rawValue + 1)
    }

    /// Structured tutoring instructions and constraints for this rung.
    public var guidance: HintGuidance {
        HintLadder.guidance(for: self)
    }
}

/// Actionable tutoring prompt rules and hard prohibitions for a specific hint rung.
public struct HintGuidance: Sendable, Equatable {
    public let rung: HintRung
    public let label: String
    public let allowsFinalSolutionReveal: Bool
    public let requiresFollowUpTransferCheck: Bool
    public let tutorInstruction: String
    public let prohibitedBehaviors: [String]

    public init(
        rung: HintRung,
        label: String,
        allowsFinalSolutionReveal: Bool,
        requiresFollowUpTransferCheck: Bool,
        tutorInstruction: String,
        prohibitedBehaviors: [String]
    ) {
        self.rung = rung
        self.label = label
        self.allowsFinalSolutionReveal = allowsFinalSolutionReveal
        self.requiresFollowUpTransferCheck = requiresFollowUpTransferCheck
        self.tutorInstruction = tutorInstruction
        self.prohibitedBehaviors = prohibitedBehaviors
    }
}

/// Result of attempting to escalate the 4-rung hint ladder.
public enum HintEscalation: Sendable, Equatable, Hashable {
    /// Escalated to the specified rung.
    case advanced(HintRung)
    /// Rung 4 was already delivered; escalate to misconception diagnosis/repair.
    case exhausted(lastRung: HintRung)
}

/// Pure helpers managing the 4-rung Hint Ladder lifecycle and per-rung tutoring constraints.
public enum HintLadder {
    /// Sentinel integer value representing "not currently on the hint ladder".
    public static let inactiveRung: Int = 0

    /// Returns the starting rung when entering the hint ladder.
    public static func start() -> HintRung {
        .rung1ConceptualNudge
    }

    /// Pure reset helper returning the inactive rung value (`0`).
    public static func reset() -> Int {
        inactiveRung
    }

    /// Advances from the current rung (`nil` starts at rung 1; rung 4 exhausts the ladder).
    public static func escalate(from current: HintRung?) -> HintEscalation {
        guard let current else {
            return .advanced(.rung1ConceptualNudge)
        }
        if let next = current.next {
            return .advanced(next)
        }
        return .exhausted(lastRung: current)
    }

    /// Convenience overload operating on raw integer rung indices (`0...4`).
    public static func escalate(fromRawRung rawRung: Int) -> HintEscalation {
        if rawRung <= inactiveRung {
            return .advanced(.rung1ConceptualNudge)
        }
        guard let current = HintRung(rawValue: rawRung) else {
            return .exhausted(lastRung: .rung4WorkedSolutionAndTransfer)
        }
        return escalate(from: current)
    }

    /// Returns the explicit tutoring instruction and prohibitions for `rung`.
    public static func guidance(for rung: HintRung) -> HintGuidance {
        switch rung {
        case .rung1ConceptualNudge:
            HintGuidance(
                rung: rung,
                label: "Conceptual Nudge",
                allowsFinalSolutionReveal: false,
                requiresFollowUpTransferCheck: false,
                tutorInstruction: """
                    Ask one focused guiding question that points the learner toward the key invariant \
                    or constraint they overlooked. Keep it brief and let them reason to the answer.
                    """,
                prohibitedBehaviors: [
                    "Do NOT reveal the final answer or output.",
                    "Do NOT provide the completed solution or fixed code.",
                    "Do NOT re-lecture the entire concept from scratch."
                ]
            )

        case .rung2Analogy:
            HintGuidance(
                rung: rung,
                label: "Anchor Analogy",
                allowsFinalSolutionReveal: false,
                requiresFollowUpTransferCheck: false,
                tutorInstruction: """
                    Map the sticking point onto one of the learner's known anchor domains, explicitly \
                    note where the analogy breaks down, and ask the learner to re-attempt the question.
                    """,
                prohibitedBehaviors: [
                    "Do NOT reveal the final answer or output.",
                    "Do NOT hand over the full worked derivation or complete fixed code.",
                    "Do NOT leave the analogy uncalibrated without noting its boundary."
                ]
            )

        case .rung3PartialTrace:
            HintGuidance(
                rung: rung,
                label: "Partial Trace",
                allowsFinalSolutionReveal: false,
                requiresFollowUpTransferCheck: false,
                tutorInstruction: """
                    Walk through the first steps of a concrete trace or state table up to the pivotal \
                    decision point, leave the final step blank, and ask the learner to complete it.
                    """,
                prohibitedBehaviors: [
                    "Do NOT fill in the final step or reveal the final answer.",
                    "Do NOT output the complete solved snippet."
                ]
            )

        case .rung4WorkedSolutionAndTransfer:
            HintGuidance(
                rung: rung,
                label: "Worked Solution + Transfer Check",
                allowsFinalSolutionReveal: true,
                requiresFollowUpTransferCheck: true,
                tutorInstruction: """
                    Walk cleanly through the complete worked solution highlighting the exact turning point \
                    that resolves the block, then immediately pose a short, novel follow-up transfer check \
                    (changed parameters or edge case) to verify active reconstruction.
                    """,
                prohibitedBehaviors: [
                    "Do NOT end the turn without a novel follow-up transfer check question.",
                    "Do NOT advance directly to formalization before the learner passes the follow-up check."
                ]
            )
        }
    }
}
