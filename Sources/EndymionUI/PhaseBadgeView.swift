import EndymionPedagogy
import SwiftUI

/// Compact pill badge displaying the active `PedagogicalPhase` of a tutoring session or turn.
public struct PhaseBadgeView: View {
    public let phase: PedagogicalPhase

    public init(phase: PedagogicalPhase) {
        self.phase = phase
    }

    public var body: some View {
        Label(phase.displayName, systemImage: symbolName)
            .font(.caption.weight(.semibold))
            .padding(.horizontal, 10)
            .padding(.vertical, 4)
            .foregroundStyle(accentColor)
            .background(accentColor.opacity(0.14), in: .capsule)
            .accessibilityLabel("Pedagogical phase: \(phase.displayName)")
    }

    private var symbolName: String {
        switch phase {
        case .warmUpReview: "clock.arrow.circlepath"
        case .diagnosePrior: "stethoscope"
        case .intuitionAndAnchor: "lightbulb"
        case .concreteTrace: "list.number"
        case .activeCheck: "checkmark.bubble"
        case .hintLadder: "stairs"
        case .repairMisconception: "wrench.and.screwdriver"
        case .formalizeAndName: "text.book.closed"
        case .transferChallenge: "arrow.triangle.branch"
        case .consolidate: "seal.fill"
        }
    }

    private var accentColor: Color {
        switch phase {
        case .warmUpReview: .orange
        case .diagnosePrior: .teal
        case .intuitionAndAnchor: .blue
        case .concreteTrace: .indigo
        case .activeCheck: .purple
        case .hintLadder: .yellow
        case .repairMisconception: .red
        case .formalizeAndName: .cyan
        case .transferChallenge: .mint
        case .consolidate: .green
        }
    }
}
