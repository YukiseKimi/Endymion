import SwiftUI

/// 1–3 learner confidence picker bar shown during check-in, warm-up, hint, repair, and transfer turns
/// to drive Butterfield & Metcalfe hypercorrection and calibration-bias tracking.
public struct ConfidencePickerBarView: View {
    @Binding public var selectedConfidence: Int?

    public init(selectedConfidence: Binding<Int?>) {
        self._selectedConfidence = selectedConfidence
    }

    public var body: some View {
        HStack(spacing: 8) {
            Label("Confidence before checking:", systemImage: "gauge.with.dots.needle.50percent")
                .font(.caption.weight(.medium))
                .foregroundStyle(.secondary)

            Spacer(minLength: 4)

            ForEach(ConfidenceLevel.allCases) { level in
                let isSelected = selectedConfidence == level.rawValue
                Button(level.label, systemImage: level.symbolName) {
                    toggleConfidence(level.rawValue)
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .tint(isSelected ? level.tintColor : .secondary)
                .accessibilityAddTraits(isSelected ? .isSelected : [])
                .help(level.helpText)
            }
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 8)
        .background(.quaternary.opacity(0.45), in: .rect(cornerRadius: 10))
    }

    private func toggleConfidence(_ value: Int) {
        if selectedConfidence == value {
            selectedConfidence = nil
        } else {
            selectedConfidence = value
        }
    }
}

private enum ConfidenceLevel: Int, CaseIterable, Identifiable {
    case low = 1
    case medium = 2
    case high = 3

    var id: Int { rawValue }

    var label: String {
        switch self {
        case .low: "1 · Guessing"
        case .medium: "2 · Somewhat Sure"
        case .high: "3 · Very Sure"
        }
    }

    var symbolName: String {
        switch self {
        case .low: "questionmark.circle"
        case .medium: "circle.lefthalf.filled"
        case .high: "checkmark.seal"
        }
    }

    var tintColor: Color {
        switch self {
        case .low: .orange
        case .medium: .blue
        case .high: .green
        }
    }

    var helpText: String {
        switch self {
        case .low: "Low confidence (guessing)"
        case .medium: "Medium confidence (fairly sure)"
        case .high: "High confidence (very sure — triggers hypercorrection contrast if wrong)"
        }
    }
}
