import EndymionMemory
import SwiftUI

/// Renders one persisted learner or assistant conversation turn with Gold-turn promotion
/// and Dual-Coding Canvas jump links.
public struct MessageBubbleView: View {
    public let message: TutorMessage
    public let onEditGold: (TutorMessage) -> Void
    public let onFocusArtifacts: (String) -> Void

    public init(
        message: TutorMessage,
        onEditGold: @escaping (TutorMessage) -> Void,
        onFocusArtifacts: @escaping (String) -> Void
    ) {
        self.message = message
        self.onEditGold = onEditGold
        self.onFocusArtifacts = onFocusArtifacts
    }

    public var body: some View {
        HStack {
            if message.role == .user {
                Spacer(minLength: 48)
            }

            VStack(alignment: .leading, spacing: 8) {
                headerRow

                Text(message.displayedContent)
                    .font(.body)
                    .textSelection(.enabled)
                    .frame(maxWidth: .infinity, alignment: .leading)

                if message.isGoldExample && message.editedGoldContent != nil {
                    Label("Edited Gold Turn saved", systemImage: "pencil.and.outline")
                        .font(.caption2.weight(.medium))
                        .foregroundStyle(.yellow)
                }

                if !message.visualArtifacts.isEmpty {
                    Button(
                        "Inspect \(message.visualArtifacts.count) Visual Artifact(s) on Canvas",
                        systemImage: "rectangle.split.2x1",
                        action: focusTurnArtifacts
                    )
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                }

                if let telemetry = message.telemetry, telemetry.generatedTokens > 0 {
                    HStack(spacing: 10) {
                        Text("\(telemetry.generatedTokens) tok")
                        if telemetry.generationTokensPerSecond > 0 {
                            Text(String(format: "%.1f tok/s", telemetry.generationTokensPerSecond))
                        }
                        if telemetry.prefixSnapshotReused {
                            Label("Prefix Cache Hit", systemImage: "bolt.fill")
                        }
                    }
                    .font(.caption2)
                    .foregroundStyle(.secondary)
                }
            }
            .padding(12)
            .background(bubbleBackground, in: .rect(cornerRadius: 12))
            .overlay {
                RoundedRectangle(cornerRadius: 12)
                    .strokeBorder(borderColor, lineWidth: 1)
            }

            if message.role != .user {
                Spacer(minLength: 32)
            }
        }
    }

    private var headerRow: some View {
        HStack(spacing: 8) {
            Text(message.role == .user ? "You" : "Endymion")
                .font(.caption.weight(.semibold))
                .foregroundStyle(message.role == .user ? .blue : .primary)

            if let phase = message.phase, message.role == .assistant {
                PhaseBadgeView(phase: phase)
            }

            Spacer()

            if message.role == .assistant {
                Button(
                    message.isGoldExample ? "Edit Gold Turn" : "Mark / Edit Gold Turn",
                    systemImage: message.isGoldExample ? "star.fill" : "star",
                    action: triggerEditGold
                )
                .labelStyle(.titleAndIcon)
                .buttonStyle(.borderless)
                .controlSize(.small)
                .foregroundStyle(message.isGoldExample ? .yellow : .secondary)
                .help("Mark or edit this turn as a Gold training example")
            }
        }
    }

    private var bubbleBackground: Color {
        switch message.role {
        case .user:
            return Color.accentColor.opacity(0.12)
        case .assistant:
            return Color.secondary.opacity(0.08)
        case .system, .tool:
            return Color.secondary.opacity(0.05)
        }
    }

    private var borderColor: Color {
        if message.isGoldExample {
            return Color.yellow.opacity(0.65)
        }
        return Color.secondary.opacity(0.18)
    }

    private func triggerEditGold() {
        onEditGold(message)
    }

    private func focusTurnArtifacts() {
        onFocusArtifacts(message.turnID)
    }
}
