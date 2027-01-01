import SwiftUI

/// Modal editor allowing the learner to promote an assistant turn to a Gold training example
/// with optional human-edited phrasing for 2x-weighted offline `mlx-lm` LoRA training.
public struct GoldTurnEditorSheet: View {
    public let message: TutorMessage
    public let onSave: (String?) -> Void

    @Environment(\.dismiss) private var dismiss
    @State private var editedDraft: String
    @State private var includeCustomEdit: Bool

    public init(
        message: TutorMessage,
        onSave: @escaping (String?) -> Void
    ) {
        self.message = message
        self.onSave = onSave
        let existingEdit = message.editedGoldContent
        self._editedDraft = State(initialValue: existingEdit ?? message.content)
        self._includeCustomEdit = State(initialValue: existingEdit != nil)
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack {
                Label("Mark / Edit Gold Turn", systemImage: "star.fill")
                    .font(.headline)
                    .foregroundStyle(.yellow)
                Spacer()
                if let phase = message.phase {
                    PhaseBadgeView(phase: phase)
                }
            }

            Text("Promote this assistant response to your Gold Sessions dataset for offline Qwen 3.5 LoRA training. You can keep the original text or tighten it to match how you learn best.")
                .font(.callout)
                .foregroundStyle(.secondary)

            Toggle("Save custom edited gold response", isOn: $includeCustomEdit)
                .toggleStyle(.checkbox)

            if includeCustomEdit {
                TextEditor(text: $editedDraft)
                    .font(.body)
                    .padding(6)
                    .frame(minHeight: 150, idealHeight: 200, maxHeight: 260)
                    .background(.background, in: .rect(cornerRadius: 8))
                    .overlay {
                        RoundedRectangle(cornerRadius: 8)
                            .strokeBorder(Color.secondary.opacity(0.3), lineWidth: 1)
                    }
            } else {
                ScrollView {
                    Text(message.content)
                        .font(.body)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .textSelection(.enabled)
                        .padding(10)
                }
                .frame(minHeight: 120, maxHeight: 220)
                .background(.quaternary.opacity(0.4), in: .rect(cornerRadius: 8))
            }

            HStack {
                Button("Cancel", role: .cancel, action: cancelEdit)
                Spacer()
                Button("Save Gold Turn", systemImage: "star.fill", action: commitSave)
                    .buttonStyle(.borderedProminent)
                    .disabled(includeCustomEdit && editedDraft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
            }
        }
        .padding(20)
        .frame(minWidth: 480, idealWidth: 540)
    }

    private func cancelEdit() {
        dismiss()
    }

    private func commitSave() {
        let trimmed = editedDraft.trimmingCharacters(in: .whitespacesAndNewlines)
        let customEdit: String? = includeCustomEdit && trimmed != message.content ? trimmed : nil
        onSave(customEdit)
        dismiss()
    }
}
