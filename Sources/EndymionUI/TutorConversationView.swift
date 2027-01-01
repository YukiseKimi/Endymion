import EndymionMemory
import EndymionPedagogy
import SwiftUI

/// Center workspace pane hosting the focused tutor chat, cognitive load & model controls,
/// 1–3 confidence picker, Gold-turn editor sheet, and message composer.
public struct TutorConversationView: View {
    @Bindable public var model: TutorWorkspaceModel

    @State private var composerText = ""
    @State private var goldEditorTarget: TutorMessage?
    @State private var isShowingNewSessionSheet = false
    @State private var newSessionTopic = ""
    @State private var selectedBudget: EndymionMemory.CognitiveBudget
    @State private var selectedPreset: ModelPreset

    public init(model: TutorWorkspaceModel) {
        self.model = model
        self._selectedBudget = State(initialValue: model.cognitiveBudget)
        self._selectedPreset = State(initialValue: model.selectedModelPreset)
    }

    public var body: some View {
        VStack(spacing: 0) {
            sessionControlBar

            Divider()

            if let errorMessage = model.errorMessage {
                HStack(spacing: 8) {
                    Label(errorMessage, systemImage: "exclamationmark.triangle.fill")
                        .font(.caption)
                        .foregroundStyle(.red)
                    Spacer()
                    Button("Dismiss", systemImage: "xmark", action: model.clearError)
                        .buttonStyle(.borderless)
                        .controlSize(.small)
                }
                .padding(.horizontal, 14)
                .padding(.vertical, 8)
                .background(Color.red.opacity(0.1))
            }

            conversationScrollArea

            Divider()

            composerArea
        }
        .frame(minWidth: 420)
        .sheet(item: $goldEditorTarget) { message in
            GoldTurnEditorSheet(message: message) { editedContent in
                saveGoldTurn(turnID: message.turnID, editedContent: editedContent)
            }
        }
        .sheet(isPresented: $isShowingNewSessionSheet) {
            newSessionSheet
        }
        .onChange(of: selectedBudget) { _, newValue in
            try? model.setCognitiveBudget(newValue)
        }
        .onChange(of: model.cognitiveBudget) { _, newValue in
            if selectedBudget != newValue {
                selectedBudget = newValue
            }
        }
        .onChange(of: selectedPreset) { _, newValue in
            model.selectModelPreset(newValue)
        }
        .onChange(of: model.selectedModelPreset) { _, newValue in
            if selectedPreset != newValue {
                selectedPreset = newValue
            }
        }
    }

    private var sessionControlBar: some View {
        HStack(spacing: 12) {
            VStack(alignment: .leading, spacing: 2) {
                Text(model.activeSession?.topicGoal ?? "New Tutoring Session")
                    .font(.headline)
                    .lineLimit(1)

                HStack(spacing: 8) {
                    PhaseBadgeView(phase: model.activePhase)
                    if model.memoryPressureLevel != .normal {
                        Label(
                            "Memory \(model.memoryPressureLevel == .critical ? "Critical" : "Warning")",
                            systemImage: "memorychip.fill"
                        )
                        .font(.caption2.weight(.semibold))
                        .foregroundStyle(model.memoryPressureLevel == .critical ? .red : .orange)
                    }
                }
            }

            Spacer(minLength: 8)

            Picker("Cognitive Load", selection: $selectedBudget) {
                Text("Short").tag(EndymionMemory.CognitiveBudget.short)
                Text("Deep").tag(EndymionMemory.CognitiveBudget.deepFocus)
            }
            .pickerStyle(.segmented)
            .labelsHidden()
            .frame(width: 132)
            .help("Cognitive load chunk budget: Short (~100 words) vs. Deep Focus")

            Picker("Model Preset", selection: $selectedPreset) {
                ForEach(ModelPreset.allCases) { preset in
                    Text(preset.shortLabel).tag(preset)
                }
            }
            .pickerStyle(.menu)
            .labelsHidden()
            .frame(width: 128)
            .help("Select active Qwen 3.5 model preset")

            Button("New Session", systemImage: "plus.bubble", action: openNewSessionSheet)
                .buttonStyle(.bordered)
                .controlSize(.small)
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 10)
    }

    private var conversationScrollArea: some View {
        ScrollViewReader { proxy in
            ScrollView {
                LazyVStack(alignment: .leading, spacing: 12) {
                    if model.messages.isEmpty && !model.isSending {
                        ContentUnavailableView(
                            "Ready to Learn",
                            systemImage: "brain.head.profile",
                            description: Text("Ask a question, pick a concept from the mastery tree, or start an FSRS warm-up review.")
                        )
                        .padding(.top, 48)
                    }

                    ForEach(model.messages) { message in
                        MessageBubbleView(
                            message: message,
                            onEditGold: { target in
                                goldEditorTarget = target
                            },
                            onFocusArtifacts: { turnID in
                                model.focusArtifacts(forTurnID: turnID)
                            }
                        )
                        .id(message.id)
                    }

                    if model.isSending {
                        streamingTurnPreview
                            .id("streaming-turn")
                    }
                }
                .padding(14)
            }
            .onChange(of: model.messages.count) { _, _ in
                if let lastID = model.messages.last?.id {
                    withAnimation {
                        proxy.scrollTo(lastID, anchor: .bottom)
                    }
                }
            }
        }
    }

    private var streamingTurnPreview: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 8) {
                ProgressView()
                    .controlSize(.small)
                Text(model.streamingReasoningText.isEmpty ? "Endymion is responding…" : "Thinking…")
                    .font(.caption.weight(.medium))
                    .foregroundStyle(.secondary)
            }

            if !model.streamingAnswerText.isEmpty {
                Text(model.streamingAnswerText)
                    .font(.body)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
        }
        .padding(12)
        .background(Color.secondary.opacity(0.08), in: .rect(cornerRadius: 12))
    }

    private var composerArea: some View {
        VStack(spacing: 8) {
            if model.shouldShowConfidencePicker {
                ConfidencePickerBarView(selectedConfidence: $model.selectedConfidence)
            }

            HStack(alignment: .bottom, spacing: 8) {
                TextField(
                    "Ask a concept, predict an outcome, or explain in your own words…",
                    text: $composerText,
                    axis: .vertical
                )
                .lineLimit(1...5)
                .textFieldStyle(.roundedBorder)
                .onSubmit(sendCurrentMessage)

                Button("Send", systemImage: "arrow.up.circle.fill", action: sendCurrentMessage)
                    .buttonStyle(.borderedProminent)
                    .disabled(model.isSending || composerText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
            }
        }
        .padding(12)
    }

    private var newSessionSheet: some View {
        VStack(alignment: .leading, spacing: 14) {
            Text("Start New Study Session")
                .font(.headline)

            TextField("Topic goal (e.g., CPU Cache False Sharing, Raft Consensus)", text: $newSessionTopic)
                .textFieldStyle(.roundedBorder)
                .onSubmit(createSessionFromSheet)

            HStack {
                Button("Cancel", role: .cancel, action: closeNewSessionSheet)
                Spacer()
                Button("Start Session", systemImage: "play.fill", action: createSessionFromSheet)
                    .buttonStyle(.borderedProminent)
                    .disabled(newSessionTopic.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
            }
        }
        .padding(20)
        .frame(width: 420)
    }

    // MARK: - Actions

    private func sendCurrentMessage() {
        let trimmed = composerText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, !model.isSending else { return }
        composerText = ""
        Task {
            _ = try? await model.sendMessage(trimmed)
        }
    }

    private func saveGoldTurn(turnID: String, editedContent: String?) {
        try? model.markGoldTurn(turnID: turnID, editedContent: editedContent)
    }

    private func openNewSessionSheet() {
        newSessionTopic = ""
        isShowingNewSessionSheet = true
    }

    private func closeNewSessionSheet() {
        isShowingNewSessionSheet = false
    }

    private func createSessionFromSheet() {
        let goal = newSessionTopic.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !goal.isEmpty else { return }
        isShowingNewSessionSheet = false
        Task {
            _ = try? await model.startNewSession(topicGoal: goal)
        }
    }
}
