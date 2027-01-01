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
    @State private var isShowingModelSetupSheet = false
    @State private var newSessionTopic = ""

    public init(model: TutorWorkspaceModel) {
        self.model = model
    }

    public var body: some View {
        VStack(spacing: 0) {
            sessionControlBar

            Divider()

            if !model.isActiveModelCached || model.downloadingPreset != nil {
                ModelSetupBannerView(model: model) {
                    isShowingModelSetupSheet = true
                }
            }

            if let persistenceWarning = model.persistenceWarning {
                HStack(spacing: 8) {
                    Label(persistenceWarning, systemImage: "externaldrive.badge.exclamationmark")
                        .font(.caption)
                        .foregroundStyle(.orange)
                    Spacer()
                }
                .padding(.horizontal, 14)
                .padding(.vertical, 8)
                .background(Color.orange.opacity(0.12))
            }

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
        .sheet(isPresented: $isShowingModelSetupSheet) {
            ModelSetupSheetView(model: model)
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

            Picker("Cognitive Load", selection: $model.cognitiveBudgetBindingValue) {
                Text("Short").tag(EndymionMemory.CognitiveBudget.short)
                Text("Deep").tag(EndymionMemory.CognitiveBudget.deepFocus)
            }
            .pickerStyle(.segmented)
            .labelsHidden()
            .frame(width: 132)
            .help("Cognitive load chunk budget: Short (~100 words) vs. Deep Focus")

            if let customPath = model.customLocalModelPath {
                Button {
                    isShowingModelSetupSheet = true
                } label: {
                    Label(
                        URL(fileURLWithPath: customPath).lastPathComponent,
                        systemImage: "folder.badge.gearshape"
                    )
                    .lineLimit(1)
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .help("Active local fused/quantized checkpoint. Click to manage models.")
            } else {
                Picker("Model Preset", selection: $model.modelPresetBindingValue) {
                    ForEach(model.availableModelPresets) { preset in
                        Text(preset.shortLabel).tag(preset)
                    }
                }
                .pickerStyle(.menu)
                .labelsHidden()
                .frame(width: 128)
                .help("Select active Qwen 3.5 model preset compatible with this Mac's unified memory")
            }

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
            .onChange(of: model.isSending) { _, sending in
                if sending {
                    withAnimation {
                        proxy.scrollTo("streaming-turn", anchor: .bottom)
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
        let draft = composerText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !draft.isEmpty, !model.isSending else { return }
        composerText = ""
        Task {
            do {
                _ = try await model.sendMessage(draft)
            } catch is CancellationError {
                // Deliberate session/model reset cancelled this send; do not restore stale draft.
            } catch {
                // Preserve user's text on error so they never lose a typed explanation.
                if composerText.isEmpty {
                    composerText = draft
                }
            }
        }
    }

    private func saveGoldTurn(turnID: String, editedContent: String?) {
        do {
            try model.markGoldTurn(turnID: turnID, editedContent: editedContent)
        } catch {
            model.reportError("Could not save Gold turn: \(error.localizedDescription)")
        }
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
            do {
                _ = try await model.startNewSession(topicGoal: goal)
            } catch {
                model.reportError(error.localizedDescription)
            }
        }
    }
}

/// Isolated banner leaf view so live `model.downloadProgress` ticks never invalidate `TutorConversationView.body`.
private struct ModelSetupBannerView: View {
    let model: TutorWorkspaceModel
    let onOpenSetup: () -> Void

    var body: some View {
        HStack(spacing: 10) {
            if let downloadingPreset = model.downloadingPreset {
                Image(systemName: "arrow.down.circle.fill")
                    .foregroundStyle(.tint)
                Text("Downloading \(downloadingPreset.shortLabel)…")
                    .font(.caption.weight(.medium))
                ProgressView("Downloading \(downloadingPreset.shortLabel)", value: model.downloadProgress)
                    .progressViewStyle(.linear)
                    .labelsHidden()
                    .frame(maxWidth: 160)
                Text("\(Int((model.downloadProgress * 100).rounded()))%")
                    .font(.caption.monospacedDigit())
                    .foregroundStyle(.secondary)
                Spacer()
                Button("Cancel", role: .cancel, action: model.cancelModelDownload)
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                Button("Setup & Download Model…", action: onOpenSetup)
                    .buttonStyle(.bordered)
                    .controlSize(.small)
            } else {
                Label(
                    "\(activeModelLabel) is not cached locally yet. Download once or select a local fused checkpoint.",
                    systemImage: "arrow.down.circle"
                )
                .font(.caption)
                .foregroundStyle(.secondary)
                .lineLimit(1)
                Spacer()
                Button("Setup & Download Model…", systemImage: "cpu", action: onOpenSetup)
                    .buttonStyle(.borderedProminent)
                    .controlSize(.small)
            }
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 8)
        .background(Color.accentColor.opacity(0.08))
    }

    private var activeModelLabel: String {
        if let customPath = model.customLocalModelPath {
            return URL(fileURLWithPath: customPath).lastPathComponent
        }
        return model.selectedModelPreset.shortLabel
    }
}
