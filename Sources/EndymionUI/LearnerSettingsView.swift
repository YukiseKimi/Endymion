import AppKit
import EndymionInference
import EndymionMemory
import SwiftUI
import UniformTypeIdentifiers

/// macOS Settings view for editing `LearnerProfile` cognitive preferences and exporting Gold JSONL.
public struct LearnerSettingsView: View {
    @Bindable public var model: TutorWorkspaceModel

    @State private var anchorDomains: [String]
    @State private var newAnchorDomain = ""
    @State private var abstractionDirection: AbstractionDirection
    @State private var pacingMode: PacingMode
    @State private var depthTarget: DepthTarget
    @State private var cognitiveBudget: CognitiveBudget
    @State private var preferencesFeedback: String?
    @State private var exportFeedback: String?
    @State private var isShowingModelSetupSheet = false

    public init(model: TutorWorkspaceModel) {
        self.model = model
        let profile = model.learnerProfile
        self._anchorDomains = State(initialValue: profile.anchorDomains)
        self._abstractionDirection = State(initialValue: profile.abstractionDirection)
        self._pacingMode = State(initialValue: profile.pacingMode)
        self._depthTarget = State(initialValue: profile.depthTarget)
        self._cognitiveBudget = State(initialValue: profile.cognitiveBudget)
    }

    public var body: some View {
        Form {
            Section("Mental Anchor Domains") {
                HStack(spacing: 8) {
                    TextField("Add domain (e.g., Swift/iOS, Git, Relational SQL)", text: $newAnchorDomain)
                        .textFieldStyle(.roundedBorder)
                        .onSubmit(addAnchorDomain)

                    Button("Add", systemImage: "plus", action: addAnchorDomain)
                        .disabled(newAnchorDomain.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                }

                if anchorDomains.isEmpty {
                    Text("No anchor domains configured yet (Endymion will default to Everyday Systems).")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                } else {
                    ForEach(anchorDomains, id: \.self) { domain in
                        HStack {
                            Label(domain, systemImage: "link")
                            Spacer()
                            Button("Remove \(domain)", systemImage: "trash") {
                                removeAnchorDomain(domain)
                            }
                            .labelStyle(.iconOnly)
                            .buttonStyle(.borderless)
                            .foregroundStyle(.secondary)
                        }
                    }
                }
            }

            Section("Personalization Axes") {
                Picker("Abstraction Direction", selection: $abstractionDirection) {
                    Text("Bottom-Up (Code / Trace -> Theory)").tag(AbstractionDirection.bottomUp)
                    Text("Top-Down (Mental Model -> Code)").tag(AbstractionDirection.topDown)
                }

                Picker("Pacing & Friction", selection: $pacingMode) {
                    Text("Socratic (Frequent Checks + Hint Ladder)").tag(PacingMode.socratic)
                    Text("Guided (Balanced Chunks)").tag(PacingMode.guided)
                    Text("Rapid Review (High-Speed Recall)").tag(PacingMode.rapidReview)
                }

                Picker("Depth Target", selection: $depthTarget) {
                    Text("Practical Intuition").tag(DepthTarget.practicalIntuition)
                    Text("Engineering Implementation").tag(DepthTarget.engineeringImplementation)
                    Text("CS Rigor & Proofs").tag(DepthTarget.csRigorAndProofs)
                }

                Picker("Cognitive Budget", selection: $cognitiveBudget) {
                    Text("Short / Tired (~100 words/turn)").tag(CognitiveBudget.short)
                    Text("Deep Focus (Full Derivations & Traces)").tag(CognitiveBudget.deepFocus)
                }

                HStack {
                    if let preferencesFeedback {
                        Text(preferencesFeedback)
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                    Spacer()
                    Button("Save Preferences", systemImage: "checkmark.circle", action: saveProfile)
                        .buttonStyle(.borderedProminent)
                }
            }

            Section("Gold Sessions Dataset Export (Apache 2.0)") {
                HStack(spacing: 10) {
                    Button("Save Gold JSONL…", systemImage: "square.and.arrow.down", action: saveGoldJSONLToDisk)
                        .buttonStyle(.borderedProminent)

                    Button("Copy Gold JSONL", systemImage: "doc.on.doc", action: copyGoldJSONLToClipboard)
                        .buttonStyle(.bordered)
                }

                if let exportFeedback {
                    Text(exportFeedback)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            }

            Section("Hardware Profile & Local Models") {
                LabeledContent("Tier", value: model.hardwareProfile.tier.rawValue)
                LabeledContent(
                    "Physical RAM",
                    value: String(format: "%.1f GiB", model.hardwareProfile.physicalMemoryGiB)
                )
                LabeledContent("MLX Cache Limit", value: "\(model.hardwareProfile.mlxCacheLimitMiB) MiB")
                LabeledContent("Active Model", value: model.activeModelReference)
                LabeledContent("Cache Status", value: activeModelCacheSummary)

                Button("Manage Local Models & Adapters…", systemImage: "arrow.down.circle") {
                    isShowingModelSetupSheet = true
                }
                .buttonStyle(.bordered)
            }
        }
        .formStyle(.grouped)
        .frame(minWidth: 520, minHeight: 480)
        .onAppear {
            model.refreshModelCacheStatuses()
        }
        .onChange(of: model.learnerProfile) { _, updated in
            syncFromProfile(updated)
        }
        .sheet(isPresented: $isShowingModelSetupSheet) {
            ModelSetupSheetView(model: model)
        }
    }

    private var activeModelCacheSummary: String {
        switch model.activeModelCacheStatus {
        case .cached(_, let sizeBytes):
            return "Ready · \(ModelCacheStatus.formatByteCount(sizeBytes))"
        case .notCached:
            return "Not Downloaded"
        case .invalidLocalPath(let reason):
            return "Invalid (\(reason))"
        }
    }

    // MARK: - Actions

    private func addAnchorDomain() {
        let trimmed = newAnchorDomain.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        if !anchorDomains.contains(trimmed) {
            anchorDomains.append(trimmed)
        }
        newAnchorDomain = ""
        saveProfile()
    }

    private func removeAnchorDomain(_ domain: String) {
        anchorDomains.removeAll { $0 == domain }
        saveProfile()
    }

    private func saveProfile() {
        var updated = model.learnerProfile
        updated.anchorDomains = anchorDomains
        updated.abstractionDirection = abstractionDirection
        updated.pacingMode = pacingMode
        updated.depthTarget = depthTarget
        updated.cognitiveBudget = cognitiveBudget
        do {
            try model.updateLearnerProfile(updated)
            preferencesFeedback = "Saved learner preferences."
        } catch {
            preferencesFeedback = "Failed to save preferences: \(error.localizedDescription)"
        }
    }

    private func copyGoldJSONLToClipboard() {
        do {
            let jsonl = try model.exportGoldJSONL()
            if jsonl.isEmpty {
                exportFeedback = "No Gold turns marked yet. Star an assistant reply first."
                return
            }
            NSPasteboard.general.clearContents()
            NSPasteboard.general.setString(jsonl, forType: .string)
            let count = jsonl.split(separator: "\n").count
            exportFeedback = "Copied \(count) Gold session(s) to clipboard."
        } catch {
            exportFeedback = "Export failed: \(error.localizedDescription)"
        }
    }

    private func saveGoldJSONLToDisk() {
        do {
            let jsonl = try model.exportGoldJSONL()
            if jsonl.isEmpty {
                exportFeedback = "No Gold turns marked yet. Star an assistant reply first."
                return
            }

            let panel = NSSavePanel()
            panel.nameFieldStringValue = "endymion-gold-sessions.jsonl"
            panel.allowedContentTypes = [UTType(filenameExtension: "jsonl") ?? .plainText]
            panel.canCreateDirectories = true

            if panel.runModal() == .OK, let targetURL = panel.url {
                try jsonl.write(to: targetURL, atomically: true, encoding: .utf8)
                let count = jsonl.split(separator: "\n").count
                exportFeedback = "Exported \(count) Gold session(s) to \(targetURL.lastPathComponent)."
            }
        } catch {
            exportFeedback = "Export failed: \(error.localizedDescription)"
        }
    }

    private func syncFromProfile(_ profile: LearnerProfile) {
        anchorDomains = profile.anchorDomains
        abstractionDirection = profile.abstractionDirection
        pacingMode = profile.pacingMode
        depthTarget = profile.depthTarget
        cognitiveBudget = profile.cognitiveBudget
    }
}
