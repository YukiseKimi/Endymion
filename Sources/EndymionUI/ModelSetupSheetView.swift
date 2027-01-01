import EndymionInference
import SwiftUI
import UniformTypeIdentifiers

/// First-launch and settings sheet for inspecting cached Qwen 3.5 presets, downloading
/// Hugging Face MLX models with live cancellation, and selecting local fused/4-bit checkpoints.
public struct ModelSetupSheetView: View {
    @Bindable public var model: TutorWorkspaceModel
    @Environment(\.dismiss) private var dismiss

    @State private var isImportingCheckpoint = false
    @State private var localCheckpointError: String?

    public init(model: TutorWorkspaceModel) {
        self.model = model
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            headerSection

            Divider()

            ScrollView {
                VStack(alignment: .leading, spacing: 18) {
                    if let errorMessage = model.errorMessage {
                        errorBanner(errorMessage) {
                            model.clearError()
                        }
                    }

                    presetsSection

                    localCheckpointSection
                }
                .padding(20)
            }

            Divider()

            footerSection
        }
        .frame(minWidth: 620, idealWidth: 660, minHeight: 500, idealHeight: 560)
        .onAppear {
            model.refreshModelCacheStatuses()
        }
        .fileImporter(
            isPresented: $isImportingCheckpoint,
            allowedContentTypes: [.folder],
            allowsMultipleSelection: false
        ) { result in
            handleCheckpointImport(result)
        }
    }

    // MARK: - Sections

    private var headerSection: some View {
        HStack(alignment: .center, spacing: 12) {
            Image(systemName: "cpu.fill")
                .font(.title2)
                .foregroundStyle(.tint)

            VStack(alignment: .leading, spacing: 2) {
                Text("Models & Local Checkpoints")
                    .font(.title3.weight(.semibold))
                Text(hardwareSummaryText)
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }

            Spacer()

            Text(hardwareTierBadgeLabel)
                .font(.caption.weight(.semibold))
                .padding(.horizontal, 10)
                .padding(.vertical, 4)
                .background(.tint.opacity(0.14), in: Capsule())
                .foregroundStyle(.tint)
        }
        .padding(.horizontal, 20)
        .padding(.vertical, 16)
    }

    private var presetsSection: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("Qwen 3.5 Presets for This Mac")
                .font(.headline)

            VStack(alignment: .leading, spacing: 4) {
                Text("Models download once into your local Hugging Face cache and run 100% offline thereafter.")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                Text(model.modelCacheInspector.hubCacheDirectory.path)
                    .font(.caption2.monospaced())
                    .foregroundStyle(.secondary)
                    .textSelection(.enabled)
            }

            VStack(spacing: 8) {
                ForEach(model.availableModelPresets) { preset in
                    ModelPresetRowView(
                        model: model,
                        preset: preset,
                        status: model.modelCacheStatuses[preset] ?? .notCached,
                        isActive: model.customLocalModelPath == nil && model.selectedModelPreset == preset,
                        isDownloadingThisPreset: model.downloadingPreset == preset,
                        isAnyDownloadActive: model.downloadingPreset != nil,
                        onSelect: {
                            model.selectModelPreset(preset)
                        },
                        onDownload: {
                            Task {
                                await model.downloadModel(preset)
                            }
                        }
                    )
                }
            }
        }
    }

    private var localCheckpointSection: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("Local Fused / Quantized Checkpoint")
                .font(.headline)

            Text("Run a fused LoRA/DoRA export or custom 4-bit MLX checkpoint folder containing config.json and .safetensors weights directly inside EndymionApp.")
                .font(.caption)
                .foregroundStyle(.secondary)

            VStack(alignment: .leading, spacing: 10) {
                if let customPath = model.customLocalModelPath {
                    HStack(alignment: .top, spacing: 10) {
                        Image(systemName: "folder.badge.gearshape")
                            .font(.title3)
                            .foregroundStyle(model.customLocalModelStatus?.isCached == true ? .green : .orange)

                        VStack(alignment: .leading, spacing: 3) {
                            HStack(spacing: 6) {
                                Text(URL(fileURLWithPath: customPath).lastPathComponent)
                                    .font(.subheadline.weight(.semibold))
                                if let formattedSize = model.customLocalModelStatus?.formattedSize {
                                    Text("Ready · \(formattedSize)")
                                        .font(.caption2.weight(.semibold))
                                        .padding(.horizontal, 7)
                                        .padding(.vertical, 2)
                                        .background(Color.green.opacity(0.14), in: Capsule())
                                        .foregroundStyle(.green)
                                } else if case .invalidLocalPath = model.customLocalModelStatus {
                                    Text("Missing / Invalid")
                                        .font(.caption2.weight(.semibold))
                                        .padding(.horizontal, 7)
                                        .padding(.vertical, 2)
                                        .background(Color.orange.opacity(0.16), in: Capsule())
                                        .foregroundStyle(.orange)
                                }
                            }
                            Text(customPath)
                                .font(.caption.monospaced())
                                .foregroundStyle(.secondary)
                                .textSelection(.enabled)
                                .lineLimit(2)
                        }

                        Spacer()
                    }
                } else {
                    Text("No custom local checkpoint selected. Using preset \(model.selectedModelPreset.shortLabel).")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }

                if let localCheckpointError {
                    errorBanner(localCheckpointError) {
                        self.localCheckpointError = nil
                    }
                }

                HStack(spacing: 10) {
                    Button("Choose Local Checkpoint Folder…", systemImage: "folder") {
                        localCheckpointError = nil
                        isImportingCheckpoint = true
                    }
                    .buttonStyle(.borderedProminent)

                    if model.customLocalModelPath != nil {
                        Button("Use Preset Instead", systemImage: "arrow.uturn.backward") {
                            localCheckpointError = nil
                            Task {
                                await model.clearCustomLocalModel()
                            }
                        }
                        .buttonStyle(.bordered)
                    }
                }
            }
            .padding(14)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(Color.secondary.opacity(0.08), in: .rect(cornerRadius: 10))
        }
    }

    private var footerSection: some View {
        HStack(spacing: 12) {
            Button("Refresh Cache", systemImage: "arrow.clockwise") {
                model.refreshModelCacheStatuses()
            }
            .buttonStyle(.bordered)

            Spacer()

            Button("Done") {
                dismiss()
            }
            .buttonStyle(.borderedProminent)
            .keyboardShortcut(.defaultAction)
        }
        .padding(.horizontal, 20)
        .padding(.vertical, 14)
    }

    // MARK: - Helpers

    private var hardwareTierBadgeLabel: String {
        switch model.hardwareProfile.tier {
        case .workstation64GB:
            return "M1 Max 64 GB Class"
        case .midMemory:
            return "Mid-Memory Apple Silicon"
        case .companion16GB:
            return "M4 Mac mini 16 GB Class"
        }
    }

    private var hardwareSummaryText: String {
        String(
            format: "%.1f GiB unified memory · MLX cache cap %d MiB · Active: %@",
            model.hardwareProfile.physicalMemoryGiB,
            model.hardwareProfile.mlxCacheLimitMiB,
            model.customLocalModelPath.map { URL(fileURLWithPath: $0).lastPathComponent }
                ?? model.selectedModelPreset.shortLabel
        )
    }

    private func errorBanner(_ message: String, onDismiss: @escaping () -> Void) -> some View {
        HStack(spacing: 8) {
            Label(message, systemImage: "exclamationmark.triangle.fill")
                .font(.caption)
                .foregroundStyle(.red)
            Spacer()
            Button("Dismiss", systemImage: "xmark", action: onDismiss)
                .labelStyle(.iconOnly)
                .buttonStyle(.borderless)
                .controlSize(.small)
        }
        .padding(10)
        .background(Color.red.opacity(0.1), in: .rect(cornerRadius: 8))
    }

    private func handleCheckpointImport(_ result: Result<[URL], Error>) {
        switch result {
        case .success(let urls):
            guard let url = urls.first else { return }
            do {
                try model.selectCustomLocalModel(at: url)
                localCheckpointError = nil
            } catch {
                localCheckpointError = error.localizedDescription
            }
        case .failure(let error):
            localCheckpointError = "Could not open folder: \(error.localizedDescription)"
        }
    }
}

/// Isolated row view for one `ModelPreset`; delegates live `downloadProgress` reads
/// strictly to `PresetDownloadProgressView` so ticks never invalidate `ModelSetupSheetView.body`.
private struct ModelPresetRowView: View {
    let model: TutorWorkspaceModel
    let preset: ModelPreset
    let status: ModelCacheStatus
    let isActive: Bool
    let isDownloadingThisPreset: Bool
    let isAnyDownloadActive: Bool
    let onSelect: () -> Void
    let onDownload: () -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(alignment: .center, spacing: 12) {
                VStack(alignment: .leading, spacing: 3) {
                    HStack(spacing: 6) {
                        Text(preset.shortLabel)
                            .font(.subheadline.weight(.semibold))

                        if isActive {
                            Text("Active")
                                .font(.caption2.weight(.semibold))
                                .padding(.horizontal, 6)
                                .padding(.vertical, 2)
                                .background(.tint.opacity(0.16), in: Capsule())
                                .foregroundStyle(.tint)
                        }
                    }

                    Text(preset.modelID)
                        .font(.caption.monospaced())
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                }

                Spacer(minLength: 8)

                trailingControls
            }

            if isDownloadingThisPreset {
                PresetDownloadProgressView(model: model, preset: preset)
            }
        }
        .padding(12)
        .background(
            isActive ? Color.accentColor.opacity(0.08) : Color.secondary.opacity(0.06),
            in: .rect(cornerRadius: 10)
        )
    }

    @ViewBuilder
    private var trailingControls: some View {
        if isDownloadingThisPreset {
            Label("Downloading…", systemImage: "arrow.down.circle")
                .font(.caption.weight(.medium))
                .foregroundStyle(.secondary)
        } else if case .cached(_, let sizeBytes) = status {
            HStack(spacing: 8) {
                Label(
                    "Ready · \(ModelCacheStatus.formatByteCount(sizeBytes))",
                    systemImage: "checkmark.circle.fill"
                )
                .font(.caption.weight(.semibold))
                .foregroundStyle(.green)

                if !isActive {
                    Button("Use", action: onSelect)
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                }
            }
        } else {
            Button(
                "Download (\(preset.estimatedDownloadSizeLabel))",
                systemImage: "arrow.down.circle",
                action: onDownload
            )
            .buttonStyle(.borderedProminent)
            .controlSize(.small)
            .disabled(isAnyDownloadActive)
        }
    }
}

/// Tiny leaf view reading `model.downloadProgress` so high-frequency progress updates
/// re-render only the progress bar and percentage text.
private struct PresetDownloadProgressView: View {
    let model: TutorWorkspaceModel
    let preset: ModelPreset

    var body: some View {
        HStack(spacing: 10) {
            ProgressView("Downloading \(preset.shortLabel)", value: model.downloadProgress)
                .progressViewStyle(.linear)
                .labelsHidden()

            Text("\(Int((model.downloadProgress * 100).rounded()))%")
                .font(.caption.monospacedDigit())
                .foregroundStyle(.secondary)
                .frame(width: 36, alignment: .trailing)

            Button("Cancel", role: .cancel, action: model.cancelModelDownload)
                .buttonStyle(.bordered)
                .controlSize(.small)
        }
    }
}
