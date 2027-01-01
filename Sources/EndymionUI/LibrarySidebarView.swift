import EndymionMemory
import EndymionPedagogy
import SwiftUI
import UniformTypeIdentifiers

/// Left sidebar combining FSRS "Due Today" warm-up queue, Concept Mastery Tree,
/// drag-and-drop Study Library, and Offline / Online Docs toggle.
public struct LibrarySidebarView: View {
    @Bindable public var model: TutorWorkspaceModel

    @State private var isDropTargeted = false
    @State private var isShowingFileImporter = false
    @State private var onlineDocsToggle: Bool

    public init(model: TutorWorkspaceModel) {
        self.model = model
        self._onlineDocsToggle = State(initialValue: model.allowOnlineDocs)
    }

    public var body: some View {
        List {
            dueReviewsSection
            conceptMasterySection
            studyLibrarySection
            docsPolicySection
        }
        .listStyle(.sidebar)
        .navigationTitle("Endymion")
        .fileImporter(
            isPresented: $isShowingFileImporter,
            allowedContentTypes: Self.supportedImportTypes,
            allowsMultipleSelection: true,
            onCompletion: handleFileImporterResult
        )
        .onChange(of: onlineDocsToggle) { _, newValue in
            model.toggleOnlineDocs(newValue)
        }
        .onChange(of: model.allowOnlineDocs) { _, newValue in
            if onlineDocsToggle != newValue {
                onlineDocsToggle = newValue
            }
        }
    }

    private var dueReviewsSection: some View {
        Section {
            if model.dueReviews.isEmpty {
                Label("No FSRS reviews due today", systemImage: "checkmark.circle")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            } else {
                ForEach(model.dueReviews) { item in
                    VStack(alignment: .leading, spacing: 6) {
                        HStack {
                            Text(item.conceptTitle)
                                .font(.callout.weight(.medium))
                                .lineLimit(1)
                            Spacer()
                            Text(overdueBadgeText(days: item.overdueDays))
                                .font(.caption2)
                                .foregroundStyle(.orange)
                        }

                        HStack {
                            Text(item.conceptDomain)
                                .font(.caption2)
                                .foregroundStyle(.secondary)
                            Spacer()
                            Button("Start Warm-Up", systemImage: "play.fill") {
                                launchWarmUp(for: item)
                            }
                            .buttonStyle(.borderedProminent)
                            .controlSize(.mini)
                        }
                    }
                    .padding(.vertical, 2)
                }
            }
        } header: {
            HStack {
                Label("Due Today (FSRS)", systemImage: "clock.badge.exclamationmark")
                Spacer()
                if !model.dueReviews.isEmpty {
                    Text("\(model.dueReviews.count)")
                        .font(.caption2.monospacedDigit())
                        .foregroundStyle(.orange)
                }
            }
        }
    }

    private var conceptMasterySection: some View {
        Section {
            if model.concepts.isEmpty {
                Text("Start a session to grow your concept mastery graph.")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            } else {
                ForEach(model.concepts) { concept in
                    Button {
                        launchConceptSession(concept)
                    } label: {
                        VStack(alignment: .leading, spacing: 4) {
                            HStack {
                                Text(concept.title)
                                    .font(.callout.weight(.medium))
                                    .lineLimit(1)
                                Spacer()
                                Text("\(Int((concept.masteryScore * 100.0).rounded()))%")
                                    .font(.caption2.monospacedDigit())
                                    .foregroundStyle(.secondary)
                            }

                            ProgressView(value: min(max(concept.masteryScore, 0.0), 1.0))
                                .tint(masteryTint(concept.masteryScore))

                            HStack {
                                Text(concept.domain)
                                Spacer()
                                Text(phaseLabel(concept.currentPhase))
                            }
                            .font(.caption2)
                            .foregroundStyle(.secondary)
                        }
                        .padding(.vertical, 2)
                    }
                    .buttonStyle(.plain)
                    .help("Start or resume tutoring on \(concept.title)")
                }
            }
        } header: {
            Label("Concept Mastery Tree", systemImage: "point.topleft.down.to.point.bottomright.curvepath")
        }
    }

    private var studyLibrarySection: some View {
        Section {
            VStack(spacing: 8) {
                Label(
                    isDropTargeted ? "Release to Index Files" : "Drop PDF, Markdown, or DocC",
                    systemImage: isDropTargeted ? "arrow.down.doc.fill" : "tray.and.arrow.down"
                )
                .font(.caption.weight(.medium))
                .foregroundStyle(isDropTargeted ? Color.accentColor : .secondary)

                Button("Import Files…", systemImage: "doc.badge.plus", action: openFileImporter)
                    .buttonStyle(.bordered)
                    .controlSize(.small)
            }
            .frame(maxWidth: .infinity)
            .padding(10)
            .background(
                isDropTargeted ? Color.accentColor.opacity(0.14) : Color.secondary.opacity(0.08),
                in: .rect(cornerRadius: 8)
            )
            .overlay {
                RoundedRectangle(cornerRadius: 8)
                    .strokeBorder(
                        isDropTargeted ? Color.accentColor : Color.secondary.opacity(0.28),
                        style: StrokeStyle(lineWidth: 1, dash: [5, 3])
                    )
            }
            .onDrop(of: [.fileURL], isTargeted: $isDropTargeted, perform: handleFileDrop)

            ForEach(model.studyDocuments) { document in
                VStack(alignment: .leading, spacing: 2) {
                    Text(document.title)
                        .font(.callout)
                        .lineLimit(1)
                    HStack(spacing: 6) {
                        if let version = document.toolVersion, !version.isEmpty {
                            Text(version)
                                .font(.caption2)
                                .padding(.horizontal, 5)
                                .padding(.vertical, 1)
                                .background(.quaternary, in: .capsule)
                        }
                        if let license = document.licenseTag, !license.isEmpty {
                            Text(license)
                                .font(.caption2)
                                .foregroundStyle(.secondary)
                        }
                    }
                }
            }
        } header: {
            HStack {
                Label("Study Library", systemImage: "books.vertical")
                Spacer()
                Text("\(model.studyDocuments.count)")
                    .font(.caption2.monospacedDigit())
                    .foregroundStyle(.secondary)
            }
        }
    }

    private var docsPolicySection: some View {
        Section {
            Toggle(isOn: $onlineDocsToggle) {
                VStack(alignment: .leading, spacing: 2) {
                    Text(onlineDocsToggle ? "Online Docs Opt-In" : "Offline Mode")
                        .font(.callout.weight(.medium))
                    Text(
                        onlineDocsToggle
                            ? "fetch_latest_docs enabled (HTTPS only)"
                            : "Zero outbound network requests"
                    )
                    .font(.caption2)
                    .foregroundStyle(.secondary)
                }
            }
            .toggleStyle(.switch)
        } header: {
            Label("Freshness Policy", systemImage: onlineDocsToggle ? "globe" : "wifi.slash")
        }
    }

    // MARK: - Actions & Helpers

    private static var supportedImportTypes: [UTType] {
        var types: [UTType] = [.pdf, .plainText, .folder]
        if let markdown = UTType(filenameExtension: "md") {
            types.append(markdown)
        }
        if let docc = UTType(filenameExtension: "docc") {
            types.append(docc)
        }
        return types
    }

    private func openFileImporter() {
        isShowingFileImporter = true
    }

    private func handleFileImporterResult(_ result: Result<[URL], Error>) {
        switch result {
        case .success(let urls):
            Task {
                _ = try? await model.importStudyFiles(urls: urls)
            }
        case .failure:
            break
        }
    }

    private func handleFileDrop(providers: [NSItemProvider]) -> Bool {
        let matchingProviders = providers.filter {
            $0.hasItemConformingToTypeIdentifier(UTType.fileURL.identifier)
        }
        guard !matchingProviders.isEmpty else { return false }

        for provider in matchingProviders {
            provider.loadItem(forTypeIdentifier: UTType.fileURL.identifier, options: nil) { item, _ in
                let droppedURL: URL?
                if let data = item as? Data {
                    droppedURL = URL(dataRepresentation: data, relativeTo: nil)
                } else if let url = item as? URL {
                    droppedURL = url
                } else {
                    droppedURL = nil
                }
                guard let droppedURL else { return }
                Task { @MainActor in
                    _ = try? await model.importStudyFiles(urls: [droppedURL])
                }
            }
        }
        return true
    }

    private func launchWarmUp(for item: DueReviewItem) {
        Task {
            _ = try? await model.startWarmUpSession(for: item)
        }
    }

    private func launchConceptSession(_ concept: ConceptNode) {
        Task {
            _ = try? await model.startNewSession(
                topicGoal: concept.title,
                conceptID: concept.id
            )
        }
    }

    private func overdueBadgeText(days: Double) -> String {
        if days < 1.0 {
            return "Due today"
        }
        return "\(Int(days.rounded()))d overdue"
    }

    private func masteryTint(_ score: Double) -> Color {
        if score >= 0.8 { return .green }
        if score >= 0.45 { return .blue }
        return .orange
    }

    private func phaseLabel(_ raw: String) -> String {
        PedagogicalPhase(storageRawValue: raw)?.displayName ?? raw
    }
}
