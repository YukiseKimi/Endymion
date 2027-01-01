import EndymionTools
import SwiftUI

/// Right-hand Dual-Coding Canvas displaying structured `VisualArtifact` blocks cleanly outside chat bubbles.
public struct DualCodingCanvasView: View {
    @Bindable public var model: TutorWorkspaceModel

    public init(model: TutorWorkspaceModel) {
        self.model = model
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Label("Dual-Coding Canvas", systemImage: "rectangle.3.group")
                    .font(.headline)
                Spacer()
                if !model.canvasEntries.isEmpty {
                    Text("\(model.canvasEntries.count)")
                        .font(.caption.monospacedDigit())
                        .padding(.horizontal, 8)
                        .padding(.vertical, 2)
                        .background(.quaternary, in: .capsule)
                }
            }

            if model.canvasEntries.isEmpty {
                ContentUnavailableView(
                    "No Visual Artifacts Yet",
                    systemImage: "square.on.square.dashed",
                    description: Text("Memory layouts, execution trace tables, diffs, and Mermaid diagrams emitted by the tutor appear here.")
                )
                .frame(maxWidth: .infinity, maxHeight: .infinity)
            } else {
                if model.canvasEntries.count > 1 {
                    ScrollView(.horizontal) {
                        HStack(spacing: 8) {
                            ForEach(model.canvasEntries) { entry in
                                let isSelected = entry.id == model.selectedCanvasEntry?.id
                                Button(entry.artifact.title) {
                                    model.selectedArtifactID = entry.id
                                }
                                .buttonStyle(.bordered)
                                .controlSize(.small)
                                .tint(isSelected ? .accentColor : .secondary)
                                .accessibilityAddTraits(isSelected ? .isSelected : [])
                            }
                        }
                    }
                    .scrollIndicators(.hidden)
                }

                if let activeEntry = model.selectedCanvasEntry {
                    ScrollView {
                        VisualArtifactCardView(artifact: activeEntry.artifact)
                            .id(activeEntry.id)
                    }
                }
            }
        }
        .padding(14)
        .frame(minWidth: 300)
    }
}
