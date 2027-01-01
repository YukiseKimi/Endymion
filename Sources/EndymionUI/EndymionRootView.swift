import SwiftUI

/// Native 3-column macOS workspace uniting the Library & Mastery sidebar,
/// Focused Tutor Conversation center pane, and right-hand Dual-Coding Canvas.
public struct EndymionRootView: View {
    @Bindable public var model: TutorWorkspaceModel

    @State private var columnVisibility: NavigationSplitViewVisibility = .all

    public init(model: TutorWorkspaceModel) {
        self.model = model
    }

    public var body: some View {
        NavigationSplitView(columnVisibility: $columnVisibility) {
            LibrarySidebarView(model: model)
                .navigationSplitViewColumnWidth(min: 230, ideal: 265, max: 340)
        } content: {
            TutorConversationView(model: model)
                .navigationSplitViewColumnWidth(min: 420, ideal: 560)
        } detail: {
            DualCodingCanvasView(model: model)
                .navigationSplitViewColumnWidth(min: 300, ideal: 400)
        }
        .navigationSplitViewStyle(.balanced)
        .task {
            do {
                try await model.loadInitialState()
            } catch {
                model.reportError("Failed to load workspace state: \(error.localizedDescription)")
            }
        }
    }
}
