import EndymionTools
import Foundation

/// Stable-identity wrapper around a `VisualArtifact` displayed in the right-hand Dual-Coding Canvas.
public struct CanvasArtifactEntry: Identifiable, Sendable, Equatable, Hashable {
    public let id: String
    public let turnID: String
    public let artifact: VisualArtifact
    public let createdAt: Date

    public init(
        id: String = UUID().uuidString,
        turnID: String,
        artifact: VisualArtifact,
        createdAt: Date = Date()
    ) {
        self.id = id
        self.turnID = turnID
        self.artifact = artifact
        self.createdAt = createdAt
    }
}
