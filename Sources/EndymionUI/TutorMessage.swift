import EndymionInference
import EndymionMemory
import EndymionPedagogy
import EndymionTools
import Foundation

/// Immutable-identity conversation item representing a persisted `TutorTurn` in the UI.
public struct TutorMessage: Identifiable, Sendable, Equatable {
    public var id: String { turnID }

    public let turnID: String
    public let role: TurnRole
    public let phase: PedagogicalPhase?
    public var content: String
    public var reasoningText: String
    public var isGoldExample: Bool
    public var editedGoldContent: String?
    public let visualArtifacts: [VisualArtifact]
    public let telemetry: InferenceTelemetry?
    public let createdAt: Date

    public init(
        turnID: String,
        role: TurnRole,
        phase: PedagogicalPhase? = nil,
        content: String,
        reasoningText: String = "",
        isGoldExample: Bool = false,
        editedGoldContent: String? = nil,
        visualArtifacts: [VisualArtifact] = [],
        telemetry: InferenceTelemetry? = nil,
        createdAt: Date = Date()
    ) {
        self.turnID = turnID
        self.role = role
        self.phase = phase
        self.content = content
        self.reasoningText = reasoningText
        self.isGoldExample = isGoldExample
        self.editedGoldContent = editedGoldContent
        self.visualArtifacts = visualArtifacts
        self.telemetry = telemetry
        self.createdAt = createdAt
    }

    /// Displays human-edited gold content when present; otherwise the original persisted turn content.
    public var displayedContent: String {
        if isGoldExample, let edited = editedGoldContent, !edited.isEmpty {
            return edited
        }
        return content
    }
}
