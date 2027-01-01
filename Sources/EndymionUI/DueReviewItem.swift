import EndymionMemory
import Foundation

/// FSRS warm-up queue item rendered in the left sidebar's "Due Today" section.
public struct DueReviewItem: Identifiable, Sendable, Equatable {
    public var id: String { card.id }

    public let card: ReviewCard
    public let conceptTitle: String
    public let conceptDomain: String
    public let masteryScore: Double
    public let overdueDays: Double

    public init(
        card: ReviewCard,
        conceptTitle: String,
        conceptDomain: String,
        masteryScore: Double,
        overdueDays: Double
    ) {
        self.card = card
        self.conceptTitle = conceptTitle
        self.conceptDomain = conceptDomain
        self.masteryScore = masteryScore
        self.overdueDays = max(0.0, overdueDays)
    }
}
