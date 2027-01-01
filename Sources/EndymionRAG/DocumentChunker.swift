import CoreFoundation
import CoreText
import CryptoKit
import EndymionMemory
import Foundation
import PDFKit

// MARK: - Configuration, Drafts & Errors

/// Controls structure-aware document chunk sizing and overlap.
public struct ChunkingConfiguration: Sendable, Codable, Equatable {
    public static let defaultTargetChunkCharacters = 1_000
    public static let defaultOverlapCharacters = 120
    public static let minimumTargetChunkCharacters = 100

    public static let `default` = ChunkingConfiguration()

    /// Soft upper character bound for prose chunks. Atomic code/math blocks may exceed this
    /// bound so they are never split mid-block.
    public let targetChunkCharacters: Int

    /// Trailing prose context carried across consecutive prose chunks within the same section.
    public let overlapCharacters: Int

    public init(
        targetChunkCharacters: Int = ChunkingConfiguration.defaultTargetChunkCharacters,
        overlapCharacters: Int = ChunkingConfiguration.defaultOverlapCharacters
    ) {
        let clampedTarget = max(Self.minimumTargetChunkCharacters, targetChunkCharacters)
        self.targetChunkCharacters = clampedTarget
        self.overlapCharacters = max(0, min(overlapCharacters, clampedTarget / 2))
    }
}

/// An unpersisted, structure-aware document passage produced by `DocumentChunker` or `PDFDocumentExtractor`.
public struct ChunkDraft: Sendable, Codable, Equatable {
    public let headingPath: String
    public let pageNumber: Int?
    public let content: String
    public let chunkIndex: Int

    public init(
        headingPath: String,
        pageNumber: Int? = nil,
        content: String,
        chunkIndex: Int
    ) {
        self.headingPath = headingPath
        self.pageNumber = pageNumber
        self.content = content
        self.chunkIndex = chunkIndex
    }

    /// Converts this draft into a persistable `DocumentChunk` with an optional quantized Int8 embedding.
    public func toDocumentChunk(
        id: String = UUID().uuidString,
        documentID: String,
        embedding: QuantizedVector? = nil
    ) -> DocumentChunk {
        DocumentChunk(
            id: id,
            documentID: documentID,
            headingPath: headingPath,
            pageNumber: pageNumber,
            content: content,
            embeddingInt8: embedding?.int8Data,
            embeddingScale: embedding?.scale
        )
    }

    /// Text fed into the embedding model so dense vectors capture both section heading hierarchy and body text.
    public var embeddingInputText: String {
        if headingPath.isEmpty {
            return content
        }
        return "\(headingPath)\n\n\(content)"
    }
}

/// Typed errors thrown during local file or PDF extraction and chunking.
public enum DocumentExtractionError: Error, LocalizedError, Sendable, Equatable {
    case unreadableFile(URL)
    case unsupportedFileType(String)
    case unreadablePDF(URL)
    case emptyDocument(String)

    public var errorDescription: String? {
        switch self {
        case .unreadableFile(let url):
            return "Unable to read document file at '\(url.path)'."
        case .unsupportedFileType(let ext):
            return "Unsupported study document file extension '.\(ext)'."
        case .unreadablePDF(let url):
            return "Unable to open or parse PDF document at '\(url.path)'."
        case .emptyDocument(let label):
            return "No indexable text content was extracted from '\(label)'."
        }
    }
}

// MARK: - Structure-Aware Markdown / DocC / Plain-Text Chunker

/// Structure-aware chunker for Markdown, DocC, and plain-text study notes.
///
/// Guarantees:
/// - Preserves hierarchical heading paths (`"H1 > H2 > H3"`).
/// - Never splits inside CommonMark fenced code blocks (`` ``` `` or `~~~`, fence length `>= 3`).
/// - Never splits inside `$$...$$` display math blocks.
/// - Splits oversized prose sections on paragraph/sentence/word boundaries with clean overlap.
public struct DocumentChunker: Sendable {
    public let configuration: ChunkingConfiguration

    public init(configuration: ChunkingConfiguration = .default) {
        self.configuration = configuration
    }

    // MARK: - SHA-256 Hashing

    /// Computes a deterministic lowercase 64-character SHA-256 hex digest using `CryptoKit`.
    public static func sha256Hex(of data: Data) -> String {
        let digest = SHA256.hash(data: data)
        return hexString(from: digest)
    }

    /// Computes a deterministic lowercase 64-character SHA-256 hex digest for UTF-8 text.
    public static func sha256Hex(of text: String) -> String {
        sha256Hex(of: Data(text.utf8))
    }

    /// Streams a file in chunks and computes its SHA-256 hex digest without loading huge files at once.
    public static func sha256Hex(forFileAt url: URL) throws -> String {
        guard let handle = try? FileHandle(forReadingFrom: url) else {
            throw DocumentExtractionError.unreadableFile(url)
        }
        defer { try? handle.close() }

        var hasher = SHA256()
        let bufferSize = 64 * 1024
        while true {
            let chunk: Data?
            do {
                chunk = try handle.read(upToCount: bufferSize)
            } catch {
                throw DocumentExtractionError.unreadableFile(url)
            }
            guard let chunk, !chunk.isEmpty else { break }
            hasher.update(data: chunk)
        }
        return hexString(from: hasher.finalize())
    }

    private static func hexString(from digest: SHA256.Digest) -> String {
        let hexDigits: [Character] = Array("0123456789abcdef")
        var result = String()
        result.reserveCapacity(64)
        for byte in digest {
            result.append(hexDigits[Int(byte >> 4)])
            result.append(hexDigits[Int(byte & 0x0F)])
        }
        return result
    }

    // MARK: - Title Extraction

    /// Extracts the first Markdown heading (preferring level 1) outside code/math fences, or returns `fallback`.
    public func extractTitle(fromMarkdown text: String, fallback: String? = nil) -> String? {
        let normalized = Self.normalizeNewlines(text)
        let lines = normalized.components(separatedBy: "\n")

        var activeFence: FenceMarker?
        var inMathBlock = false
        var firstAnyHeading: String?

        var index = 0
        while index < lines.count {
            let line = lines[index]

            if let fence = activeFence {
                if Self.isClosingFence(line, matching: fence) {
                    activeFence = nil
                }
                index += 1
                continue
            }

            if inMathBlock {
                if Self.countUnescapedDoubleDollars(in: line, ignoringInlineCode: false) % 2 == 1 {
                    inMathBlock = false
                }
                index += 1
                continue
            }

            if let openingFence = Self.parseOpeningFence(line) {
                activeFence = openingFence
                index += 1
                continue
            }

            let dollarCount = Self.countUnescapedDoubleDollars(in: line, ignoringInlineCode: true)
            if dollarCount % 2 == 1 {
                inMathBlock = true
                index += 1
                continue
            }

            if let heading = Self.parseATXHeading(line) {
                if heading.level == 1 {
                    return heading.title
                }
                if firstAnyHeading == nil {
                    firstAnyHeading = heading.title
                }
            } else if index + 1 < lines.count,
                      let setextLevel = Self.parseSetextUnderline(lines[index + 1]),
                      Self.canBeSetextHeadingText(line)
            {
                let trimmed = line.trimmingCharacters(in: .whitespaces)
                if setextLevel == 1 {
                    return trimmed
                }
                if firstAnyHeading == nil {
                    firstAnyHeading = trimmed
                }
                index += 2
                continue
            }

            index += 1
        }

        if let firstAnyHeading {
            return firstAnyHeading
        }
        let cleanedFallback = fallback?.trimmingCharacters(in: .whitespacesAndNewlines)
        return (cleanedFallback?.isEmpty == false) ? cleanedFallback : nil
    }

    // MARK: - Chunking

    /// Parses Markdown, DocC, or plain text into structure-aware chunks.
    public func chunkMarkdown(
        _ text: String,
        defaultTitle: String? = nil,
        pageNumber: Int? = nil
    ) -> [ChunkDraft] {
        let initialStack: [(level: Int, title: String)]
        if let defaultTitle {
            let trimmed = defaultTitle.trimmingCharacters(in: .whitespacesAndNewlines)
            initialStack = trimmed.isEmpty ? [] : [(1, trimmed)]
        } else {
            initialStack = []
        }

        let (drafts, _) = chunkMarkdownContinuing(
            text,
            initialHeadingStack: initialStack,
            pageNumber: pageNumber,
            startingChunkIndex: 0
        )
        return drafts
    }

    /// Internal entry point allowing multi-page extractors (such as PDF) to preserve heading context across pages.
    func chunkMarkdownContinuing(
        _ text: String,
        initialHeadingStack: [(level: Int, title: String)],
        pageNumber: Int?,
        startingChunkIndex: Int
    ) -> (chunks: [ChunkDraft], finalHeadingStack: [(level: Int, title: String)]) {
        let normalized = Self.normalizeNewlines(text)
        let parsed = parseSections(normalized, initialHeadingStack: initialHeadingStack)

        var drafts: [ChunkDraft] = []
        var nextIndex = startingChunkIndex

        for section in parsed.sections {
            let sectionTexts = packBlocks(section.blocks)
            for content in sectionTexts {
                let trimmed = content.trimmingCharacters(in: .whitespacesAndNewlines)
                guard !trimmed.isEmpty else { continue }
                drafts.append(
                    ChunkDraft(
                        headingPath: section.headingPath,
                        pageNumber: pageNumber,
                        content: trimmed,
                        chunkIndex: nextIndex
                    )
                )
                nextIndex += 1
            }
        }

        return (drafts, parsed.finalHeadingStack)
    }

    // MARK: - Block & Section Parsing

    private struct FenceMarker {
        let character: Character
        let length: Int
    }

    private enum StructuredBlock: Equatable {
        case prose(String)
        case atomic(String)
    }

    private struct ParsedSection {
        let headingPath: String
        var blocks: [StructuredBlock]
    }

    private func parseSections(
        _ normalizedText: String,
        initialHeadingStack: [(level: Int, title: String)]
    ) -> (sections: [ParsedSection], finalHeadingStack: [(level: Int, title: String)]) {
        let lines = normalizedText.components(separatedBy: "\n")
        var headingStack = initialHeadingStack

        func currentHeadingPath() -> String {
            headingStack.map(\.title).joined(separator: " > ")
        }

        var sections: [ParsedSection] = []
        var currentBlocks: [StructuredBlock] = []
        var activeHeadingPath = currentHeadingPath()

        var proseBuffer: [String] = []
        var activeFence: FenceMarker?
        var fenceBuffer: [String] = []
        var inMathBlock = false
        var mathBuffer: [String] = []

        func flushProse() {
            guard !proseBuffer.isEmpty else { return }
            let joined = proseBuffer.joined(separator: "\n")
                .trimmingCharacters(in: .whitespacesAndNewlines)
            proseBuffer.removeAll(keepingCapacity: true)
            if !joined.isEmpty {
                currentBlocks.append(.prose(joined))
            }
        }

        func flushSection() {
            flushProse()
            if !currentBlocks.isEmpty {
                sections.append(ParsedSection(headingPath: activeHeadingPath, blocks: currentBlocks))
                currentBlocks.removeAll(keepingCapacity: true)
            }
        }

        func pushHeading(level: Int, title: String) {
            flushSection()
            while let last = headingStack.last, last.level >= level {
                headingStack.removeLast()
            }
            headingStack.append((level: level, title: title))
            activeHeadingPath = currentHeadingPath()
        }

        var index = 0
        while index < lines.count {
            let line = lines[index]

            // 1. Inside an open CommonMark fenced code block.
            if let fence = activeFence {
                fenceBuffer.append(line)
                if Self.isClosingFence(line, matching: fence) {
                    let block = fenceBuffer.joined(separator: "\n")
                    fenceBuffer.removeAll(keepingCapacity: true)
                    activeFence = nil
                    currentBlocks.append(.atomic(block))
                }
                index += 1
                continue
            }

            // 2. Inside an open multi-line $$...$$ display math block.
            if inMathBlock {
                mathBuffer.append(line)
                if Self.countUnescapedDoubleDollars(in: line, ignoringInlineCode: false) % 2 == 1 {
                    let block = mathBuffer.joined(separator: "\n")
                    mathBuffer.removeAll(keepingCapacity: true)
                    inMathBlock = false
                    currentBlocks.append(.atomic(block))
                }
                index += 1
                continue
            }

            // 3. Opening a CommonMark fenced code block.
            if let openingFence = Self.parseOpeningFence(line) {
                flushProse()
                activeFence = openingFence
                fenceBuffer = [line]
                index += 1
                continue
            }

            // 4. Display math block (single-line $$...$$ or opening multi-line $$).
            let trimmedLine = line.trimmingCharacters(in: .whitespaces)
            let dollarPairCount = Self.countUnescapedDoubleDollars(in: line, ignoringInlineCode: true)
            if trimmedLine.hasPrefix("$$") && dollarPairCount >= 2 && dollarPairCount % 2 == 0 {
                flushProse()
                currentBlocks.append(.atomic(line))
                index += 1
                continue
            }
            if dollarPairCount % 2 == 1 {
                flushProse()
                inMathBlock = true
                mathBuffer = [line]
                index += 1
                continue
            }

            // 5. ATX heading (# .. ######).
            if let heading = Self.parseATXHeading(line) {
                pushHeading(level: heading.level, title: heading.title)
                index += 1
                continue
            }

            // 6. Setext heading (single prose line immediately followed by === or ---).
            if proseBuffer.count == 1,
               let setextLevel = Self.parseSetextUnderline(line),
               Self.canBeSetextHeadingText(proseBuffer[0])
            {
                let headingTitle = proseBuffer[0].trimmingCharacters(in: .whitespaces)
                proseBuffer.removeAll(keepingCapacity: true)
                pushHeading(level: setextLevel, title: headingTitle)
                index += 1
                continue
            }

            // 7. Blank line separates prose paragraphs.
            if trimmedLine.isEmpty {
                flushProse()
                index += 1
                continue
            }

            // 8. Regular prose line.
            proseBuffer.append(line)
            index += 1
        }

        // Handle unclosed fence or math block reaching EOF as atomic (CommonMark behavior).
        if activeFence != nil, !fenceBuffer.isEmpty {
            currentBlocks.append(.atomic(fenceBuffer.joined(separator: "\n")))
        }
        if inMathBlock, !mathBuffer.isEmpty {
            currentBlocks.append(.atomic(mathBuffer.joined(separator: "\n")))
        }
        flushSection()

        return (sections, headingStack)
    }

    // MARK: - Block Packing & Oversized Prose Splitting

    private func packBlocks(_ blocks: [StructuredBlock]) -> [String] {
        let target = configuration.targetChunkCharacters
        let overlap = configuration.overlapCharacters

        var emitted: [String] = []
        var currentText = ""
        var currentTrailingProse: String?
        var lastFlushedProseText: String?

        func flushCurrent() {
            let trimmed = currentText.trimmingCharacters(in: .whitespacesAndNewlines)
            if !trimmed.isEmpty {
                emitted.append(trimmed)
                let cleanedTrailingProse = currentTrailingProse?
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                lastFlushedProseText = (cleanedTrailingProse?.isEmpty == false)
                    ? cleanedTrailingProse
                    : nil
            }
            currentText = ""
            currentTrailingProse = nil
        }

        for block in blocks {
            switch block {
            case .atomic(let atomicText):
                if currentText.isEmpty {
                    currentText = atomicText
                    currentTrailingProse = nil
                    if currentText.count >= target {
                        flushCurrent()
                    }
                } else if currentText.count + 2 + atomicText.count <= target {
                    currentText += "\n\n" + atomicText
                    currentTrailingProse = nil
                } else {
                    flushCurrent()
                    currentText = atomicText
                    currentTrailingProse = nil
                    if currentText.count >= target {
                        flushCurrent()
                    }
                }

            case .prose(let proseText):
                if proseText.count <= target {
                    if currentText.isEmpty {
                        if overlap > 0,
                           let priorProse = lastFlushedProseText,
                           let prefix = Self.trailingOverlap(from: priorProse, maxCharacters: overlap),
                           prefix.count + 2 + proseText.count <= target
                        {
                            currentText = prefix + "\n\n" + proseText
                        } else {
                            currentText = proseText
                        }
                        currentTrailingProse = proseText
                    } else if currentText.count + 2 + proseText.count <= target {
                        currentText += "\n\n" + proseText
                        currentTrailingProse = currentTrailingProse.map { $0 + "\n\n" + proseText } ?? proseText
                    } else {
                        flushCurrent()
                        if overlap > 0,
                           let priorProse = lastFlushedProseText,
                           let prefix = Self.trailingOverlap(from: priorProse, maxCharacters: overlap),
                           prefix.count + 2 + proseText.count <= target
                        {
                            currentText = prefix + "\n\n" + proseText
                        } else {
                            currentText = proseText
                        }
                        currentTrailingProse = proseText
                    }
                } else {
                    // Oversized prose paragraph: flush prior buffer and split cleanly on sentence/word boundaries.
                    flushCurrent()
                    let pieces = splitOversizedProse(
                        proseText,
                        targetCharacters: target,
                        overlapCharacters: overlap
                    )
                    for (pieceOffset, piece) in pieces.enumerated() {
                        if pieceOffset == 0,
                           overlap > 0,
                           let priorProse = lastFlushedProseText,
                           let prefix = Self.trailingOverlap(from: priorProse, maxCharacters: overlap),
                           prefix.count + 2 + piece.count <= target
                        {
                            emitted.append(prefix + "\n\n" + piece)
                        } else if pieceOffset == pieces.count - 1 {
                            // Keep the final piece in `currentText` so a small subsequent block can coalesce if it fits.
                            currentText = piece
                            currentTrailingProse = piece
                        } else {
                            emitted.append(piece)
                        }
                        lastFlushedProseText = piece
                    }
                }
            }
        }

        flushCurrent()
        return emitted
    }

    private func splitOversizedProse(
        _ paragraph: String,
        targetCharacters: Int,
        overlapCharacters: Int
    ) -> [String] {
        let sentences = Self.splitIntoSentences(paragraph)
        // Reserve room for `overlapCharacters + 1` space on segments after the first so chunks
        // stay strictly within `targetCharacters`.
        let subsequentBudget = overlapCharacters > 0
            ? max(1, targetCharacters - overlapCharacters - 1)
            : targetCharacters

        var baseSegments: [String] = []
        var active = ""

        func currentLimit() -> Int {
            baseSegments.isEmpty ? targetCharacters : subsequentBudget
        }

        for sentence in sentences {
            if sentence.count > currentLimit() {
                if !active.isEmpty {
                    baseSegments.append(active)
                    active = ""
                }
                let splitLimit = min(currentLimit(), subsequentBudget)
                baseSegments.append(contentsOf: Self.splitByWordBoundaries(sentence, maxLength: splitLimit))
                continue
            }

            if active.isEmpty {
                active = sentence
            } else if active.count + 1 + sentence.count <= currentLimit() {
                active += " " + sentence
            } else {
                baseSegments.append(active)
                active = sentence
            }
        }
        if !active.isEmpty {
            baseSegments.append(active)
        }

        guard overlapCharacters > 0, baseSegments.count > 1 else {
            return baseSegments
        }

        var overlapped: [String] = [baseSegments[0]]
        overlapped.reserveCapacity(baseSegments.count)

        for idx in 1..<baseSegments.count {
            let previous = baseSegments[idx - 1]
            let current = baseSegments[idx]
            let availableForOverlap = min(overlapCharacters, max(0, targetCharacters - current.count - 1))
            if availableForOverlap > 0,
               let prefix = Self.trailingOverlap(from: previous, maxCharacters: availableForOverlap),
               !prefix.isEmpty,
               !current.hasPrefix(prefix)
            {
                overlapped.append(prefix + " " + current)
            } else {
                overlapped.append(current)
            }
        }

        return overlapped
    }

    // MARK: - Markdown / Text Lexical Helpers

    private static func normalizeNewlines(_ text: String) -> String {
        text
            .replacingOccurrences(of: "\r\n", with: "\n")
            .replacingOccurrences(of: "\r", with: "\n")
    }

    private static func parseOpeningFence(_ line: String) -> FenceMarker? {
        var index = line.startIndex
        var leadingSpaces = 0
        while index < line.endIndex, line[index] == " ", leadingSpaces < 3 {
            leadingSpaces += 1
            index = line.index(after: index)
        }
        guard index < line.endIndex else { return nil }

        let fenceChar = line[index]
        guard fenceChar == "`" || fenceChar == "~" else { return nil }

        var count = 0
        while index < line.endIndex, line[index] == fenceChar {
            count += 1
            index = line.index(after: index)
        }
        guard count >= 3 else { return nil }

        let infoString = line[index...]
        // Per CommonMark §4.5, backtick fence info strings cannot contain backticks.
        if fenceChar == "`" && infoString.contains("`") {
            return nil
        }

        return FenceMarker(character: fenceChar, length: count)
    }

    private static func isClosingFence(_ line: String, matching fence: FenceMarker) -> Bool {
        var index = line.startIndex
        var leadingSpaces = 0
        while index < line.endIndex, line[index] == " ", leadingSpaces < 3 {
            leadingSpaces += 1
            index = line.index(after: index)
        }
        guard index < line.endIndex, line[index] == fence.character else {
            return false
        }

        var count = 0
        while index < line.endIndex, line[index] == fence.character {
            count += 1
            index = line.index(after: index)
        }
        guard count >= fence.length else { return false }

        while index < line.endIndex {
            let ch = line[index]
            if ch != " " && ch != "\t" {
                return false
            }
            index = line.index(after: index)
        }
        return true
    }

    private static func countUnescapedDoubleDollars(
        in line: String,
        ignoringInlineCode: Bool
    ) -> Int {
        let chars = Array(line)
        var count = 0
        var i = 0
        var escaped = false
        var inlineCodeTickCount = 0

        while i < chars.count {
            let ch = chars[i]
            if escaped {
                escaped = false
                i += 1
                continue
            }
            if ignoringInlineCode && ch == "`" {
                var ticks = 0
                while i < chars.count && chars[i] == "`" {
                    ticks += 1
                    i += 1
                }
                if inlineCodeTickCount == 0 {
                    inlineCodeTickCount = ticks
                } else if inlineCodeTickCount == ticks {
                    inlineCodeTickCount = 0
                }
                continue
            }
            if inlineCodeTickCount > 0 {
                i += 1
                continue
            }
            if ch == "\\" {
                escaped = true
                i += 1
                continue
            }
            if ch == "$", i + 1 < chars.count, chars[i + 1] == "$" {
                count += 1
                i += 2
                continue
            }
            i += 1
        }
        return count
    }

    static func parseATXHeading(_ line: String) -> (level: Int, title: String)? {
        var index = line.startIndex
        var leadingSpaces = 0
        while index < line.endIndex, line[index] == " ", leadingSpaces < 3 {
            leadingSpaces += 1
            index = line.index(after: index)
        }
        guard index < line.endIndex, line[index] == "#" else { return nil }

        var level = 0
        while index < line.endIndex, line[index] == "#", level < 7 {
            level += 1
            index = line.index(after: index)
        }
        guard (1...6).contains(level) else { return nil }

        // Must be followed by space/tab or end of line.
        if index < line.endIndex, line[index] != " " && line[index] != "\t" {
            return nil
        }

        var title = String(line[index...]).trimmingCharacters(in: .whitespaces)
        // Strip optional CommonMark closing `#` sequence preceded by space/tab.
        if title.hasSuffix("#") {
            let strippedHashes = title.reversed().drop(while: { $0 == "#" })
            if strippedHashes.isEmpty {
                title = ""
            } else if strippedHashes.first == " " || strippedHashes.first == "\t" {
                title = String(strippedHashes.reversed()).trimmingCharacters(in: .whitespaces)
            }
        }

        guard !title.isEmpty else { return nil }
        return (level, title)
    }

    private static func parseSetextUnderline(_ line: String) -> Int? {
        var index = line.startIndex
        var leadingSpaces = 0
        while index < line.endIndex, line[index] == " ", leadingSpaces < 3 {
            leadingSpaces += 1
            index = line.index(after: index)
        }
        guard index < line.endIndex else { return nil }
        let ch = line[index]
        guard ch == "=" || ch == "-" else { return nil }

        var count = 0
        while index < line.endIndex, line[index] == ch {
            count += 1
            index = line.index(after: index)
        }
        guard count >= 3 else { return nil }

        while index < line.endIndex {
            if line[index] != " " && line[index] != "\t" {
                return nil
            }
            index = line.index(after: index)
        }
        return ch == "=" ? 1 : 2
    }

    private static func canBeSetextHeadingText(_ line: String) -> Bool {
        let trimmed = line.trimmingCharacters(in: .whitespaces)
        guard !trimmed.isEmpty, trimmed.count <= 160 else { return false }
        if trimmed.hasPrefix("-")
            || trimmed.hasPrefix("*")
            || trimmed.hasPrefix("+")
            || trimmed.hasPrefix(">")
            || trimmed.hasPrefix("|")
            || trimmed.hasPrefix("#")
            || trimmed.hasPrefix("```")
            || trimmed.hasPrefix("~~~")
            || trimmed.hasPrefix("$$")
        {
            return false
        }
        return true
    }

    /// Splits prose into sentences while never breaking inside CommonMark inline code spans
    /// (single or multi-backtick `` ``...`` ``) or `$$...$$` spans.
    private static func splitIntoSentences(_ text: String) -> [String] {
        let chars = Array(text)
        var sentences: [String] = []
        var start = 0
        var inlineCodeTickCount = 0
        var inDoubleDollar = false
        var escaped = false

        var i = 0
        while i < chars.count {
            let ch = chars[i]
            if escaped {
                escaped = false
                i += 1
                continue
            }
            if ch == "`" {
                var ticks = 0
                while i < chars.count && chars[i] == "`" {
                    ticks += 1
                    i += 1
                }
                if inlineCodeTickCount == 0 {
                    inlineCodeTickCount = ticks
                } else if inlineCodeTickCount == ticks {
                    inlineCodeTickCount = 0
                }
                continue
            }
            if inlineCodeTickCount > 0 {
                i += 1
                continue
            }
            if ch == "\\" {
                escaped = true
                i += 1
                continue
            }
            if ch == "$", i + 1 < chars.count, chars[i + 1] == "$" {
                inDoubleDollar.toggle()
                i += 2
                continue
            }

            if !inDoubleDollar {
                if ch == "\n" {
                    let segment = String(chars[start..<i]).trimmingCharacters(in: .whitespacesAndNewlines)
                    if !segment.isEmpty {
                        sentences.append(segment)
                    }
                    start = i + 1
                    i += 1
                    continue
                }
                if ch == "." || ch == "!" || ch == "?" {
                    let nextIdx = i + 1
                    let followedByBreak = nextIdx == chars.count
                        || chars[nextIdx] == " "
                        || chars[nextIdx] == "\t"
                        || chars[nextIdx] == "\n"
                    if followedByBreak {
                        let candidate = String(chars[start...i]).trimmingCharacters(in: .whitespacesAndNewlines)
                        if !candidate.isEmpty && !endsWithCommonAbbreviation(candidate) {
                            sentences.append(candidate)
                            start = nextIdx
                        }
                    }
                }
            }
            i += 1
        }

        if start < chars.count {
            let tail = String(chars[start..<chars.count]).trimmingCharacters(in: .whitespacesAndNewlines)
            if !tail.isEmpty {
                sentences.append(tail)
            }
        }

        return sentences
    }

    private static let commonAbbreviations: Set<String> = [
        "e.g.", "i.e.", "vs.", "etc.", "fig.", "dr.", "mr.", "ms.", "prof.", "no.", "al."
    ]

    private static func endsWithCommonAbbreviation(_ text: String) -> Bool {
        guard let lastWord = text.split(whereSeparator: \.isWhitespace).last else { return false }
        return commonAbbreviations.contains(lastWord.lowercased())
    }

    private static func splitByWordBoundaries(_ text: String, maxLength: Int) -> [String] {
        let words = text.split(whereSeparator: \.isWhitespace).map(String.init)
        guard !words.isEmpty else { return [] }

        var segments: [String] = []
        var current = ""

        for word in words {
            if word.count > maxLength {
                if !current.isEmpty {
                    segments.append(current)
                    current = ""
                }
                // Unbreakable token fallback: slice strictly by characters.
                var idx = word.startIndex
                while idx < word.endIndex {
                    let end = word.index(idx, offsetBy: maxLength, limitedBy: word.endIndex) ?? word.endIndex
                    segments.append(String(word[idx..<end]))
                    idx = end
                }
                continue
            }

            if current.isEmpty {
                current = word
            } else if current.count + 1 + word.count <= maxLength {
                current += " " + word
            } else {
                segments.append(current)
                current = word
            }
        }
        if !current.isEmpty {
            segments.append(current)
        }
        return segments
    }

    /// Extracts up to `maxCharacters` from the tail of `text`, snapped cleanly to a word boundary.
    private static func trailingOverlap(from text: String, maxCharacters: Int) -> String? {
        guard maxCharacters > 0, !text.isEmpty else { return nil }
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return nil }

        if trimmed.count <= maxCharacters {
            return trimmed
        }

        let startIndex = trimmed.index(trimmed.endIndex, offsetBy: -maxCharacters)
        let tail = trimmed[startIndex...]

        // Snap forward past a partial leading word if the slice started mid-word.
        let beforeStart = trimmed.index(before: startIndex)
        let startedMidWord = !trimmed[beforeStart].isWhitespace && !trimmed[startIndex].isWhitespace
        if startedMidWord {
            if let nextSpace = tail.firstIndex(where: \.isWhitespace) {
                let clean = trimmed[nextSpace...].trimmingCharacters(in: .whitespacesAndNewlines)
                return clean.isEmpty ? nil : clean
            }
            return nil
        }

        let clean = tail.trimmingCharacters(in: .whitespacesAndNewlines)
        return clean.isEmpty ? nil : clean
    }
}

// MARK: - PDFKit Per-Page Extractor

/// Extracted content from a single 1-indexed PDF page.
public struct ExtractedPDFPage: Sendable, Codable, Equatable {
    public let pageNumber: Int
    public let text: String
    public let inferredHeadings: [String]

    public init(pageNumber: Int, text: String, inferredHeadings: [String] = []) {
        self.pageNumber = pageNumber
        self.text = text
        self.inferredHeadings = inferredHeadings
    }
}

/// Extracted multi-page PDF document metadata and normalized page contents.
public struct ExtractedPDFDocument: Sendable, Codable, Equatable {
    public let title: String?
    public let pageCount: Int
    public let pages: [ExtractedPDFPage]

    public init(title: String?, pageCount: Int, pages: [ExtractedPDFPage]) {
        self.title = title
        self.pageCount = pageCount
        self.pages = pages
    }
}

/// Extracts per-page text and inferred headings from PDF files via `PDFKit`, preserving 1-indexed page citations.
public struct PDFDocumentExtractor: Sendable {
    public init() {}

    /// Extracts all pages from a local PDF file URL.
    public func extract(from url: URL) throws -> ExtractedPDFDocument {
        guard let pdf = PDFDocument(url: url) else {
            throw DocumentExtractionError.unreadablePDF(url)
        }
        return extract(pdf: pdf, fallbackTitle: url.deletingPathExtension().lastPathComponent)
    }

    /// Extracts all pages from raw PDF bytes.
    public func extract(data: Data, fallbackTitle: String? = nil) throws -> ExtractedPDFDocument {
        guard let pdf = PDFDocument(data: data) else {
            throw DocumentExtractionError.unreadablePDF(URL(fileURLWithPath: fallbackTitle ?? "memory.pdf"))
        }
        return extract(pdf: pdf, fallbackTitle: fallbackTitle)
    }

    /// Chunks an extracted PDF page-by-page while carrying heading hierarchy across pages and preserving `pageNumber`.
    public func chunk(
        pdf: ExtractedPDFDocument,
        fallbackTitle: String? = nil,
        using chunker: DocumentChunker = DocumentChunker()
    ) -> [ChunkDraft] {
        let resolvedTitle = pdf.title?.trimmingCharacters(in: .whitespacesAndNewlines)
        let effectiveTitle = (resolvedTitle?.isEmpty == false)
            ? resolvedTitle
            : fallbackTitle?.trimmingCharacters(in: .whitespacesAndNewlines)

        var headingStack: [(level: Int, title: String)] = []
        if let effectiveTitle, !effectiveTitle.isEmpty {
            headingStack = [(1, effectiveTitle)]
        }

        var allChunks: [ChunkDraft] = []
        var nextIndex = 0

        for page in pdf.pages {
            let trimmed = page.text.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty else { continue }

            let (pageChunks, updatedStack) = chunker.chunkMarkdownContinuing(
                trimmed,
                initialHeadingStack: headingStack,
                pageNumber: page.pageNumber,
                startingChunkIndex: nextIndex
            )
            allChunks.append(contentsOf: pageChunks)
            nextIndex += pageChunks.count
            headingStack = updatedStack
        }

        return allChunks
    }

    /// Convenience helper extracting and chunking a PDF file URL in one pass.
    public func extractAndChunk(
        from url: URL,
        using chunker: DocumentChunker = DocumentChunker()
    ) throws -> (title: String, chunks: [ChunkDraft]) {
        let extracted = try extract(from: url)
        let fallback = url.deletingPathExtension().lastPathComponent
        let title = extracted.title?.trimmingCharacters(in: .whitespacesAndNewlines)
        let resolvedTitle = (title?.isEmpty == false) ? title! : fallback
        let chunks = chunk(pdf: extracted, fallbackTitle: resolvedTitle, using: chunker)
        guard !chunks.isEmpty else {
            throw DocumentExtractionError.emptyDocument(url.lastPathComponent)
        }
        return (resolvedTitle, chunks)
    }

    // MARK: - Internal Extraction & Heading Inference

    private func extract(pdf: PDFDocument, fallbackTitle: String?) -> ExtractedPDFDocument {
        let metadataTitle = (pdf.documentAttributes?[PDFDocumentAttribute.titleAttribute] as? String)?
            .trimmingCharacters(in: .whitespacesAndNewlines)

        var pages: [ExtractedPDFPage] = []
        pages.reserveCapacity(pdf.pageCount)

        for zeroBasedIndex in 0..<pdf.pageCount {
            let pageNumber = zeroBasedIndex + 1
            guard let page = pdf.page(at: zeroBasedIndex) else { continue }

            let formatted = extractFormattedPage(page)
            pages.append(
                ExtractedPDFPage(
                    pageNumber: pageNumber,
                    text: formatted.markdownText,
                    inferredHeadings: formatted.inferredHeadings
                )
            )
        }

        let firstHeading = pages.lazy.flatMap(\.inferredHeadings).first
        let resolvedTitle: String?
        if let metadataTitle, !metadataTitle.isEmpty {
            resolvedTitle = metadataTitle
        } else if let firstHeading, !firstHeading.isEmpty {
            resolvedTitle = firstHeading
        } else if let fallbackTitle, !fallbackTitle.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            resolvedTitle = fallbackTitle.trimmingCharacters(in: .whitespacesAndNewlines)
        } else {
            resolvedTitle = nil
        }

        return ExtractedPDFDocument(title: resolvedTitle, pageCount: pdf.pageCount, pages: pages)
    }

    private struct LineMetric {
        let text: String
        let fontSize: CGFloat?
        let isBold: Bool
    }

    private func extractFormattedPage(_ page: PDFPage) -> (markdownText: String, inferredHeadings: [String]) {
        let metrics = extractLineMetrics(from: page)
        guard !metrics.isEmpty else {
            return ("", [])
        }

        // Compute character-weighted median body font size across non-empty lines when font metadata exists.
        let fontSizes: [CGFloat] = metrics.flatMap { metric -> [CGFloat] in
            guard let size = metric.fontSize, size > 0 else { return [] }
            let weight = max(1, min(metric.text.count, 40))
            return Array(repeating: size, count: weight)
        }.sorted()
        let bodyFontSize: CGFloat? = fontSizes.isEmpty ? nil : fontSizes[fontSizes.count / 2]

        var outputLines: [String] = []
        var inferredHeadings: [String] = []

        for (index, metric) in metrics.enumerated() {
            let trimmed = metric.text.trimmingCharacters(in: .whitespaces)
            if trimmed.isEmpty {
                outputLines.append("")
                continue
            }

            // Already formatted with a valid CommonMark ATX heading (`# Title`, never `#include <stdio.h>`).
            if let heading = DocumentChunker.parseATXHeading(trimmed) {
                outputLines.append(trimmed)
                inferredHeadings.append(heading.title)
                continue
            }

            if let headingLevel = inferHeadingLevel(
                metric: metric,
                index: index,
                allMetrics: metrics,
                bodyFontSize: bodyFontSize
            ) {
                let prefix = String(repeating: "#", count: headingLevel)
                outputLines.append("")
                outputLines.append("\(prefix) \(trimmed)")
                outputLines.append("")
                inferredHeadings.append(trimmed)
            } else {
                outputLines.append(trimmed)
            }
        }

        let normalized = outputLines
            .joined(separator: "\n")
            .replacingOccurrences(of: #"\n{3,}"#, with: "\n\n", options: .regularExpression)
            .trimmingCharacters(in: .whitespacesAndNewlines)

        return (normalized, inferredHeadings)
    }

    private func extractLineMetrics(from page: PDFPage) -> [LineMetric] {
        if let attributed = page.attributedString, attributed.length > 0 {
            let rawString = attributed.string
                .replacingOccurrences(of: "\r\n", with: "\n")
                .replacingOccurrences(of: "\r", with: "\n")

            // Use NSString ranges directly on `attributed.string` so UTF-16 offsets align reliably.
            let nsText = attributed.string as NSString
            let fontKey = NSAttributedString.Key("NSFont")
            var metrics: [LineMetric] = []

            var cursor = 0
            while cursor < nsText.length {
                let lineRange = nsText.lineRange(for: NSRange(location: cursor, length: 0))
                let rawLine = nsText.substring(with: lineRange)
                    .trimmingCharacters(in: .newlines)
                let trimmed = rawLine.trimmingCharacters(in: .whitespaces)

                if trimmed.isEmpty {
                    metrics.append(LineMetric(text: "", fontSize: nil, isBold: false))
                } else {
                    let style = dominantFontStyle(in: attributed, range: lineRange, fontKey: fontKey)
                    metrics.append(LineMetric(text: trimmed, fontSize: style.size, isBold: style.isBold))
                }

                let nextCursor = NSMaxRange(lineRange)
                if nextCursor <= cursor { break }
                cursor = nextCursor
            }

            if metrics.contains(where: { !$0.text.isEmpty }) {
                return metrics
            }
            if !rawString.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                return rawString.components(separatedBy: "\n").map {
                    LineMetric(text: $0.trimmingCharacters(in: .whitespaces), fontSize: nil, isBold: false)
                }
            }
        }

        guard let plain = page.string else { return [] }
        return plain
            .replacingOccurrences(of: "\r\n", with: "\n")
            .replacingOccurrences(of: "\r", with: "\n")
            .components(separatedBy: "\n")
            .map { LineMetric(text: $0.trimmingCharacters(in: .whitespaces), fontSize: nil, isBold: false) }
    }

    private func dominantFontStyle(
        in attributed: NSAttributedString,
        range: NSRange,
        fontKey: NSAttributedString.Key
    ) -> (size: CGFloat?, isBold: Bool) {
        var bestSize: CGFloat?
        var bestBold = false
        var longestRun = 0

        attributed.enumerateAttribute(fontKey, in: range, options: []) { value, subrange, _ in
            guard let value else { return }
            let cfValue = value as CFTypeRef
            guard CFGetTypeID(cfValue) == CTFontGetTypeID() else { return }
            let ctFont = unsafeDowncast(cfValue, to: CTFont.self)
            let size = CTFontGetSize(ctFont)
            let traits = CTFontGetSymbolicTraits(ctFont)
            let isBold = traits.contains(.traitBold)

            if subrange.length > longestRun {
                longestRun = subrange.length
                bestSize = size
                bestBold = isBold
            }
        }

        return (bestSize, bestBold)
    }

    private func inferHeadingLevel(
        metric: LineMetric,
        index: Int,
        allMetrics: [LineMetric],
        bodyFontSize: CGFloat?
    ) -> Int? {
        let text = metric.text
        guard text.count >= 3, text.count <= 100 else { return nil }
        guard text.rangeOfCharacter(from: .letters) != nil else { return nil }

        // Reject lines that look like regular terminal sentences or bullet entries.
        if text.hasSuffix(".") || text.hasSuffix(",") || text.hasSuffix(";") {
            return nil
        }
        if text.hasPrefix("- ") || text.hasPrefix("* ") || text.hasPrefix("• ") || text.hasPrefix("#") {
            return nil
        }

        // Signal 1: Font size clearly larger than body font size.
        if let size = metric.fontSize, let body = bodyFontSize, body > 0 {
            if size >= body * 1.45 {
                return 1
            }
            if size >= body * 1.15 {
                return 2
            }
            if metric.isBold && size >= body * 0.98 && text.count <= 80 {
                return 3
            }
        }

        // Signal 2: Structural heuristic (numbered section header or all-caps title) followed by prose.
        let hasSubsequentProse = allMetrics[(index + 1)...].contains { next in
            !next.text.isEmpty && next.text.count >= 30
        }
        guard hasSubsequentProse else { return nil }

        if text.range(of: #"^(?:Chapter|Section)\s+\d+"#, options: [.regularExpression, .caseInsensitive]) != nil {
            return 2
        }
        if text.range(of: #"^\d+(?:\.\d+)*\s+[A-Z]"#, options: .regularExpression) != nil {
            return 2
        }

        let letters = text.unicodeScalars.filter { CharacterSet.letters.contains($0) }
        if letters.count >= 4, letters.allSatisfy({ CharacterSet.uppercaseLetters.contains($0) }) {
            return 2
        }

        return nil
    }
}
