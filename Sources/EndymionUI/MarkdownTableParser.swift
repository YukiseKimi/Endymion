import Foundation

/// Structured table parsed from pipe-delimited Markdown for native SwiftUI `Grid` rendering.
public struct MarkdownTable: Sendable, Equatable {
    public let headers: [String]
    public let rows: [[String]]

    public init(headers: [String], rows: [[String]]) {
        self.headers = headers
        self.rows = rows
    }
}

/// Pure-Swift pipe-delimited Markdown table parser for `.traceTable` and `.comparisonTable` artifacts.
public enum MarkdownTableParser {
    /// Parses the first valid pipe-delimited Markdown table found in `markdown`, or returns `nil`
    /// if the artifact body is free-form text rather than a standard Markdown table.
    public static func parse(_ markdown: String) -> MarkdownTable? {
        let lines = markdown
            .split(separator: "\n", omittingEmptySubsequences: false)
            .map { $0.trimmingCharacters(in: .whitespaces) }
            .filter { !$0.isEmpty }

        guard lines.count >= 2 else {
            return nil
        }

        // Locate header line followed by a separator line like `| --- | :---: |`.
        for index in 0..<(lines.count - 1) {
            let headerCandidate = lines[index]
            let separatorCandidate = lines[index + 1]
            guard headerCandidate.contains("|"),
                  isSeparatorRow(separatorCandidate)
            else {
                continue
            }

            let headers = splitCells(headerCandidate)
            guard !headers.isEmpty else { continue }

            var rows: [[String]] = []
            for rowIndex in (index + 2)..<lines.count {
                let rowLine = lines[rowIndex]
                guard rowLine.contains("|") else { break }
                var cells = splitCells(rowLine)
                if cells.count < headers.count {
                    cells.append(contentsOf: Array(repeating: "", count: headers.count - cells.count))
                } else if cells.count > headers.count {
                    cells = Array(cells.prefix(headers.count))
                }
                rows.append(cells)
            }
            return MarkdownTable(headers: headers, rows: rows)
        }

        return nil
    }

    private static func isSeparatorRow(_ line: String) -> Bool {
        guard line.contains("|"), line.contains("-") else { return false }
        let cells = splitCells(line)
        guard !cells.isEmpty else { return false }
        let allowed = CharacterSet(charactersIn: "-: ")
        return cells.allSatisfy { cell in
            !cell.isEmpty && cell.contains("-") && cell.unicodeScalars.allSatisfy { allowed.contains($0) }
        }
    }

    private static func splitCells(_ line: String) -> [String] {
        var trimmed = line
        if trimmed.hasPrefix("|") {
            trimmed.removeFirst()
        }
        if trimmed.hasSuffix("|") {
            trimmed.removeLast()
        }
        return trimmed
            .split(separator: "|", omittingEmptySubsequences: false)
            .map { $0.trimmingCharacters(in: .whitespaces) }
    }
}
