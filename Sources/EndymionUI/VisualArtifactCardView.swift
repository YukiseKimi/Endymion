import AppKit
import EndymionTools
import SwiftUI

/// Tailored native macOS SwiftUI presentation for every `VisualArtifactKind` emitted by the tutor.
public struct VisualArtifactCardView: View {
    public let artifact: VisualArtifact

    @State private var copiedRecently = false
    @State private var copyTrigger = 0

    public init(artifact: VisualArtifact) {
        self.artifact = artifact
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack(alignment: .center, spacing: 8) {
                Label(kindLabel, systemImage: kindSymbol)
                    .font(.caption.weight(.semibold))
                    .padding(.horizontal, 8)
                    .padding(.vertical, 3)
                    .foregroundStyle(kindColor)
                    .background(kindColor.opacity(0.14), in: .capsule)

                Text(artifact.title)
                    .font(.headline)
                    .lineLimit(2)

                Spacer()

                Button(
                    copiedRecently ? "Copied" : "Copy",
                    systemImage: copiedRecently ? "checkmark" : "doc.on.doc",
                    action: copyArtifactBody
                )
                .buttonStyle(.bordered)
                .controlSize(.small)
                .help("Copy artifact content to clipboard")
            }

            Divider()

            switch artifact.kind {
            case .memoryLayout:
                MemoryLayoutArtifactBodyView(bodyText: artifact.body)
            case .traceTable, .comparisonTable:
                TableArtifactBodyView(bodyText: artifact.body, accentColor: kindColor)
            case .codeDiff:
                CodeDiffArtifactBodyView(bodyText: artifact.body)
            case .mermaid:
                MermaidArtifactBodyView(bodyText: artifact.body)
            }
        }
        .padding(14)
        .background(.background, in: .rect(cornerRadius: 12))
        .overlay {
            RoundedRectangle(cornerRadius: 12)
                .strokeBorder(kindColor.opacity(0.32), lineWidth: 1)
        }
        .task(id: copyTrigger) {
            guard copyTrigger > 0 else { return }
            copiedRecently = true
            try? await Task.sleep(for: .seconds(1.5))
            if !Task.isCancelled {
                copiedRecently = false
            }
        }
    }

    private var kindLabel: String {
        switch artifact.kind {
        case .memoryLayout: "Memory Layout"
        case .traceTable: "Trace Table"
        case .comparisonTable: "Comparison Table"
        case .codeDiff: "Code / Diff"
        case .mermaid: "Mermaid Diagram"
        }
    }

    private var kindSymbol: String {
        switch artifact.kind {
        case .memoryLayout: "memorychip"
        case .traceTable: "tablecells"
        case .comparisonTable: "rectangle.split.2x1"
        case .codeDiff: "chevron.left.forwardslash.chevron.right"
        case .mermaid: "point.3.connected.trianglepath.dotted"
        }
    }

    private var kindColor: Color {
        switch artifact.kind {
        case .memoryLayout: .indigo
        case .traceTable: .teal
        case .comparisonTable: .blue
        case .codeDiff: .orange
        case .mermaid: .purple
        }
    }

    private func copyArtifactBody() {
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(artifact.body, forType: .string)
        copyTrigger &+= 1
    }
}

// MARK: - Memory Layout Card

private struct MemoryLayoutArtifactBodyView: View {
    let bodyText: String

    var body: some View {
        ScrollView([.horizontal, .vertical]) {
            Text(bodyText)
                .font(.system(.callout, design: .monospaced))
                .textSelection(.enabled)
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(12)
        }
        .background(Color.indigo.opacity(0.06), in: .rect(cornerRadius: 8))
        .overlay {
            RoundedRectangle(cornerRadius: 8)
                .strokeBorder(Color.indigo.opacity(0.28), style: StrokeStyle(lineWidth: 1, dash: [4, 2]))
        }
    }
}

// MARK: - Structured Markdown Table Grid

private struct TableArtifactBodyView: View {
    let bodyText: String
    let accentColor: Color

    var body: some View {
        if let table = MarkdownTableParser.parse(bodyText) {
            ScrollView([.horizontal, .vertical]) {
                Grid(alignment: .leading, horizontalSpacing: 14, verticalSpacing: 8) {
                    GridRow {
                        ForEach(indexedItems(table.headers)) { header in
                            Text(header.value)
                                .font(.caption.weight(.bold))
                                .foregroundStyle(accentColor)
                                .padding(.vertical, 4)
                        }
                    }

                    Divider()
                        .gridCellUnsizedAxes(.horizontal)

                    ForEach(indexedRows(table.rows)) { row in
                        GridRow {
                            ForEach(indexedItems(row.cells)) { cell in
                                Text(cell.value)
                                    .font(.system(.caption, design: .monospaced))
                                    .textSelection(.enabled)
                                    .padding(.vertical, 3)
                            }
                        }
                        .padding(.horizontal, 4)
                        .background(
                            row.rowIndex.isMultiple(of: 2)
                                ? Color.clear
                                : Color.secondary.opacity(0.06),
                            in: .rect(cornerRadius: 4)
                        )
                    }
                }
                .padding(10)
            }
            .background(.quaternary.opacity(0.25), in: .rect(cornerRadius: 8))
        } else {
            ScrollView([.horizontal, .vertical]) {
                Text(bodyText)
                    .font(.system(.callout, design: .monospaced))
                    .textSelection(.enabled)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(12)
            }
            .background(.quaternary.opacity(0.25), in: .rect(cornerRadius: 8))
        }
    }

    private func indexedItems(_ values: [String]) -> [IndexedCell] {
        values.enumerated().map { IndexedCell(id: $0.offset, value: $0.element) }
    }

    private func indexedRows(_ rows: [[String]]) -> [IndexedRow] {
        rows.enumerated().map { IndexedRow(id: $0.offset, rowIndex: $0.offset, cells: $0.element) }
    }
}

private struct IndexedCell: Identifiable {
    let id: Int
    let value: String
}

private struct IndexedRow: Identifiable {
    let id: Int
    let rowIndex: Int
    let cells: [String]
}

// MARK: - Syntax-Styled Code & Diff Block

private struct CodeDiffArtifactBodyView: View {
    let bodyText: String

    var body: some View {
        let lines = indexedLines()
        ScrollView([.horizontal, .vertical]) {
            VStack(alignment: .leading, spacing: 2) {
                ForEach(lines) { line in
                    HStack(alignment: .top, spacing: 10) {
                        Text("\(line.number)")
                            .font(.system(.caption2, design: .monospaced))
                            .foregroundStyle(.secondary)
                            .frame(minWidth: 26, alignment: .trailing)

                        Text(line.text.isEmpty ? " " : line.text)
                            .font(.system(.callout, design: .monospaced))
                            .foregroundStyle(lineForeground(for: line.text))
                            .textSelection(.enabled)
                            .frame(maxWidth: .infinity, alignment: .leading)
                    }
                    .padding(.horizontal, 8)
                    .padding(.vertical, 2)
                    .background(lineBackground(for: line.text), in: .rect(cornerRadius: 4))
                }
            }
            .padding(8)
        }
        .background(.quaternary.opacity(0.32), in: .rect(cornerRadius: 8))
    }

    private func indexedLines() -> [NumberedCodeLine] {
        bodyText
            .split(separator: "\n", omittingEmptySubsequences: false)
            .enumerated()
            .map { NumberedCodeLine(id: $0.offset, number: $0.offset + 1, text: String($0.element)) }
    }

    private func lineBackground(for text: String) -> Color {
        if text.hasPrefix("+") && !text.hasPrefix("+++") {
            return Color.green.opacity(0.14)
        }
        if text.hasPrefix("-") && !text.hasPrefix("---") {
            return Color.red.opacity(0.14)
        }
        if text.hasPrefix("@@") {
            return Color.indigo.opacity(0.12)
        }
        return .clear
    }

    private func lineForeground(for text: String) -> Color {
        if text.hasPrefix("+") && !text.hasPrefix("+++") {
            return .green
        }
        if text.hasPrefix("-") && !text.hasPrefix("---") {
            return .red
        }
        if text.hasPrefix("@@") {
            return .indigo
        }
        return .primary
    }
}

private struct NumberedCodeLine: Identifiable {
    let id: Int
    let number: Int
    let text: String
}

// MARK: - Mermaid Diagram Card

private struct MermaidArtifactBodyView: View {
    let bodyText: String

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            let flowEdges = extractFlowEdges()
            if !flowEdges.isEmpty {
                VStack(alignment: .leading, spacing: 4) {
                    Text("Flow Steps")
                        .font(.caption.weight(.semibold))
                        .foregroundStyle(.secondary)
                    ForEach(flowEdges) { edge in
                        Label(edge.summary, systemImage: "arrow.right")
                            .font(.caption)
                            .foregroundStyle(.purple)
                    }
                }
                .padding(8)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(Color.purple.opacity(0.08), in: .rect(cornerRadius: 8))
            }

            ScrollView([.horizontal, .vertical]) {
                Text(bodyText)
                    .font(.system(.callout, design: .monospaced))
                    .textSelection(.enabled)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(10)
            }
            .background(.quaternary.opacity(0.32), in: .rect(cornerRadius: 8))
        }
    }

    private func extractFlowEdges() -> [MermaidFlowEdge] {
        var edges: [MermaidFlowEdge] = []
        for (offset, rawLine) in bodyText.split(separator: "\n").enumerated() {
            let line = rawLine.trimmingCharacters(in: .whitespaces)
            if line.contains("-->") || line.contains("->") {
                edges.append(MermaidFlowEdge(id: offset, summary: line))
            }
        }
        return Array(edges.prefix(8))
    }
}

private struct MermaidFlowEdge: Identifiable {
    let id: Int
    let summary: String
}
