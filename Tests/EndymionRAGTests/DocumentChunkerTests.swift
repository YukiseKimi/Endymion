import CoreGraphics
import CoreText
import Foundation
import Testing
@testable import EndymionRAG

@Suite("DocumentChunker & PDFDocumentExtractor", .timeLimit(.minutes(1)))
struct DocumentChunkerTests {
    @Test("Preserves nested Markdown heading hierarchy and ignores headings inside fenced code blocks")
    func headingHierarchyAndCodeFenceIsolation() {
        let markdown = """
        # Systems Architecture

        ## Memory Hierarchy

        L1 caches sit closest to each execution core.

        ### Cache Lines

        ```c
        # Not a Markdown heading
        ## Also inside C comment or preprocessor
        #define CACHE_LINE_BYTES 128
        ```

        ## Virtual Memory

        ### Page Tables

        Multi-level radix trees map virtual pages to physical frames.
        """

        let chunker = DocumentChunker(configuration: .init(targetChunkCharacters: 1_000, overlapCharacters: 100))
        let chunks = chunker.chunkMarkdown(markdown)

        let headingPaths = chunks.map(\.headingPath)
        #expect(headingPaths == [
            "Systems Architecture > Memory Hierarchy",
            "Systems Architecture > Memory Hierarchy > Cache Lines",
            "Systems Architecture > Virtual Memory > Page Tables"
        ])
        #expect(chunks[1].content.contains("#define CACHE_LINE_BYTES 128"))
        #expect(!headingPaths.contains(where: { $0.contains("Not a Markdown heading") }))
    }

    @Test("Never splits oversized Swift/C fenced code blocks (backticks, tildes, and nested 4-backtick fences)")
    func neverSplitsFencedCodeBlocks() throws {
        let longSwiftBody = (1...12)
            .map { "    let slot\($0) = atomicCounter\($0).load(ordering: .acquiring) // line \($0)" }
            .joined(separator: "\n")

        let markdown = """
        # Concurrency

        Introductory prose before a long Swift fenced block.

        ```swift
        func readAllCounters() -> Int {
        \(longSwiftBody)
            return slot1 + slot12
        }
        ```

        ~~~c
        // Tilde-fenced C snippet that also exceeds the chunk size cap
        struct PaddedCounter {
            _Alignas(128) unsigned long long value;
            unsigned char padding[120];
        };
        unsigned long long increment_counter(struct PaddedCounter *c) {
            return __atomic_add_fetch(&c->value, 1, __ATOMIC_RELEASE);
        }
        ~~~

        ````markdown
        Outer four-backtick fence containing a nested three-backtick example:
        ```swift
        let inner = "must stay inside the outer fence"
        ```
        Closing prose still inside the four-backtick fence.
        ````
        """

        // Use a tight target limit smaller than each code block to force splitting decisions.
        let chunker = DocumentChunker(configuration: .init(targetChunkCharacters: 160, overlapCharacters: 30))
        let chunks = chunker.chunkMarkdown(markdown)

        let swiftChunk = try #require(chunks.first { $0.content.contains("func readAllCounters()") })
        #expect(swiftChunk.content.contains("```swift"))
        #expect(swiftChunk.content.contains("return slot1 + slot12"))
        #expect(swiftChunk.content.hasSuffix("```"))

        let cChunk = try #require(chunks.first { $0.content.contains("struct PaddedCounter") })
        #expect(cChunk.content.contains("~~~c"))
        #expect(cChunk.content.contains("__ATOMIC_RELEASE"))
        #expect(cChunk.content.hasSuffix("~~~"))

        let nestedFenceChunk = try #require(chunks.first { $0.content.contains("Outer four-backtick fence") })
        #expect(nestedFenceChunk.content.contains("````markdown"))
        #expect(nestedFenceChunk.content.contains("Closing prose still inside the four-backtick fence."))
        #expect(nestedFenceChunk.content.hasSuffix("````"))
    }

    @Test("Never splits oversized display math blocks ($$...$$) and ignores escaped dollars or inline-code delimiters")
    func neverSplitsDisplayMathBlocks() throws {
        let markdown = """
        # Spaced Repetition Math

        A learner paying \\$100 for flashcards still forgets unless intervals grow exponentially.
        Markdown authors wrap display equations in `$$` delimiters without opening a math block here.

        $$
        R(t, S) = \\left(1 + \\frac{19}{81} \\cdot \\frac{t}{S}\\right)^{-0.5}
        \\\\
        S'_{r}(D, S, R, G) = S \\cdot \\left(e^{w_8} \\cdot (11 - D) \\cdot S^{-w_9} \\cdot (e^{w_{10}(1 - R)} - 1) + 1\\right)
        $$

        Following prose explains how retrievability decays over elapsed days.
        """

        let chunker = DocumentChunker(configuration: .init(targetChunkCharacters: 120, overlapCharacters: 20))
        let chunks = chunker.chunkMarkdown(markdown)

        let mathChunk = try #require(chunks.first { $0.content.contains("R(t, S)") })
        #expect(mathChunk.content.contains("S'_{r}(D, S, R, G)"))
        #expect(mathChunk.content.hasPrefix("$$"))
        #expect(mathChunk.content.hasSuffix("$$"))

        // Verify escaped dollars and inline-code `$$` stayed prose and did not swallow subsequent text.
        let escapedDollarChunk = try #require(chunks.first { $0.content.contains("\\$100") })
        #expect(!escapedDollarChunk.content.contains("S'_{r}"))
        let trailingProseChunk = try #require(chunks.first { $0.content.contains("Following prose explains") })
        #expect(!trailingProseChunk.content.contains("$$"))
    }

    @Test("Splits oversized prose cleanly on sentence boundaries with non-empty word-aligned overlap")
    func splitsOversizedProseWithOverlap() throws {
        let sentences = (1...14).map { idx in
            "Sentence \(idx) describes how modern store buffers delay memory visibility across Apple Silicon cores."
        }
        let markdown = "# Store Buffers\n\n" + sentences.joined(separator: " ")

        let chunker = DocumentChunker(configuration: .init(targetChunkCharacters: 280, overlapCharacters: 80))
        let chunks = chunker.chunkMarkdown(markdown)

        #expect(chunks.count >= 4)
        #expect(chunks.allSatisfy { $0.headingPath == "Store Buffers" })
        #expect(chunks.allSatisfy { $0.content.count <= 280 })
        #expect(chunks.first?.content.contains("Sentence 1 ") == true)
        #expect(chunks.last?.content.contains("Sentence 14 ") == true)

        // Verify overlap carries trailing context from chunk N into chunk N+1 without cutting words.
        for pair in zip(chunks, chunks.dropFirst()) {
            let priorWords = pair.0.content.split(whereSeparator: \.isWhitespace).map(String.init)
            let lastWords = Array(priorWords.suffix(3)).joined(separator: " ")
            #expect(pair.1.content.contains(lastWords))
        }
    }

    @Test("Prose overlap never slices backward into a preceding atomic code block and preserves double-backtick spans")
    func overlapNeverSlicesAtomicBlocksAndPreservesDoubleBackticks() throws {
        let markdown = """
        # Memory Alignment

        ```c
        struct CachePadded {
            alignas(128) uint64_t a;
        };
        ```

        Short tail note.

        A subsequent explanation mentions ``foo. bar`` as a single inline code span and discusses how cache coherence protocols keep independent lines isolated across cores without splitting inside the double-backtick expression.
        """

        let chunker = DocumentChunker(configuration: .init(targetChunkCharacters: 160, overlapCharacters: 80))
        let chunks = chunker.chunkMarkdown(markdown)
        #expect(chunks.count >= 2)

        // Chunk 0 holds the fenced C block + short tail note; subsequent chunks MUST NOT contain any fragment of the fence or C struct.
        let codeChunkIndex = try #require(chunks.firstIndex { $0.content.contains("struct CachePadded") })
        #expect(chunks[codeChunkIndex].content.contains("```c"))
        #expect(chunks[codeChunkIndex].content.contains("```"))

        for trailingChunk in chunks.dropFirst(codeChunkIndex + 1) {
            #expect(!trailingChunk.content.contains("```"))
            #expect(!trailingChunk.content.contains("CachePadded"))
            #expect(!trailingChunk.content.contains("alignas(128)"))
        }

        // Double-backtick inline span ``foo. bar`` must stay intact inside a single chunk.
        #expect(chunks.contains { $0.content.contains("``foo. bar``") })
    }

    @Test("Computes stable SHA-256 hashes matching CryptoKit across strings and streamed files")
    func sha256HashStability() throws {
        let expectedHelloHash = "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824"
        #expect(DocumentChunker.sha256Hex(of: "hello") == expectedHelloHash)

        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("endymion-hash-test-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let fileURL = tempDir.appendingPathComponent("sample.txt")
        try Data("hello".utf8).write(to: fileURL)

        let fileHash = try DocumentChunker.sha256Hex(forFileAt: fileURL)
        #expect(fileHash == expectedHelloHash)
    }

    @Test("PDFDocumentExtractor extracts 1-indexed pages, infers headings, and rejects invalid PDFs")
    func pdfPageExtractionAndErrorHandling() throws {
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("endymion-pdf-test-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let pdfURL = tempDir.appendingPathComponent("os-notes.pdf")
        try Self.writeTwoPageTestPDF(
            to: pdfURL,
            documentTitle: "Operating Systems Notes",
            page1Heading: "Virtual Memory Translation",
            page1Body: "Hardware page tables translate virtual page numbers into physical frames cached in the TLB.",
            page2Heading: "Write-Ahead Logging",
            page2Body: "Before dirty buffer pool pages flush to disk, log records force sequentially to durable storage."
        )

        let extractor = PDFDocumentExtractor()
        let (title, chunks) = try extractor.extractAndChunk(from: pdfURL)

        #expect(title == "Operating Systems Notes")

        let page1Chunks = chunks.filter { $0.pageNumber == 1 }
        let page2Chunks = chunks.filter { $0.pageNumber == 2 }
        #expect(!page1Chunks.isEmpty)
        #expect(!page2Chunks.isEmpty)
        #expect(page1Chunks.contains { $0.content.contains("Hardware page tables translate") })
        #expect(page2Chunks.contains { $0.content.contains("dirty buffer pool pages flush") })
        #expect(page1Chunks.contains { $0.headingPath.contains("Virtual Memory Translation") })
        #expect(page2Chunks.contains { $0.headingPath.contains("Write-Ahead Logging") })

        // Verify unreadable / corrupt PDF throws typed error.
        let corruptURL = tempDir.appendingPathComponent("corrupt.pdf")
        try Data("not a valid pdf file".utf8).write(to: corruptURL)
        #expect(throws: DocumentExtractionError.unreadablePDF(corruptURL)) {
            _ = try extractor.extract(from: corruptURL)
        }
    }

    @Test("PDFDocumentExtractor does not treat C preprocessor directives like #include as Markdown headings or titles")
    func pdfPreprocessorDirectivesNotTreatedAsHeadings() throws {
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("endymion-pdf-c-test-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let pdfURL = tempDir.appendingPathComponent("c-snippet.pdf")
        try Self.writeSinglePageUniformFontPDF(
            to: pdfURL,
            lines: [
                "#include <stdio.h>",
                "#define CACHE_LINE 128",
                "int main(void) { printf(\"hello\\n\"); return 0; }"
            ]
        )

        let extractor = PDFDocumentExtractor()
        let extracted = try extractor.extract(from: pdfURL)
        let page = try #require(extracted.pages.first)

        #expect(!page.inferredHeadings.contains(where: { $0.contains("include") || $0.contains("define") }))
        #expect(extracted.title == "c-snippet")
        #expect(page.text.contains("#include <stdio.h>"))
    }

    static func writeSinglePageUniformFontPDF(to url: URL, lines: [String]) throws {
        var mediaBox = CGRect(x: 0, y: 0, width: 612, height: 792)
        guard let context = CGContext(url as CFURL, mediaBox: &mediaBox, nil) else {
            throw DocumentExtractionError.unreadablePDF(url)
        }

        let bodyFont = CTFontCreateWithName("Helvetica" as CFString, 12.0, nil)
        context.beginPDFPage(nil)
        let attributed = NSAttributedString(
            string: lines.joined(separator: "\n"),
            attributes: [NSAttributedString.Key(kCTFontAttributeName as String): bodyFont]
        )
        let framesetter = CTFramesetterCreateWithAttributedString(attributed as CFAttributedString)
        let path = CGPath(rect: CGRect(x: 54, y: 54, width: 504, height: 684), transform: nil)
        let frame = CTFramesetterCreateFrame(framesetter, CFRange(location: 0, length: 0), path, nil)
        CTFrameDraw(frame, context)
        context.endPDFPage()
        context.closePDF()
    }

    // MARK: - Headless CoreGraphics + CoreText PDF Fixture Builder

    static func writeTwoPageTestPDF(
        to url: URL,
        documentTitle: String,
        page1Heading: String,
        page1Body: String,
        page2Heading: String,
        page2Body: String
    ) throws {
        var mediaBox = CGRect(x: 0, y: 0, width: 612, height: 792)
        let auxiliaryInfo: CFDictionary = [
            kCGPDFContextTitle: documentTitle
        ] as CFDictionary

        guard let context = CGContext(url as CFURL, mediaBox: &mediaBox, auxiliaryInfo) else {
            throw DocumentExtractionError.unreadablePDF(url)
        }

        let pages: [(heading: String, body: String)] = [
            (page1Heading, page1Body),
            (page2Heading, page2Body)
        ]

        let headingFont = CTFontCreateWithName("Helvetica-Bold" as CFString, 20.0, nil)
        let bodyFont = CTFontCreateWithName("Helvetica" as CFString, 12.0, nil)

        for page in pages {
            context.beginPDFPage(nil)

            let attributed = NSMutableAttributedString()
            attributed.append(
                NSAttributedString(
                    string: page.heading + "\n\n",
                    attributes: [NSAttributedString.Key(kCTFontAttributeName as String): headingFont]
                )
            )
            attributed.append(
                NSAttributedString(
                    string: page.body,
                    attributes: [NSAttributedString.Key(kCTFontAttributeName as String): bodyFont]
                )
            )

            let framesetter = CTFramesetterCreateWithAttributedString(attributed as CFAttributedString)
            let path = CGPath(rect: CGRect(x: 54, y: 54, width: 504, height: 684), transform: nil)
            let frame = CTFramesetterCreateFrame(framesetter, CFRange(location: 0, length: 0), path, nil)
            CTFrameDraw(frame, context)

            context.endPDFPage()
        }

        context.closePDF()
    }
}
