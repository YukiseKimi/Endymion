import CryptoKit
import Foundation
import Synchronization
import Testing
@testable import EndymionTools

/// Thread-safe offline mock transport recording every attempted fetch URL.
private final class MockWebDocsTransport: WebDocsTransport, Sendable {
    private let requestedURLs = Mutex<[URL]>([])
    private let responder: @Sendable (URL) async throws -> (Data, HTTPURLResponse)

    init(responder: @escaping @Sendable (URL) async throws -> (Data, HTTPURLResponse)) {
        self.responder = responder
    }

    var callCount: Int {
        requestedURLs.withLock { $0.count }
    }

    func fetch(url: URL) async throws -> (Data, HTTPURLResponse) {
        requestedURLs.withLock { $0.append(url) }
        return try await responder(url)
    }
}

@Suite("Offline-Gated WebDocsFetcher", .timeLimit(.minutes(1)))
struct WebDocsFetcherTests {
    private func makeHTTPResponse(
        url: URL,
        statusCode: Int = 200,
        contentType: String = "text/html; charset=utf-8"
    ) throws -> HTTPURLResponse {
        try #require(HTTPURLResponse(
            url: url,
            statusCode: statusCode,
            httpVersion: "HTTP/1.1",
            headerFields: ["Content-Type": contentType]
        ))
    }

    @Test("Hard-blocks fetching when allowOnlineDocs is false without invoking transport")
    func offlineModeHardBlocksTransport() async throws {
        let transport = MockWebDocsTransport { url in
            let response = try self.makeHTTPResponse(url: url)
            return (Data("<p>Should never be fetched</p>".utf8), response)
        }
        let fetcher = WebDocsFetcher(policy: .offline, transport: transport)
        let url = try #require(URL(string: "https://docs.swift.org/swift-book/"))

        await #expect(throws: WebDocsError.offlineModeEnabled) {
            try await fetcher.fetch(url: url, toolName: "Swift", toolVersion: "6.2")
        }
        #expect(transport.callCount == 0)
    }

    @Test("Rejects non-HTTPS schemes (http, file, ftp) before touching transport")
    func rejectsDisallowedSchemes() async throws {
        let transport = MockWebDocsTransport { url in
            let response = try self.makeHTTPResponse(url: url)
            return (Data("ok".utf8), response)
        }
        let fetcher = WebDocsFetcher(policy: DocsPolicy(allowOnlineDocs: true), transport: transport)

        let blockedURLs = [
            "http://docs.swift.org/swift-book/",
            "file:///etc/passwd",
            "ftp://files.example.com/manual.txt"
        ]

        for raw in blockedURLs {
            let url = try #require(URL(string: raw))
            do {
                _ = try await fetcher.fetch(url: url, toolName: "Swift", toolVersion: "6.2")
                Issue.record("Expected disallowedScheme for \(raw)")
            } catch let error as WebDocsError {
                guard case .disallowedScheme = error else {
                    Issue.record("Expected disallowedScheme for \(raw), got \(error)")
                    continue
                }
            }
        }
        #expect(transport.callCount == 0)
    }

    @Test("Blocks loopback, private RFC1918, link-local, IPv6 local, and .local hosts while allowing public CIDR boundaries")
    func ssrfHostFilteringAndCIDRBoundaries() async throws {
        let transport = MockWebDocsTransport { url in
            let response = try self.makeHTTPResponse(url: url, contentType: "text/plain")
            return (Data("Public docs content".utf8), response)
        }
        let fetcher = WebDocsFetcher(policy: DocsPolicy(allowOnlineDocs: true), transport: transport)

        let blockedHosts = [
            "https://localhost/docs",
            "https://localhost./docs",
            "https://api.localhost/docs",
            "https://mac-mini.local/docs",
            "https://127.0.0.1/docs",
            "https://127.42.99.1/docs",
            "https://[::1]/docs",
            "https://169.254.169.254/latest/meta-data/",
            "https://10.0.0.1/internal",
            "https://192.168.1.1/router",
            "https://172.16.0.1/private",
            "https://172.31.255.254/private",
            "https://0.0.0.0/zero",
            "https://[fe80::1]/link-local",
            "https://[fc00::1]/ula",
            "https://[::ffff:127.0.0.1]/mapped-loopback"
        ]

        for raw in blockedHosts {
            let url = try #require(URL(string: raw))
            do {
                _ = try await fetcher.fetch(url: url, toolName: "Test", toolVersion: "1.0")
                Issue.record("Expected disallowedHost for \(raw)")
            } catch let error as WebDocsError {
                guard case .disallowedHost = error else {
                    Issue.record("Expected disallowedHost for \(raw), got \(error)")
                    continue
                }
            }
        }
        #expect(transport.callCount == 0)

        // Verify adjacent public IPs outside 172.16.0.0/12 are NOT falsely blocked.
        for allowedRaw in ["https://172.15.0.1/docs", "https://172.32.0.1/docs"] {
            let url = try #require(URL(string: allowedRaw))
            let payload = try await fetcher.fetch(url: url, toolName: "PublicTool", toolVersion: "1.0")
            #expect(payload.content == "Public docs content")
        }
        #expect(transport.callCount == 2)
    }

    @Test("Blocks responses whose final redirected URL targets a disallowed private host")
    func blocksDisallowedRedirectDestination() async throws {
        let redirectedURL = try #require(URL(string: "https://127.0.0.1/admin"))
        let transport = MockWebDocsTransport { _ in
            let response = try self.makeHTTPResponse(url: redirectedURL)
            return (Data("<h1>Internal Secret</h1>".utf8), response)
        }
        let fetcher = WebDocsFetcher(policy: DocsPolicy(allowOnlineDocs: true), transport: transport)
        let publicURL = try #require(URL(string: "https://docs.example.com/release"))

        do {
            _ = try await fetcher.fetch(url: publicURL, toolName: "Example", toolVersion: "2.0")
            Issue.record("Expected disallowedHost for redirected response URL")
        } catch let error as WebDocsError {
            guard case .disallowedHost(let host) = error else {
                Issue.record("Expected disallowedHost, got \(error)")
                return
            }
            #expect(host == "127.0.0.1")
        }
    }

    @Test("Strips scripts, styles, comments, and tags; extracts title; decodes entities once; computes stable SHA-256")
    func stripsHTMLAndComputesStableSHA256() async throws {
        let htmlA = """
        <!doctype html>
        <html>
          <head>
            <!-- <title>Commented Fake Title</title> -->
            <svg><title>Icon Title</title></svg>
            <title>  Swift 6.2 &amp; Concurrency Guide  </title>
            <style type="text/css">
              body { background: #000; }
              .nav { display: none; }
            </style>
            <script>
              const nonce = "aaa-111";
              if (1 < 2) { console.log("<p>injected</p>"); }
            </script>
          </head>
          <body>
            <!-- build timestamp 100 -->
            <h1>Structured Concurrency</h1>
            <p>Use <code>Sendable</code> types &amp;lt;safely&amp;gt; across actors.</p>
            <ul>
              <li>Prefer task groups over detached tasks.</li>
              <li>Check cancellation cooperatively.</li>
            </ul>
          </body>
        </html>
        """

        // Identical documentation content with a different dynamic script nonce and comment.
        let htmlB = htmlA
            .replacingOccurrences(of: "aaa-111", with: "zzz-999")
            .replacingOccurrences(of: "timestamp 100", with: "timestamp 999")

        let url = try #require(URL(string: "https://docs.swift.org/concurrency"))
        let fixedDate = Date(timeIntervalSince1970: 1_750_000_000)

        let transportA = MockWebDocsTransport { reqURL in
            (Data(htmlA.utf8), try self.makeHTTPResponse(url: reqURL))
        }
        let transportB = MockWebDocsTransport { reqURL in
            (Data(htmlB.utf8), try self.makeHTTPResponse(url: reqURL))
        }

        let payloadA = try await WebDocsFetcher(policy: DocsPolicy(allowOnlineDocs: true), transport: transportA)
            .fetch(url: url, toolName: "Swift", toolVersion: "6.2", now: fixedDate)
        let payloadB = try await WebDocsFetcher(policy: DocsPolicy(allowOnlineDocs: true), transport: transportB)
            .fetch(url: url, toolName: "Swift", toolVersion: "6.2", now: fixedDate)

        #expect(payloadA.title == "Swift 6.2 & Concurrency Guide")
        #expect(!payloadA.content.contains("background: #000"))
        #expect(!payloadA.content.contains("aaa-111"))
        #expect(!payloadA.content.contains("injected"))
        #expect(!payloadA.content.contains("build timestamp"))
        #expect(!payloadA.content.contains("<h1>"))
        #expect(!payloadA.content.contains("<code>"))
        #expect(payloadA.content.contains("# Structured Concurrency"))
        #expect(payloadA.content.contains("Use Sendable types &lt;safely&gt; across actors."))
        #expect(payloadA.content.contains("- Prefer task groups over detached tasks."))
        #expect(payloadA.content.contains("- Check cancellation cooperatively."))

        // Verify SHA-256 matches independent CryptoKit computation and is stable across script nonce changes.
        let expectedDigest = SHA256.hash(data: Data(payloadA.content.utf8))
            .map { String(format: "%02x", $0) }
            .joined()
        #expect(payloadA.contentSHA256 == expectedDigest)
        #expect(payloadA.contentSHA256.count == 64)
        #expect(payloadA.contentSHA256 == payloadB.contentSHA256)
        #expect(payloadA.toolName == "Swift")
        #expect(payloadA.toolVersion == "6.2")
        #expect(payloadA.fetchedAt == fixedDate)
    }

    @Test("Enforces maxBytes cap and rejects oversized payloads")
    func enforcesMaxBytesCap() async throws {
        let url = try #require(URL(string: "https://docs.example.com/large"))
        let body = Data(repeating: UInt8(ascii: "A"), count: 101)
        let transport = MockWebDocsTransport { reqURL in
            (body, try self.makeHTTPResponse(url: reqURL, contentType: "text/plain"))
        }

        let strictFetcher = WebDocsFetcher(
            policy: DocsPolicy(allowOnlineDocs: true, maxBytes: 100),
            transport: transport
        )
        await #expect(throws: WebDocsError.responseTooLarge(actualBytes: 101, maxBytes: 100)) {
            try await strictFetcher.fetch(url: url, toolName: "Example", toolVersion: "1.0")
        }

        // Exact boundary (101 bytes with maxBytes == 101) succeeds.
        let exactFetcher = WebDocsFetcher(
            policy: DocsPolicy(allowOnlineDocs: true, maxBytes: 101),
            transport: transport
        )
        let payload = try await exactFetcher.fetch(url: url, toolName: "Example", toolVersion: "1.0")
        #expect(payload.rawByteCount == 101)
        #expect(payload.content.count == 101)
    }

    @Test("Preserves Markdown generics like Array<Int> when Content-Type is text/markdown")
    func preservesMarkdownContentType() async throws {
        let url = try #require(URL(string: "https://raw.githubusercontent.com/org/repo/main/NOTES.md"))
        let markdown = """
        # Swift 6 Notes

        Use `Array<Int>` and `Dictionary<String, Sendable>` safely.
        """
        let transport = MockWebDocsTransport { reqURL in
            (Data(markdown.utf8), try self.makeHTTPResponse(url: reqURL, contentType: "text/markdown; charset=utf-8"))
        }

        let fetcher = WebDocsFetcher(policy: DocsPolicy(allowOnlineDocs: true), transport: transport)
        let payload = try await fetcher.fetch(url: url, toolName: "Swift", toolVersion: "6.0")

        #expect(payload.title == "Swift 6 Notes")
        #expect(payload.content.contains("Array<Int>"))
        #expect(payload.content.contains("Dictionary<String, Sendable>"))
    }

    @Test("Rejects non-2xx HTTP status codes")
    func rejectsHTTPErrorStatus() async throws {
        let url = try #require(URL(string: "https://docs.example.com/missing"))
        let transport = MockWebDocsTransport { reqURL in
            (Data("Not Found".utf8), try self.makeHTTPResponse(url: reqURL, statusCode: 404))
        }

        let fetcher = WebDocsFetcher(policy: DocsPolicy(allowOnlineDocs: true), transport: transport)
        await #expect(throws: WebDocsError.httpStatusError(statusCode: 404, url: url)) {
            try await fetcher.fetch(url: url, toolName: "Example", toolVersion: "1.0")
        }
    }
}
