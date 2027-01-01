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

/// Thread-safe offline mock DNS resolver mapping hostnames to deterministic IP lists.
private final class MockHostResolver: HostResolver, Sendable {
    private let resolvedHosts = Mutex<[String]>([])
    private let handler: @Sendable (String) async throws -> [String]

    init(defaultAddresses: [String] = ["93.184.216.34"]) {
        self.handler = { _ in defaultAddresses }
    }

    init(handler: @escaping @Sendable (String) async throws -> [String]) {
        self.handler = handler
    }

    var callCount: Int {
        resolvedHosts.withLock { $0.count }
    }

    func resolveAddresses(host: String) async throws -> [String] {
        resolvedHosts.withLock { $0.append(host) }
        return try await handler(host)
    }
}

/// Offline `URLProtocol` stub keyed by unique host so parallel Swift Testing suites never collide.
private final class StubURLProtocol: URLProtocol, @unchecked Sendable {
    enum StubAction: Sendable {
        case response(statusCode: Int, headers: [String: String], chunks: [Data])
        case redirect(location: String, statusCode: Int)
    }

    private static let handlers = Mutex<[String: @Sendable (URLRequest) -> StubAction]>([:])

    static func register(host: String, handler: @escaping @Sendable (URLRequest) -> StubAction) {
        handlers.withLock { $0[host.lowercased()] = handler }
    }

    static func unregister(host: String) {
        handlers.withLock { _ = $0.removeValue(forKey: host.lowercased()) }
    }

    static func makeStubbedSession() -> URLSession {
        let config = URLSessionConfiguration.ephemeral
        config.protocolClasses = [StubURLProtocol.self]
        return URLSession(configuration: config)
    }

    override class func canInit(with request: URLRequest) -> Bool {
        true
    }

    override class func canonicalRequest(for request: URLRequest) -> URLRequest {
        request
    }

    override func startLoading() {
        guard let url = request.url, let host = url.host?.lowercased() else {
            client?.urlProtocol(self, didFailWithError: URLError(.badURL))
            return
        }

        let handler = Self.handlers.withLock { $0[host] }
        guard let handler else {
            client?.urlProtocol(self, didFailWithError: URLError(.cannotFindHost))
            return
        }

        switch handler(request) {
        case .redirect(let location, let statusCode):
            guard let targetURL = URL(string: location),
                  let redirectResponse = HTTPURLResponse(
                      url: url,
                      statusCode: statusCode,
                      httpVersion: "HTTP/1.1",
                      headerFields: ["Location": location]
                  )
            else {
                client?.urlProtocol(self, didFailWithError: URLError(.badServerResponse))
                return
            }
            var redirectedRequest = URLRequest(url: targetURL)
            redirectedRequest.httpMethod = "GET"
            client?.urlProtocol(self, wasRedirectedTo: redirectedRequest, redirectResponse: redirectResponse)

        case .response(let statusCode, let headers, let chunks):
            guard let httpResponse = HTTPURLResponse(
                url: url,
                statusCode: statusCode,
                httpVersion: "HTTP/1.1",
                headerFields: headers
            ) else {
                client?.urlProtocol(self, didFailWithError: URLError(.badServerResponse))
                return
            }
            client?.urlProtocol(self, didReceive: httpResponse, cacheStoragePolicy: .notAllowed)
            for chunk in chunks {
                client?.urlProtocol(self, didLoad: chunk)
            }
            client?.urlProtocolDidFinishLoading(self)
        }
    }

    override func stopLoading() {}
}

@Suite("Offline-Gated WebDocsFetcher", .timeLimit(.minutes(1)))
struct WebDocsFetcherTests {
    private func makeHTTPResponse(
        url: URL,
        statusCode: Int = 200,
        contentType: String? = "text/html; charset=utf-8"
    ) throws -> HTTPURLResponse {
        var headers: [String: String] = [:]
        if let contentType {
            headers["Content-Type"] = contentType
        }
        return try #require(HTTPURLResponse(
            url: url,
            statusCode: statusCode,
            httpVersion: "HTTP/1.1",
            headerFields: headers
        ))
    }

    @Test("Hard-blocks fetching when allowOnlineDocs is false without invoking resolver or transport")
    func offlineModeHardBlocksTransport() async throws {
        let resolver = MockHostResolver()
        let transport = MockWebDocsTransport { url in
            let response = try self.makeHTTPResponse(url: url)
            return (Data("<p>Should never be fetched</p>".utf8), response)
        }
        let fetcher = WebDocsFetcher(policy: .offline, transport: transport, resolver: resolver)
        let url = try #require(URL(string: "https://docs.swift.org/swift-book/"))

        await #expect(throws: WebDocsError.offlineModeEnabled) {
            try await fetcher.fetch(url: url, toolName: "Swift", toolVersion: "6.2")
        }
        #expect(resolver.callCount == 0)
        #expect(transport.callCount == 0)
    }

    @Test("Rejects non-HTTPS schemes (http, file, ftp) before touching resolver or transport")
    func rejectsDisallowedSchemes() async throws {
        let resolver = MockHostResolver()
        let transport = MockWebDocsTransport { url in
            let response = try self.makeHTTPResponse(url: url)
            return (Data("ok".utf8), response)
        }
        let fetcher = WebDocsFetcher(
            policy: DocsPolicy(allowOnlineDocs: true),
            transport: transport,
            resolver: resolver
        )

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
        #expect(resolver.callCount == 0)
        #expect(transport.callCount == 0)
    }

    @Test("Blocks loopback, private RFC1918, link-local, extended IPv6, single-label, and .local hosts while allowing public CIDR boundaries")
    func ssrfHostFilteringAndCIDRBoundaries() async throws {
        let resolver = MockHostResolver()
        let transport = MockWebDocsTransport { url in
            let response = try self.makeHTTPResponse(url: url, contentType: "text/plain")
            return (Data("Public docs content".utf8), response)
        }
        let fetcher = WebDocsFetcher(
            policy: DocsPolicy(allowOnlineDocs: true),
            transport: transport,
            resolver: resolver
        )

        let blockedHosts = [
            "https://localhost/docs",
            "https://localhost./docs",
            "https://api.localhost/docs",
            "https://mac-mini.local/docs",
            "https://intranet/docs",
            "https://metadata/latest",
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
            "https://[fec0::1]/site-local",
            "https://[fc00::1]/ula",
            "https://[100::1]/discard",
            "https://[2002:7f00:0001::1]/6to4",
            "https://[64:ff9b:1::1]/local-nat64",
            "https://[::ffff:127.0.0.1]/mapped-loopback",
            "https://[::ffff:0:127.0.0.1]/siit"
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
        #expect(resolver.callCount == 0)
        #expect(transport.callCount == 0)

        // Verify adjacent public IPs outside 172.16.0.0/12 are NOT falsely blocked.
        for allowedRaw in ["https://172.15.0.1/docs", "https://172.32.0.1/docs"] {
            let url = try #require(URL(string: allowedRaw))
            let payload = try await fetcher.fetch(url: url, toolName: "PublicTool", toolVersion: "1.0")
            #expect(payload.content == "Public docs content")
        }
        #expect(transport.callCount == 2)
    }

    @Test("DNS-aware SSRF defense blocks public hostnames resolving to private, metadata, 6to4, or empty address sets")
    func dnsResolverBlocksPrivateAndEmptyResolutions() async throws {
        let transport = MockWebDocsTransport { url in
            let response = try self.makeHTTPResponse(url: url, contentType: "text/plain")
            return (Data("Should not be reached".utf8), response)
        }

        let maliciousResolutions: [(String, [String])] = [
            ("rebind-loopback.example", ["127.0.0.1"]),
            ("rebind-metadata.example", ["93.184.216.34", "169.254.169.254"]),
            ("rebind-6to4.example", ["2002:7f00:0001::1"]),
            ("rebind-local-nat64.example", ["64:ff9b:1::1"]),
            ("rebind-siit.example", ["::ffff:0:127.0.0.1"]),
            ("rebind-sitelocal.example", ["fec0::1"]),
            ("rebind-discard.example", ["100::1"]),
            ("empty-dns.example", [])
        ]

        for (hostname, resolvedIPs) in maliciousResolutions {
            let resolver = MockHostResolver { _ in resolvedIPs }
            let fetcher = WebDocsFetcher(
                policy: DocsPolicy(allowOnlineDocs: true),
                transport: transport,
                resolver: resolver
            )
            let url = try #require(URL(string: "https://\(hostname)/docs"))
            await #expect(throws: WebDocsError.disallowedHost(hostname)) {
                try await fetcher.fetch(url: url, toolName: "Test", toolVersion: "1.0")
            }
            #expect(resolver.callCount == 1)
        }
        #expect(transport.callCount == 0)
    }

    @Test("URLSessionWebDocsTransport enforces offline mode, blocks 302 redirect to 127.0.0.1 with disallowedHost, enforces hop cap, and enforces streaming maxBytes")
    func urlSessionTransportEnforcesPolicyRedirectsAndChunkedMaxBytes() async throws {
        let resolver = MockHostResolver(defaultAddresses: ["93.184.216.34"])
        let session = StubURLProtocol.makeStubbedSession()
        defer { session.finishTasksAndInvalidate() }

        // 1. Offline mode hard-blocked at transport boundary.
        let offlineTransport = URLSessionWebDocsTransport(
            policy: .offline,
            resolver: resolver,
            session: session
        )
        let offlineURL = try #require(URL(string: "https://offline-check.example/doc"))
        await #expect(throws: WebDocsError.offlineModeEnabled) {
            try await offlineTransport.fetch(url: offlineURL)
        }

        // 2. 302 redirect to https://127.0.0.1/secret throws exact WebDocsError.disallowedHost("127.0.0.1").
        let ssrfHost = "redirect-ssrf-\(UUID().uuidString.lowercased()).example"
        StubURLProtocol.register(host: ssrfHost) { _ in
            .redirect(location: "https://127.0.0.1/secret", statusCode: 302)
        }
        defer { StubURLProtocol.unregister(host: ssrfHost) }

        let onlineTransport = URLSessionWebDocsTransport(
            policy: DocsPolicy(allowOnlineDocs: true, maxBytes: 1024, maxRedirects: 2),
            resolver: resolver,
            session: session
        )
        let ssrfStartURL = try #require(URL(string: "https://\(ssrfHost)/start"))
        await #expect(throws: WebDocsError.disallowedHost("127.0.0.1")) {
            try await onlineTransport.fetch(url: ssrfStartURL)
        }

        // 3. Redirect chain exceeding maxRedirects (2) throws WebDocsError.tooManyRedirects(maxRedirects: 2).
        let hopHost = "redirect-loop-\(UUID().uuidString.lowercased()).example"
        StubURLProtocol.register(host: hopHost) { req in
            let nextHop = (Int(req.url?.lastPathComponent ?? "0") ?? 0) + 1
            return .redirect(location: "https://\(hopHost)/\(nextHop)", statusCode: 302)
        }
        defer { StubURLProtocol.unregister(host: hopHost) }

        let hopStartURL = try #require(URL(string: "https://\(hopHost)/0"))
        await #expect(throws: WebDocsError.tooManyRedirects(maxRedirects: 2)) {
            try await onlineTransport.fetch(url: hopStartURL)
        }

        // 4. Chunked streaming response without Content-Length exceeding maxBytes (64) cancels mid-stream.
        let streamHost = "chunked-cap-\(UUID().uuidString.lowercased()).example"
        StubURLProtocol.register(host: streamHost) { _ in
            .response(
                statusCode: 200,
                headers: ["Content-Type": "text/plain"],
                chunks: [
                    Data(repeating: UInt8(ascii: "A"), count: 30),
                    Data(repeating: UInt8(ascii: "B"), count: 30),
                    Data(repeating: UInt8(ascii: "C"), count: 30)
                ]
            )
        }
        defer { StubURLProtocol.unregister(host: streamHost) }

        let cappedTransport = URLSessionWebDocsTransport(
            policy: DocsPolicy(allowOnlineDocs: true, maxBytes: 64),
            resolver: resolver,
            session: session
        )
        let streamURL = try #require(URL(string: "https://\(streamHost)/stream"))
        await #expect(throws: WebDocsError.responseTooLarge(actualBytes: 90, maxBytes: 64)) {
            try await cappedTransport.fetch(url: streamURL)
        }

        // 5. Same chunked stream under generous cap (128 bytes) succeeds and preserves exact chunks.
        let okTransport = URLSessionWebDocsTransport(
            policy: DocsPolicy(allowOnlineDocs: true, maxBytes: 128),
            resolver: resolver,
            session: session
        )
        let (receivedData, receivedResponse) = try await okTransport.fetch(url: streamURL)
        #expect(receivedResponse.statusCode == 200)
        #expect(receivedData.count == 90)
    }

    @Test("Blocks responses whose final redirected URL targets a disallowed private host")
    func blocksDisallowedRedirectDestination() async throws {
        let resolver = MockHostResolver()
        let redirectedURL = try #require(URL(string: "https://127.0.0.1/admin"))
        let transport = MockWebDocsTransport { _ in
            let response = try self.makeHTTPResponse(url: redirectedURL)
            return (Data("<h1>Internal Secret</h1>".utf8), response)
        }
        let fetcher = WebDocsFetcher(
            policy: DocsPolicy(allowOnlineDocs: true),
            transport: transport,
            resolver: resolver
        )
        let publicURL = try #require(URL(string: "https://docs.example.com/release"))

        await #expect(throws: WebDocsError.disallowedHost("127.0.0.1")) {
            try await fetcher.fetch(url: publicURL, toolName: "Example", toolVersion: "2.0")
        }
    }

    @Test("Strips scripts (including '<!--' literals), styles, nested SVGs, comments, NUL entities; preserves <pre> indentation; computes stable SHA-256")
    func stripsHTMLPreservesPreAndComputesStableSHA256() async throws {
        let htmlA = """
        <!doctype html>
        <html>
          <head>
            <!-- <title>Commented Fake Title</title> -->
            <svg><g><svg><title>Nested Icon Title</title></svg></g><text>Hidden SVG</text></svg>
            <title>  Swift 6.2 &amp; Concurrency Guide  </title>
            <style type="text/css">
              body { background: #000; }
              .nav { display: none; }
            </style>
            <script>
              const nonce = "aaa-111";
              const commentPrefix = "<!--";
              if (1 < 2) { console.log("<p>injected</p>"); }
            </script>
          </head>
          <body>
            <h1>Structured Concurrency</h1>
            <p>Use <code>Sendable</code> types &amp;lt;safely&amp;gt;&#0;&#x0; across actors.</p>
            <pre><code>func add(_ a: Int, _ b: Int) -> Int {
            return a + b
        }</code></pre>
            <ul>
              <li>Prefer task groups over detached tasks.</li>
              <li>Check cancellation cooperatively.</li>
            </ul>
            <!-- build timestamp 100 -->
          </body>
        </html>
        """

        // Identical documentation content with a different dynamic script nonce and comment.
        let htmlB = htmlA
            .replacingOccurrences(of: "aaa-111", with: "zzz-999")
            .replacingOccurrences(of: "timestamp 100", with: "timestamp 999")

        let url = try #require(URL(string: "https://docs.swift.org/concurrency"))
        let fixedDate = Date(timeIntervalSince1970: 1_750_000_000)
        let resolver = MockHostResolver()

        let transportA = MockWebDocsTransport { reqURL in
            (Data(htmlA.utf8), try self.makeHTTPResponse(url: reqURL))
        }
        let transportB = MockWebDocsTransport { reqURL in
            (Data(htmlB.utf8), try self.makeHTTPResponse(url: reqURL))
        }

        let payloadA = try await WebDocsFetcher(
            policy: DocsPolicy(allowOnlineDocs: true),
            transport: transportA,
            resolver: resolver
        ).fetch(url: url, toolName: "Swift", toolVersion: "6.2", now: fixedDate)

        let payloadB = try await WebDocsFetcher(
            policy: DocsPolicy(allowOnlineDocs: true),
            transport: transportB,
            resolver: resolver
        ).fetch(url: url, toolName: "Swift", toolVersion: "6.2", now: fixedDate)

        #expect(payloadA.title == "Swift 6.2 & Concurrency Guide")
        #expect(!payloadA.content.contains("background: #000"))
        #expect(!payloadA.content.contains("aaa-111"))
        #expect(!payloadA.content.contains("injected"))
        #expect(!payloadA.content.contains("Hidden SVG"))
        #expect(!payloadA.content.contains("build timestamp"))
        #expect(!payloadA.content.contains("\u{0}"))
        #expect(!payloadA.content.contains("&#0;"))
        #expect(!payloadA.content.contains("<h1>"))
        #expect(!payloadA.content.contains("<code>"))
        #expect(payloadA.content.contains("# Structured Concurrency"))
        #expect(payloadA.content.contains("Use Sendable types &lt;safely&gt; across actors."))
        #expect(payloadA.content.contains("    return a + b"))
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
        let resolver = MockHostResolver()
        let url = try #require(URL(string: "https://docs.example.com/large"))
        let body = Data(repeating: UInt8(ascii: "A"), count: 101)
        let transport = MockWebDocsTransport { reqURL in
            (body, try self.makeHTTPResponse(url: reqURL, contentType: "text/plain"))
        }

        let strictFetcher = WebDocsFetcher(
            policy: DocsPolicy(allowOnlineDocs: true, maxBytes: 100),
            transport: transport,
            resolver: resolver
        )
        await #expect(throws: WebDocsError.responseTooLarge(actualBytes: 101, maxBytes: 100)) {
            try await strictFetcher.fetch(url: url, toolName: "Example", toolVersion: "1.0")
        }

        // Exact boundary (101 bytes with maxBytes == 101) succeeds.
        let exactFetcher = WebDocsFetcher(
            policy: DocsPolicy(allowOnlineDocs: true, maxBytes: 101),
            transport: transport,
            resolver: resolver
        )
        let payload = try await exactFetcher.fetch(url: url, toolName: "Example", toolVersion: "1.0")
        #expect(payload.rawByteCount == 101)
        #expect(payload.content.count == 101)
    }

    @Test("Preserves generics like Array<T> for text/markdown and application/json while rejecting binary MIME types")
    func mimeAllowlistAndRawPreservation() async throws {
        let resolver = MockHostResolver()

        // 1. text/markdown preserves generics.
        let mdURL = try #require(URL(string: "https://raw.githubusercontent.com/org/repo/main/NOTES.md"))
        let markdown = """
        # Swift 6 Notes

        Use `Array<Int>` and `Dictionary<String, Sendable>` safely.
        """
        let mdTransport = MockWebDocsTransport { reqURL in
            (Data(markdown.utf8), try self.makeHTTPResponse(url: reqURL, contentType: "text/markdown; charset=utf-8"))
        }
        let mdPayload = try await WebDocsFetcher(
            policy: DocsPolicy(allowOnlineDocs: true),
            transport: mdTransport,
            resolver: resolver
        ).fetch(url: mdURL, toolName: "Swift", toolVersion: "6.0")
        #expect(mdPayload.title == "Swift 6 Notes")
        #expect(mdPayload.content.contains("Array<Int>"))
        #expect(mdPayload.content.contains("Dictionary<String, Sendable>"))

        // 2. application/json preserves <T> generics without HTML tag stripping.
        let jsonURL = try #require(URL(string: "https://docs.example.com/api.json"))
        let jsonDoc = #"{"signature":"func map<T>(_ transform: (Element) -> T) -> [T]"}"#
        let jsonTransport = MockWebDocsTransport { reqURL in
            (Data(jsonDoc.utf8), try self.makeHTTPResponse(url: reqURL, contentType: "application/json; charset=utf-8"))
        }
        let jsonPayload = try await WebDocsFetcher(
            policy: DocsPolicy(allowOnlineDocs: true),
            transport: jsonTransport,
            resolver: resolver
        ).fetch(url: jsonURL, toolName: "Swift", toolVersion: "6.0")
        #expect(jsonPayload.content.contains("func map<T>"))

        // 3. Binary MIME types (PDF, PNG, octet-stream) are rejected with unsupportedContentType.
        let rejectedMIMEs = ["application/pdf", "image/png", "application/octet-stream"]
        for mime in rejectedMIMEs {
            let binURL = try #require(URL(string: "https://docs.example.com/asset"))
            let binTransport = MockWebDocsTransport { reqURL in
                (Data([0x25, 0x50, 0x44, 0x46]), try self.makeHTTPResponse(url: reqURL, contentType: mime))
            }
            let fetcher = WebDocsFetcher(
                policy: DocsPolicy(allowOnlineDocs: true),
                transport: binTransport,
                resolver: resolver
            )
            await #expect(throws: WebDocsError.unsupportedContentType(mime)) {
                try await fetcher.fetch(url: binURL, toolName: "Swift", toolVersion: "6.0")
            }
        }
    }

    @Test("Rejects non-2xx HTTP status codes")
    func rejectsHTTPErrorStatus() async throws {
        let resolver = MockHostResolver()
        let url = try #require(URL(string: "https://docs.example.com/missing"))
        let transport = MockWebDocsTransport { reqURL in
            (Data("Not Found".utf8), try self.makeHTTPResponse(url: reqURL, statusCode: 404))
        }

        let fetcher = WebDocsFetcher(
            policy: DocsPolicy(allowOnlineDocs: true),
            transport: transport,
            resolver: resolver
        )
        await #expect(throws: WebDocsError.httpStatusError(statusCode: 404, url: url)) {
            try await fetcher.fetch(url: url, toolName: "Example", toolVersion: "1.0")
        }
    }
}
