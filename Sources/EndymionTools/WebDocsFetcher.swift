import CryptoKit
import Darwin
import Foundation

// MARK: - Transport Protocol & Default URLSession Implementation

/// Abstraction over HTTP fetching so `WebDocsFetcher` tests run 100% offline with mock transports.
public protocol WebDocsTransport: Sendable {
    func fetch(url: URL) async throws -> (Data, HTTPURLResponse)
}

/// Default `URLSession`-backed transport with ephemeral storage and SSRF redirect protection.
public final class URLSessionWebDocsTransport: WebDocsTransport, Sendable {
    private let session: URLSession
    private let policy: DocsPolicy
    private let requestTimeoutSeconds: TimeInterval

    public init(
        policy: DocsPolicy = .offline,
        requestTimeoutSeconds: TimeInterval = 15.0,
        session: URLSession? = nil
    ) {
        self.policy = policy
        self.requestTimeoutSeconds = requestTimeoutSeconds
        if let session {
            self.session = session
        } else {
            let configuration = URLSessionConfiguration.ephemeral
            configuration.timeoutIntervalForRequest = requestTimeoutSeconds
            configuration.timeoutIntervalForResource = max(requestTimeoutSeconds * 2, 30.0)
            configuration.httpCookieStorage = nil
            configuration.urlCache = nil
            self.session = URLSession(configuration: configuration)
        }
    }

    public func fetch(url: URL) async throws -> (Data, HTTPURLResponse) {
        var request = URLRequest(url: url, cachePolicy: .reloadIgnoringLocalCacheData, timeoutInterval: requestTimeoutSeconds)
        request.httpMethod = "GET"
        request.setValue("EndymionTutor/1.0", forHTTPHeaderField: "User-Agent")
        request.setValue("text/html, text/markdown, text/plain;q=0.9", forHTTPHeaderField: "Accept")

        let redirectGuard = RedirectPolicyDelegate(policy: policy)
        let (asyncBytes, response) = try await session.bytes(for: request, delegate: redirectGuard)
        guard let httpResponse = response as? HTTPURLResponse else {
            throw WebDocsError.nonHTTPResponse
        }
        if httpResponse.expectedContentLength > Int64(policy.maxBytes) {
            throw WebDocsError.responseTooLarge(
                actualBytes: Int(httpResponse.expectedContentLength),
                maxBytes: policy.maxBytes
            )
        }

        var data = Data()
        if httpResponse.expectedContentLength > 0 {
            data.reserveCapacity(min(Int(httpResponse.expectedContentLength), policy.maxBytes))
        }
        for try await byte in asyncBytes {
            if data.count >= policy.maxBytes {
                throw WebDocsError.responseTooLarge(
                    actualBytes: data.count + 1,
                    maxBytes: policy.maxBytes
                )
            }
            data.append(byte)
        }
        return (data, httpResponse)
    }
}

private final class RedirectPolicyDelegate: NSObject, URLSessionTaskDelegate, Sendable {
    private let policy: DocsPolicy

    init(policy: DocsPolicy) {
        self.policy = policy
    }

    func urlSession(
        _ session: URLSession,
        task: URLSessionTask,
        willPerformHTTPRedirection response: HTTPURLResponse,
        newRequest request: URLRequest
    ) async -> URLRequest? {
        guard let targetURL = request.url else { return nil }
        do {
            try policy.validate(url: targetURL)
            return request
        } catch {
            return nil
        }
    }
}

// MARK: - Policy, Errors & Fetched Payload

/// Security and offline-gating policy governing `fetch_latest_docs`.
public struct DocsPolicy: Sendable, Codable, Equatable {
    public static let defaultMaxBytes: Int = 2 * 1024 * 1024 // 2 MiB
    public static let offline = DocsPolicy(allowOnlineDocs: false)

    public let allowOnlineDocs: Bool
    public let maxBytes: Int
    public let allowedSchemes: Set<String>

    public init(
        allowOnlineDocs: Bool = false,
        maxBytes: Int = DocsPolicy.defaultMaxBytes,
        allowedSchemes: Set<String> = ["https"]
    ) {
        self.allowOnlineDocs = allowOnlineDocs
        self.maxBytes = max(1, maxBytes)
        self.allowedSchemes = Set(allowedSchemes.map { $0.lowercased() })
    }

    /// Validates that online docs are permitted and that `url` uses an allowed scheme and public host.
    public func validate(url: URL) throws {
        guard allowOnlineDocs else {
            throw WebDocsError.offlineModeEnabled
        }

        guard let scheme = url.scheme?.lowercased(), !scheme.isEmpty else {
            throw WebDocsError.invalidURL(url.absoluteString)
        }
        guard allowedSchemes.contains(scheme) else {
            throw WebDocsError.disallowedScheme(scheme)
        }

        guard let rawHost = url.host(percentEncoded: false), !rawHost.isEmpty else {
            throw WebDocsError.invalidURL(url.absoluteString)
        }

        let host = Self.canonicalHost(rawHost)
        guard !host.isEmpty else {
            throw WebDocsError.invalidURL(url.absoluteString)
        }

        if Self.isDisallowedHost(host) {
            throw WebDocsError.disallowedHost(host)
        }
    }

    private static func canonicalHost(_ rawHost: String) -> String {
        var host = rawHost.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if host.hasPrefix("[") && host.hasSuffix("]") && host.count >= 2 {
            host.removeFirst()
            host.removeLast()
        }
        while host.hasSuffix(".") {
            host.removeLast()
        }
        return host
    }

    private static func isDisallowedHost(_ host: String) -> Bool {
        if host == "localhost"
            || host.hasSuffix(".localhost")
            || host == "local"
            || host.hasSuffix(".local")
            || host == "internal"
            || host.hasSuffix(".internal")
        {
            return true
        }

        // Check IPv4 (including shorthand/numeric forms via inet_aton and strict dotted-quad via inet_pton).
        var ipv4 = in_addr()
        if inet_pton(AF_INET, host, &ipv4) == 1 || inet_aton(host, &ipv4) != 0 {
            let value = UInt32(bigEndian: ipv4.s_addr)
            let b0 = UInt8((value >> 24) & 0xFF)
            let b1 = UInt8((value >> 16) & 0xFF)
            let b2 = UInt8((value >> 8) & 0xFF)
            let b3 = UInt8(value & 0xFF)
            return isDisallowedIPv4(b0: b0, b1: b1, b2: b2, b3: b3)
        }

        // Check IPv6 (strip optional scope/zone ID such as %en0).
        let ipv6Candidate = host.split(separator: "%", maxSplits: 1).first.map(String.init) ?? host
        var ipv6 = in6_addr()
        if inet_pton(AF_INET6, ipv6Candidate, &ipv6) == 1 {
            let bytes = withUnsafeBytes(of: &ipv6) { Array($0) }
            return isDisallowedIPv6(bytes)
        }

        return false
    }

    private static func isDisallowedIPv4(b0: UInt8, b1: UInt8, b2: UInt8, b3 _: UInt8) -> Bool {
        // 0.0.0.0/8 (unspecified / current network)
        if b0 == 0 { return true }
        // 10.0.0.0/8 (RFC 1918 private)
        if b0 == 10 { return true }
        // 100.64.0.0/10 (RFC 6598 CGNAT)
        if b0 == 100 && (64...127).contains(b1) { return true }
        // 127.0.0.0/8 (loopback)
        if b0 == 127 { return true }
        // 169.254.0.0/16 (link-local / cloud metadata)
        if b0 == 169 && b1 == 254 { return true }
        // 172.16.0.0/12 (RFC 1918 private)
        if b0 == 172 && (16...31).contains(b1) { return true }
        // 192.0.0.0/24 (IETF protocol assignments)
        if b0 == 192 && b1 == 0 && b2 == 0 { return true }
        // 192.168.0.0/16 (RFC 1918 private)
        if b0 == 192 && b1 == 168 { return true }
        // 198.18.0.0/15 (benchmarking)
        if b0 == 198 && (b1 == 18 || b1 == 19) { return true }
        // 224.0.0.0/4 (multicast) and 240.0.0.0/4 (reserved / broadcast)
        if b0 >= 224 { return true }
        return false
    }

    private static func isDisallowedIPv6(_ bytes: [UInt8]) -> Bool {
        guard bytes.count == 16 else { return true }

        let prefix15Zero = bytes[0..<15].allSatisfy { $0 == 0 }
        // :: (unspecified) and ::1 (loopback)
        if prefix15Zero && (bytes[15] == 0 || bytes[15] == 1) {
            return true
        }
        // fc00::/7 (unique local addresses)
        if (bytes[0] & 0xFE) == 0xFC {
            return true
        }
        // fe80::/10 (link-local)
        if bytes[0] == 0xFE && (bytes[1] & 0xC0) == 0x80 {
            return true
        }
        // ff00::/8 (multicast)
        if bytes[0] == 0xFF {
            return true
        }
        // ::ffff:0:0/96 (IPv4-mapped IPv6)
        if bytes[0..<10].allSatisfy({ $0 == 0 }) && bytes[10] == 0xFF && bytes[11] == 0xFF {
            return isDisallowedIPv4(b0: bytes[12], b1: bytes[13], b2: bytes[14], b3: bytes[15])
        }
        // ::/96 (deprecated IPv4-compatible IPv6)
        if bytes[0..<12].allSatisfy({ $0 == 0 }) {
            return isDisallowedIPv4(b0: bytes[12], b1: bytes[13], b2: bytes[14], b3: bytes[15])
        }
        // 64:ff9b::/96 (NAT64 well-known prefix)
        if bytes[0] == 0x00 && bytes[1] == 0x64 && bytes[2] == 0xFF && bytes[3] == 0x9B
            && bytes[4..<12].allSatisfy({ $0 == 0 })
        {
            return isDisallowedIPv4(b0: bytes[12], b1: bytes[13], b2: bytes[14], b3: bytes[15])
        }
        return false
    }
}

/// Errors raised by `WebDocsFetcher` and `DocsPolicy`.
public enum WebDocsError: Error, LocalizedError, Sendable, Equatable {
    case offlineModeEnabled
    case invalidURL(String)
    case disallowedScheme(String)
    case disallowedHost(String)
    case nonHTTPResponse
    case httpStatusError(statusCode: Int, url: URL)
    case responseTooLarge(actualBytes: Int, maxBytes: Int)
    case emptyContent(URL)

    public var errorDescription: String? {
        switch self {
        case .offlineModeEnabled:
            return "Online documentation fetching is disabled in Offline Mode."
        case .invalidURL(let raw):
            return "Invalid documentation URL: '\(raw)'."
        case .disallowedScheme(let scheme):
            return "URL scheme '\(scheme)' is not allowed; only HTTPS documentation URLs are permitted."
        case .disallowedHost(let host):
            return "Host '\(host)' is blocked because it resolves to a local, private, or link-local address."
        case .nonHTTPResponse:
            return "Documentation transport returned a non-HTTP response."
        case .httpStatusError(let statusCode, let url):
            return "Failed to fetch documentation from '\(url.absoluteString)' (HTTP \(statusCode))."
        case .responseTooLarge(let actualBytes, let maxBytes):
            return "Documentation response (\(actualBytes) bytes) exceeds the configured \(maxBytes)-byte limit."
        case .emptyContent(let url):
            return "No readable text content could be extracted from '\(url.absoluteString)'."
        }
    }
}

/// Clean, version-tagged documentation payload ready to cache into `EndymionRAG` (`STUDY_DOCUMENT`).
public struct FetchedDocPayload: Sendable, Codable, Equatable {
    public let sourceURL: URL
    public let finalURL: URL
    public let toolName: String
    public let toolVersion: String
    public let title: String?
    public let content: String
    public let contentSHA256: String
    public let contentType: String?
    public let rawByteCount: Int
    public let fetchedAt: Date

    public init(
        sourceURL: URL,
        finalURL: URL,
        toolName: String,
        toolVersion: String,
        title: String?,
        content: String,
        contentSHA256: String,
        contentType: String?,
        rawByteCount: Int,
        fetchedAt: Date
    ) {
        self.sourceURL = sourceURL
        self.finalURL = finalURL
        self.toolName = toolName
        self.toolVersion = toolVersion
        self.title = title
        self.content = content
        self.contentSHA256 = contentSHA256
        self.contentType = contentType
        self.rawByteCount = rawByteCount
        self.fetchedAt = fetchedAt
    }
}

// MARK: - Opt-In Offline-Gated Web Docs Fetcher

/// Fetches, sanitizes, and hashes official HTTPS documentation pages when online mode is explicitly enabled.
public struct WebDocsFetcher: Sendable {
    public let policy: DocsPolicy
    private let transport: any WebDocsTransport

    public init(
        policy: DocsPolicy = .offline,
        transport: (any WebDocsTransport)? = nil
    ) {
        self.policy = policy
        self.transport = transport ?? URLSessionWebDocsTransport(policy: policy)
    }

    /// Executes a decoded `fetch_latest_docs` tool invocation under `policy`.
    public func fetch(
        _ arguments: FetchLatestDocsArguments,
        now: Date = Date()
    ) async throws -> FetchedDocPayload {
        guard policy.allowOnlineDocs else {
            throw WebDocsError.offlineModeEnabled
        }
        try arguments.validate()

        let trimmed = arguments.urlOrQuery.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let url = URL(string: trimmed) else {
            throw WebDocsError.invalidURL(arguments.urlOrQuery)
        }
        return try await fetch(
            url: url,
            toolName: arguments.toolName,
            toolVersion: arguments.toolVersion,
            now: now
        )
    }

    /// Fetches and extracts clean readable text/Markdown from `url` after strict offline & SSRF checks.
    public func fetch(
        url: URL,
        toolName: String,
        toolVersion: String,
        now: Date = Date()
    ) async throws -> FetchedDocPayload {
        try policy.validate(url: url)

        let (data, response) = try await transport.fetch(url: url)

        let finalURL = response.url ?? url
        try policy.validate(url: finalURL)

        guard (200..<300).contains(response.statusCode) else {
            throw WebDocsError.httpStatusError(statusCode: response.statusCode, url: finalURL)
        }

        if data.count > policy.maxBytes {
            throw WebDocsError.responseTooLarge(actualBytes: data.count, maxBytes: policy.maxBytes)
        }

        let contentType = response.value(forHTTPHeaderField: "Content-Type")
        let rawText = String(data: data, encoding: .utf8)
            ?? String(data: data, encoding: .isoLatin1)
            ?? String(decoding: data, as: UTF8.self)

        let extracted: ExtractedDocument
        if Self.isPlainOrMarkdownContentType(contentType) {
            extracted = HTMLTextExtractor.extractPlainText(rawText)
        } else {
            extracted = HTMLTextExtractor.extractHTML(rawText)
        }

        guard !extracted.content.isEmpty else {
            throw WebDocsError.emptyContent(finalURL)
        }

        let contentHash = Self.sha256Hex(of: extracted.content)

        return FetchedDocPayload(
            sourceURL: url,
            finalURL: finalURL,
            toolName: toolName.trimmingCharacters(in: .whitespacesAndNewlines),
            toolVersion: toolVersion.trimmingCharacters(in: .whitespacesAndNewlines),
            title: extracted.title,
            content: extracted.content,
            contentSHA256: contentHash,
            contentType: contentType,
            rawByteCount: data.count,
            fetchedAt: now
        )
    }

    /// Computes a deterministic lowercase 64-character SHA-256 hex digest using `CryptoKit`.
    public static func sha256Hex(of text: String) -> String {
        sha256Hex(of: Data(text.utf8))
    }

    /// Computes a deterministic lowercase 64-character SHA-256 hex digest over raw bytes using `CryptoKit`.
    public static func sha256Hex(of data: Data) -> String {
        let hexDigits: [Character] = Array("0123456789abcdef")
        let digest = SHA256.hash(data: data)
        var result = String()
        result.reserveCapacity(64)
        for byte in digest {
            result.append(hexDigits[Int(byte >> 4)])
            result.append(hexDigits[Int(byte & 0x0F)])
        }
        return result
    }

    private static func isPlainOrMarkdownContentType(_ contentType: String?) -> Bool {
        guard let mime = contentType?.split(separator: ";").first?
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        else {
            return false
        }
        return mime == "text/plain" || mime == "text/markdown" || mime == "text/x-markdown"
    }
}

// MARK: - Deterministic HTML -> Readable Plain Text / Markdown Extractor

private struct ExtractedDocument: Sendable {
    let title: String?
    let content: String
}

private enum HTMLTextExtractor {
    private static let titleRegex = try! NSRegularExpression(
        pattern: #"<title\b[^>]*>(.*?)</title>"#,
        options: [.caseInsensitive, .dotMatchesLineSeparators]
    )
    private static let strippedBlockRegexes: [NSRegularExpression] = [
        try! NSRegularExpression(
            pattern: #"<!--.*?-->"#,
            options: [.dotMatchesLineSeparators]
        ),
        try! NSRegularExpression(
            pattern: #"<script\b[^>]*>.*?(?:</script\s*>|$)"#,
            options: [.caseInsensitive, .dotMatchesLineSeparators]
        ),
        try! NSRegularExpression(
            pattern: #"<style\b[^>]*>.*?(?:</style\s*>|$)"#,
            options: [.caseInsensitive, .dotMatchesLineSeparators]
        ),
        try! NSRegularExpression(
            pattern: #"<noscript\b[^>]*>.*?(?:</noscript\s*>|$)"#,
            options: [.caseInsensitive, .dotMatchesLineSeparators]
        ),
        try! NSRegularExpression(
            pattern: #"<svg\b[^>]*>.*?(?:</svg\s*>|$)"#,
            options: [.caseInsensitive, .dotMatchesLineSeparators]
        )
    ]
    private static let headingOpenRegex = try! NSRegularExpression(
        pattern: #"<h([1-6])\b[^>]*>"#,
        options: [.caseInsensitive]
    )
    private static let headingCloseRegex = try! NSRegularExpression(
        pattern: #"</h[1-6]\s*>"#,
        options: [.caseInsensitive]
    )
    private static let listItemOpenRegex = try! NSRegularExpression(
        pattern: #"<li\b[^>]*>"#,
        options: [.caseInsensitive]
    )
    private static let listItemCloseRegex = try! NSRegularExpression(
        pattern: #"</li\s*>"#,
        options: [.caseInsensitive]
    )
    private static let lineBreakRegex = try! NSRegularExpression(
        pattern: #"<br\s*/?>"#,
        options: [.caseInsensitive]
    )
    private static let horizontalRuleRegex = try! NSRegularExpression(
        pattern: #"<hr\s*/?>"#,
        options: [.caseInsensitive]
    )
    private static let blockCloseRegex = try! NSRegularExpression(
        pattern: #"</(?:p|div|section|article|header|footer|main|aside|nav|tr|blockquote|pre|ul|ol|table|dl|dt|dd)\s*>"#,
        options: [.caseInsensitive]
    )
    private static let blockOpenRegex = try! NSRegularExpression(
        pattern: #"<(?:p|div|section|article|tr|blockquote|pre)\b[^>]*>"#,
        options: [.caseInsensitive]
    )
    private static let tableCellOpenRegex = try! NSRegularExpression(
        pattern: #"<(?:td|th)\b[^>]*>"#,
        options: [.caseInsensitive]
    )
    private static let remainingTagsRegex = try! NSRegularExpression(
        pattern: #"<[^>]+>"#,
        options: [.dotMatchesLineSeparators]
    )
    private static let entityRegex = try! NSRegularExpression(
        pattern: #"&(?:#([0-9]+)|#x([0-9a-fA-F]+)|([a-zA-Z][a-zA-Z0-9]*));"#,
        options: []
    )
    private static let horizontalSpaceRegex = try! NSRegularExpression(
        pattern: "[ \t\u{00A0}]+",
        options: []
    )
    private static let excessNewlinesRegex = try! NSRegularExpression(
        pattern: #"\n{3,}"#,
        options: []
    )

    private static let namedEntities: [String: String] = [
        "amp": "&",
        "lt": "<",
        "gt": ">",
        "quot": "\"",
        "apos": "'",
        "nbsp": " ",
        "mdash": "—",
        "ndash": "–",
        "hellip": "…",
        "copy": "©",
        "reg": "®",
        "trade": "™",
        "bull": "•"
    ]

    static func extractPlainText(_ text: String) -> ExtractedDocument {
        let normalized = text
            .replacingOccurrences(of: "\r\n", with: "\n")
            .replacingOccurrences(of: "\r", with: "\n")
            .trimmingCharacters(in: .whitespacesAndNewlines)

        let title = normalized
            .split(separator: "\n", omittingEmptySubsequences: true)
            .first
            .flatMap { line -> String? in
                let trimmed = line.trimmingCharacters(in: .whitespaces)
                guard trimmed.hasPrefix("#") else { return nil }
                let heading = trimmed.drop(while: { $0 == "#" }).trimmingCharacters(in: .whitespaces)
                return heading.isEmpty ? nil : heading
            }

        return ExtractedDocument(title: title, content: normalized)
    }

    static func extractHTML(_ html: String) -> ExtractedDocument {
        var working = html
        // Strip comments, scripts, styles, noscript, and inline SVG before extracting <title>
        // so commented-out tags or <svg><title> icons cannot hijack the document title.
        for regex in strippedBlockRegexes {
            working = replaceMatches(of: regex, in: working, with: "")
        }

        let title = extractTitle(from: working)
        // Remove <title> from body text so it isn't duplicated at the top of content.
        working = replaceMatches(of: titleRegex, in: working, with: "")

        // Convert headings <h1>..<h6> into Markdown ATX headings.
        working = replaceHeadings(in: working)
        working = replaceMatches(of: headingCloseRegex, in: working, with: "\n\n")
        working = replaceMatches(of: listItemOpenRegex, in: working, with: "\n- ")
        working = replaceMatches(of: listItemCloseRegex, in: working, with: "\n")
        working = replaceMatches(of: lineBreakRegex, in: working, with: "\n")
        working = replaceMatches(of: horizontalRuleRegex, in: working, with: "\n\n---\n\n")
        working = replaceMatches(of: blockCloseRegex, in: working, with: "\n\n")
        working = replaceMatches(of: blockOpenRegex, in: working, with: "\n")
        working = replaceMatches(of: tableCellOpenRegex, in: working, with: " ")
        working = replaceMatches(of: remainingTagsRegex, in: working, with: "")

        working = decodeHTMLEntities(working)
        working = normalizeWhitespace(working)

        return ExtractedDocument(title: title, content: working)
    }

    private static func extractTitle(from html: String) -> String? {
        let nsHTML = html as NSString
        let range = NSRange(location: 0, length: nsHTML.length)
        guard let match = titleRegex.firstMatch(in: html, options: [], range: range),
              match.numberOfRanges > 1,
              match.range(at: 1).location != NSNotFound
        else {
            return nil
        }

        let rawTitle = nsHTML.substring(with: match.range(at: 1))
        let stripped = replaceMatches(of: remainingTagsRegex, in: rawTitle, with: "")
        let decoded = decodeHTMLEntities(stripped)
        let collapsed = replaceMatches(of: horizontalSpaceRegex, in: decoded.replacingOccurrences(of: "\n", with: " "), with: " ")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        return collapsed.isEmpty ? nil : collapsed
    }

    private static func replaceHeadings(in input: String) -> String {
        let nsInput = input as NSString
        let fullRange = NSRange(location: 0, length: nsInput.length)
        let matches = headingOpenRegex.matches(in: input, options: [], range: fullRange)
        guard !matches.isEmpty else { return input }

        var output = String()
        output.reserveCapacity(input.count)
        var cursor = 0

        for match in matches {
            if match.range.location > cursor {
                output.append(nsInput.substring(with: NSRange(location: cursor, length: match.range.location - cursor)))
            }
            let levelString = nsInput.substring(with: match.range(at: 1))
            let level = min(6, max(1, Int(levelString) ?? 1))
            output.append("\n\n")
            output.append(String(repeating: "#", count: level))
            output.append(" ")
            cursor = match.range.location + match.range.length
        }

        if cursor < nsInput.length {
            output.append(nsInput.substring(from: cursor))
        }
        return output
    }

    private static func decodeHTMLEntities(_ input: String) -> String {
        let nsInput = input as NSString
        let fullRange = NSRange(location: 0, length: nsInput.length)
        let matches = entityRegex.matches(in: input, options: [], range: fullRange)
        guard !matches.isEmpty else { return input }

        var output = String()
        output.reserveCapacity(input.count)
        var cursor = 0

        for match in matches {
            if match.range.location > cursor {
                output.append(nsInput.substring(with: NSRange(location: cursor, length: match.range.location - cursor)))
            }

            let decoded: String
            if match.range(at: 1).location != NSNotFound,
               let codePoint = UInt32(nsInput.substring(with: match.range(at: 1)), radix: 10),
               let scalar = UnicodeScalar(codePoint)
            {
                decoded = String(scalar)
            } else if match.range(at: 2).location != NSNotFound,
                      let codePoint = UInt32(nsInput.substring(with: match.range(at: 2)), radix: 16),
                      let scalar = UnicodeScalar(codePoint)
            {
                decoded = String(scalar)
            } else if match.range(at: 3).location != NSNotFound {
                let name = nsInput.substring(with: match.range(at: 3)).lowercased()
                decoded = namedEntities[name] ?? nsInput.substring(with: match.range)
            } else {
                decoded = nsInput.substring(with: match.range)
            }

            output.append(decoded)
            cursor = match.range.location + match.range.length
        }

        if cursor < nsInput.length {
            output.append(nsInput.substring(from: cursor))
        }
        return output
    }

    private static func normalizeWhitespace(_ input: String) -> String {
        let unifiedNewlines = input
            .replacingOccurrences(of: "\r\n", with: "\n")
            .replacingOccurrences(of: "\r", with: "\n")

        let cleanedLines = unifiedNewlines
            .components(separatedBy: "\n")
            .map { line -> String in
                replaceMatches(of: horizontalSpaceRegex, in: line, with: " ")
                    .trimmingCharacters(in: .whitespaces)
            }
            .joined(separator: "\n")

        return replaceMatches(of: excessNewlinesRegex, in: cleanedLines, with: "\n\n")
            .trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private static func replaceMatches(
        of regex: NSRegularExpression,
        in input: String,
        with template: String
    ) -> String {
        let range = NSRange(location: 0, length: (input as NSString).length)
        return regex.stringByReplacingMatches(in: input, options: [], range: range, withTemplate: template)
    }
}
