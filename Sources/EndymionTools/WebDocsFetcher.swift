import CryptoKit
import Darwin
import Foundation
import Synchronization

// MARK: - Host Resolution Protocol & Default POSIX Resolver

/// Resolves a hostname into numeric IPv4/IPv6 address strings for DNS-aware SSRF validation.
public protocol HostResolver: Sendable {
    func resolveAddresses(host: String) async throws -> [String]
}

/// Default POSIX `getaddrinfo`-backed host resolver executed off Swift's cooperative thread pool.
public struct SystemHostResolver: HostResolver, Sendable {
    private static let dnsQueue = DispatchQueue(
        label: "dev.endymion.tools.dns-resolver",
        qos: .userInitiated,
        attributes: .concurrent
    )

    public init() {}

    public func resolveAddresses(host: String) async throws -> [String] {
        try await withCheckedThrowingContinuation { continuation in
            Self.dnsQueue.async {
                var hints = addrinfo()
                hints.ai_family = AF_UNSPEC
                hints.ai_socktype = SOCK_STREAM

                var resultPointer: UnsafeMutablePointer<addrinfo>?
                let status = getaddrinfo(host, nil, &hints, &resultPointer)
                guard status == 0 else {
                    let message = String(cString: gai_strerror(status))
                    continuation.resume(
                        throwing: WebDocsError.dnsResolutionFailed(host: host, detail: message)
                    )
                    return
                }
                defer {
                    if let resultPointer {
                        freeaddrinfo(resultPointer)
                    }
                }

                var addresses: [String] = []
                var seen: Set<String> = []
                var current = resultPointer
                while let ptr = current {
                    let info = ptr.pointee
                    if let addr = info.ai_addr {
                        var hostBuffer = [CChar](repeating: 0, count: Int(NI_MAXHOST))
                        let nameStatus = getnameinfo(
                            addr,
                            info.ai_addrlen,
                            &hostBuffer,
                            socklen_t(hostBuffer.count),
                            nil,
                            0,
                            NI_NUMERICHOST
                        )
                        if nameStatus == 0 {
                            let length = hostBuffer.firstIndex(of: 0) ?? hostBuffer.count
                            let numericAddress = String(
                                decoding: hostBuffer.prefix(length).map(UInt8.init(bitPattern:)),
                                as: UTF8.self
                            )
                            if seen.insert(numericAddress).inserted {
                                addresses.append(numericAddress)
                            }
                        }
                    }
                    current = info.ai_next
                }
                continuation.resume(returning: addresses)
            }
        }
    }
}

// MARK: - Transport Protocol & Default URLSession Implementation

/// Abstraction over HTTP fetching so `WebDocsFetcher` tests run 100% offline with mock transports.
public protocol WebDocsTransport: Sendable {
    func fetch(url: URL) async throws -> (Data, HTTPURLResponse)
}

/// Default `URLSession`-backed transport with ephemeral storage, DNS-aware SSRF redirect
/// validation, redirect hop caps, chunked streaming byte limits, and clean session invalidation.
public final class URLSessionWebDocsTransport: WebDocsTransport, Sendable {
    private let policy: DocsPolicy
    private let resolver: any HostResolver
    private let requestTimeoutSeconds: TimeInterval
    private let injectedSession: URLSession?
    private let ownedSession = Mutex<URLSession?>(nil)

    public init(
        policy: DocsPolicy = .offline,
        resolver: any HostResolver = SystemHostResolver(),
        requestTimeoutSeconds: TimeInterval = 15.0,
        session: URLSession? = nil
    ) {
        self.policy = policy
        self.resolver = resolver
        self.requestTimeoutSeconds = requestTimeoutSeconds
        self.injectedSession = session
    }

    deinit {
        ownedSession.withLock { session in
            session?.finishTasksAndInvalidate()
            session = nil
        }
    }

    public func fetch(url: URL) async throws -> (Data, HTTPURLResponse) {
        try await policy.validate(url: url, resolver: resolver)

        var request = URLRequest(
            url: url,
            cachePolicy: .reloadIgnoringLocalCacheData,
            timeoutInterval: requestTimeoutSeconds
        )
        request.httpMethod = "GET"
        request.setValue("EndymionTutor/1.0", forHTTPHeaderField: "User-Agent")
        request.setValue("text/html, text/markdown, text/plain, application/json;q=0.9", forHTTPHeaderField: "Accept")

        let session = resolveSession()
        let delegate = ChunkedFetchTaskDelegate(policy: policy, resolver: resolver)
        let task = session.dataTask(with: request)
        task.delegate = delegate

        return try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { continuation in
                delegate.start(task: task, continuation: continuation)
            }
        } onCancel: {
            delegate.cancel(task: task)
        }
    }

    private func resolveSession() -> URLSession {
        if let injectedSession {
            return injectedSession
        }
        return ownedSession.withLock { existing in
            if let existing {
                return existing
            }
            let configuration = URLSessionConfiguration.ephemeral
            configuration.timeoutIntervalForRequest = requestTimeoutSeconds
            configuration.timeoutIntervalForResource = max(requestTimeoutSeconds * 2, 30.0)
            configuration.httpCookieStorage = nil
            configuration.urlCache = nil
            let created = URLSession(configuration: configuration)
            existing = created
            return created
        }
    }
}

/// Per-task `URLSessionDataDelegate` enforcing chunked `maxBytes` caps, redirect hop caps,
/// and DNS-aware SSRF validation on every redirect hop without swallowing `WebDocsError`.
private final class ChunkedFetchTaskDelegate: NSObject, URLSessionDataDelegate, Sendable {
    private struct State {
        var response: HTTPURLResponse?
        var buffer = Data()
        var redirectHops = 0
        var policyError: WebDocsError?
        var taskCancelledByCaller = false
        var continuation: CheckedContinuation<(Data, HTTPURLResponse), Error>?
        var finished = false
        var completionError: Error?
        var completed = false
    }

    private let policy: DocsPolicy
    private let resolver: any HostResolver
    private let state = Mutex(State())

    init(policy: DocsPolicy, resolver: any HostResolver) {
        self.policy = policy
        self.resolver = resolver
    }

    func start(
        task: URLSessionDataTask,
        continuation: CheckedContinuation<(Data, HTTPURLResponse), Error>
    ) {
        let shouldCancelImmediately = state.withLock { s -> Bool in
            s.continuation = continuation
            return s.taskCancelledByCaller
        }
        if shouldCancelImmediately {
            task.cancel()
            tryFinishIfCompleted()
        } else {
            task.resume()
        }
    }

    func cancel(task: URLSessionDataTask) {
        state.withLock { $0.taskCancelledByCaller = true }
        task.cancel()
    }

    func urlSession(
        _ session: URLSession,
        task: URLSessionTask,
        willPerformHTTPRedirection response: HTTPURLResponse,
        newRequest request: URLRequest
    ) async -> URLRequest? {
        let exceededLimit = state.withLock { s -> Bool in
            s.redirectHops += 1
            if s.redirectHops > policy.maxRedirects {
                if s.policyError == nil {
                    s.policyError = .tooManyRedirects(maxRedirects: policy.maxRedirects)
                }
                return true
            }
            return false
        }
        if exceededLimit {
            task.cancel()
            return nil
        }

        guard let targetURL = request.url else {
            recordPolicyError(.invalidURL(""), cancelling: task)
            return nil
        }

        do {
            try await policy.validate(url: targetURL, resolver: resolver)
            return request
        } catch let webDocsError as WebDocsError {
            recordPolicyError(webDocsError, cancelling: task)
            return nil
        } catch {
            recordPolicyError(.invalidURL(targetURL.absoluteString), cancelling: task)
            return nil
        }
    }

    func urlSession(
        _ session: URLSession,
        dataTask: URLSessionDataTask,
        didReceive response: URLResponse,
        completionHandler: @escaping (URLSession.ResponseDisposition) -> Void
    ) {
        guard let httpResponse = response as? HTTPURLResponse else {
            recordPolicyError(.nonHTTPResponse, cancelling: dataTask)
            completionHandler(.cancel)
            return
        }

        if httpResponse.expectedContentLength > Int64(policy.maxBytes) {
            recordPolicyError(
                .responseTooLarge(
                    actualBytes: Int(httpResponse.expectedContentLength),
                    maxBytes: policy.maxBytes
                ),
                cancelling: dataTask
            )
            completionHandler(.cancel)
            return
        }

        let alreadyRejected = state.withLock { s -> Bool in
            if s.policyError != nil {
                return true
            }
            s.response = httpResponse
            if httpResponse.expectedContentLength > 0 {
                s.buffer.reserveCapacity(min(Int(httpResponse.expectedContentLength), policy.maxBytes))
            }
            return false
        }

        completionHandler(alreadyRejected ? .cancel : .allow)
    }

    func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive data: Data) {
        let overflowError: WebDocsError? = state.withLock { s in
            guard s.policyError == nil else { return nil }
            let projectedSize = s.buffer.count + data.count
            if projectedSize > policy.maxBytes {
                let err = WebDocsError.responseTooLarge(
                    actualBytes: projectedSize,
                    maxBytes: policy.maxBytes
                )
                s.policyError = err
                return err
            }
            s.buffer.append(data)
            return nil
        }

        if overflowError != nil {
            dataTask.cancel()
        }
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        state.withLock { s in
            s.completed = true
            s.completionError = error
        }
        tryFinishIfCompleted()
    }

    private func recordPolicyError(_ error: WebDocsError, cancelling task: URLSessionTask) {
        state.withLock { s in
            if s.policyError == nil {
                s.policyError = error
            }
        }
        task.cancel()
    }

    private func tryFinishIfCompleted() {
        enum Outcome {
            case pending
            case success(CheckedContinuation<(Data, HTTPURLResponse), Error>, Data, HTTPURLResponse)
            case failure(CheckedContinuation<(Data, HTTPURLResponse), Error>, Error)
        }

        let outcome: Outcome = state.withLock { s in
            guard !s.finished, s.completed, let continuation = s.continuation else {
                return .pending
            }
            s.finished = true
            s.continuation = nil

            if let policyError = s.policyError {
                return .failure(continuation, policyError)
            }
            if s.taskCancelledByCaller {
                return .failure(continuation, CancellationError())
            }
            if let completionError = s.completionError {
                return .failure(continuation, completionError)
            }
            if let response = s.response {
                return .success(continuation, s.buffer, response)
            }
            return .failure(continuation, WebDocsError.nonHTTPResponse)
        }

        switch outcome {
        case .pending:
            break
        case .success(let continuation, let data, let response):
            continuation.resume(returning: (data, response))
        case .failure(let continuation, let error):
            continuation.resume(throwing: error)
        }
    }
}

// MARK: - Policy, Errors & Fetched Payload

/// Security and offline-gating policy governing `fetch_latest_docs`.
public struct DocsPolicy: Sendable, Codable, Equatable {
    public static let defaultMaxBytes: Int = 2 * 1024 * 1024 // 2 MiB
    public static let defaultMaxRedirects: Int = 5
    public static let offline = DocsPolicy(allowOnlineDocs: false)

    public let allowOnlineDocs: Bool
    public let maxBytes: Int
    public let allowedSchemes: Set<String>
    public let maxRedirects: Int

    public init(
        allowOnlineDocs: Bool = false,
        maxBytes: Int = DocsPolicy.defaultMaxBytes,
        allowedSchemes: Set<String> = ["https"],
        maxRedirects: Int = DocsPolicy.defaultMaxRedirects
    ) {
        self.allowOnlineDocs = allowOnlineDocs
        self.maxBytes = max(1, maxBytes)
        self.allowedSchemes = Set(allowedSchemes.map { $0.lowercased() })
        self.maxRedirects = max(0, maxRedirects)
    }

    /// Synchronously validates offline gate, scheme, literal host/IP blocklists, and FQDN structure.
    public func validate(url: URL) throws {
        _ = try validateSyntactically(url: url)
    }

    /// Performs full syntactic AND DNS-aware SSRF validation by resolving hostnames through `resolver`
    /// and ensuring at least one address resolves and every resolved IP is publicly routable.
    public func validate(url: URL, resolver: any HostResolver) async throws {
        let classification = try validateSyntactically(url: url)
        switch classification {
        case .publicLiteralIP:
            return
        case .fqdnHostname(let host):
            let addresses = try await resolver.resolveAddresses(host: host)
            guard !addresses.isEmpty else {
                throw WebDocsError.disallowedHost(host)
            }
            for address in addresses {
                if !Self.isAllowedResolvedIPAddress(address) {
                    throw WebDocsError.disallowedHost(host)
                }
            }
        }
    }

    private enum HostClassification {
        case publicLiteralIP
        case fqdnHostname(String)
    }

    private func validateSyntactically(url: URL) throws -> HostClassification {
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

        if host == "localhost"
            || host.hasSuffix(".localhost")
            || host == "local"
            || host.hasSuffix(".local")
            || host == "internal"
            || host.hasSuffix(".internal")
        {
            throw WebDocsError.disallowedHost(host)
        }

        // Literal IPv4 (strict dotted-quad via inet_pton plus shorthand/numeric forms via inet_aton).
        var ipv4 = in_addr()
        if inet_pton(AF_INET, host, &ipv4) == 1 || inet_aton(host, &ipv4) != 0 {
            let value = UInt32(bigEndian: ipv4.s_addr)
            let b0 = UInt8((value >> 24) & 0xFF)
            let b1 = UInt8((value >> 16) & 0xFF)
            let b2 = UInt8((value >> 8) & 0xFF)
            let b3 = UInt8(value & 0xFF)
            if Self.isDisallowedIPv4(b0: b0, b1: b1, b2: b2, b3: b3) {
                throw WebDocsError.disallowedHost(host)
            }
            return .publicLiteralIP
        }

        // Literal IPv6 (strip optional scope/zone ID such as %en0).
        let ipv6Candidate = host.split(separator: "%", maxSplits: 1).first.map(String.init) ?? host
        var ipv6 = in6_addr()
        if inet_pton(AF_INET6, ipv6Candidate, &ipv6) == 1 {
            let bytes = withUnsafeBytes(of: &ipv6) { Array($0) }
            if Self.isDisallowedIPv6(bytes) {
                throw WebDocsError.disallowedHost(host)
            }
            return .publicLiteralIP
        }

        // Reject single-label non-FQDN hostnames (e.g. intranet, metadata, printer).
        guard host.contains(".") else {
            throw WebDocsError.disallowedHost(host)
        }

        return .fqdnHostname(host)
    }

    private static func isAllowedResolvedIPAddress(_ rawAddress: String) -> Bool {
        let trimmed = canonicalHost(rawAddress)
        guard !trimmed.isEmpty else { return false }

        var ipv4 = in_addr()
        if inet_pton(AF_INET, trimmed, &ipv4) == 1 {
            let value = UInt32(bigEndian: ipv4.s_addr)
            return !isDisallowedIPv4(
                b0: UInt8((value >> 24) & 0xFF),
                b1: UInt8((value >> 16) & 0xFF),
                b2: UInt8((value >> 8) & 0xFF),
                b3: UInt8(value & 0xFF)
            )
        }

        let ipv6Candidate = trimmed.split(separator: "%", maxSplits: 1).first.map(String.init) ?? trimmed
        var ipv6 = in6_addr()
        if inet_pton(AF_INET6, ipv6Candidate, &ipv6) == 1 {
            let bytes = withUnsafeBytes(of: &ipv6) { Array($0) }
            return !isDisallowedIPv6(bytes)
        }

        return false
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
        // 100::/64 (RFC 6666 discard-only prefix)
        if bytes[0] == 0x01 && bytes[1] == 0x00 && bytes[2..<8].allSatisfy({ $0 == 0 }) {
            return true
        }
        // 64:ff9b:1::/48 (RFC 8215 local-use NAT64)
        if bytes[0] == 0x00 && bytes[1] == 0x64 && bytes[2] == 0xFF && bytes[3] == 0x9B
            && bytes[4] == 0x00 && bytes[5] == 0x01
        {
            return true
        }
        // 64:ff9b::/96 (RFC 6052 well-known NAT64 prefix)
        if bytes[0] == 0x00 && bytes[1] == 0x64 && bytes[2] == 0xFF && bytes[3] == 0x9B
            && bytes[4..<12].allSatisfy({ $0 == 0 })
        {
            return isDisallowedIPv4(b0: bytes[12], b1: bytes[13], b2: bytes[14], b3: bytes[15])
        }
        // 2002::/16 (RFC 3056 6to4 tunneling)
        if bytes[0] == 0x20 && bytes[1] == 0x02 {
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
        // fec0::/10 (deprecated site-local)
        if bytes[0] == 0xFE && (bytes[1] & 0xC0) == 0xC0 {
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
        // ::ffff:0:0:0/96 (RFC 2765 IPv4-translated SIIT)
        if bytes[0..<8].allSatisfy({ $0 == 0 })
            && bytes[8] == 0xFF && bytes[9] == 0xFF
            && bytes[10] == 0x00 && bytes[11] == 0x00
        {
            return true
        }
        // ::/96 (deprecated IPv4-compatible IPv6)
        if bytes[0..<12].allSatisfy({ $0 == 0 }) {
            return isDisallowedIPv4(b0: bytes[12], b1: bytes[13], b2: bytes[14], b3: bytes[15])
        }
        return false
    }
}

/// Errors raised by `WebDocsFetcher`, `DocsPolicy`, and `URLSessionWebDocsTransport`.
public enum WebDocsError: Error, LocalizedError, Sendable, Equatable {
    case offlineModeEnabled
    case invalidURL(String)
    case disallowedScheme(String)
    case disallowedHost(String)
    case dnsResolutionFailed(host: String, detail: String)
    case tooManyRedirects(maxRedirects: Int)
    case nonHTTPResponse
    case httpStatusError(statusCode: Int, url: URL)
    case responseTooLarge(actualBytes: Int, maxBytes: Int)
    case unsupportedContentType(String)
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
            return "Host '\(host)' is blocked because it is non-FQDN or resolves to a local, private, or link-local address."
        case .dnsResolutionFailed(let host, let detail):
            return "Failed to resolve DNS for '\(host)': \(detail)."
        case .tooManyRedirects(let maxRedirects):
            return "Documentation request exceeded the maximum redirect limit of \(maxRedirects)."
        case .nonHTTPResponse:
            return "Documentation transport returned a non-HTTP response."
        case .httpStatusError(let statusCode, let url):
            return "Failed to fetch documentation from '\(url.absoluteString)' (HTTP \(statusCode))."
        case .responseTooLarge(let actualBytes, let maxBytes):
            return "Documentation response (\(actualBytes) bytes) exceeds the configured \(maxBytes)-byte limit."
        case .unsupportedContentType(let contentType):
            return "Unsupported documentation content type '\(contentType)'."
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
    private let resolver: any HostResolver
    private let transport: any WebDocsTransport

    private static let htmlContentTypes: Set<String> = [
        "text/html",
        "application/xhtml+xml"
    ]
    private static let plainStructuredContentTypes: Set<String> = [
        "text/plain",
        "text/markdown",
        "text/x-markdown",
        "application/json"
    ]

    public init(
        policy: DocsPolicy = .offline,
        transport: (any WebDocsTransport)? = nil,
        resolver: any HostResolver = SystemHostResolver()
    ) {
        self.policy = policy
        self.resolver = resolver
        self.transport = transport ?? URLSessionWebDocsTransport(policy: policy, resolver: resolver)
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

    /// Fetches and extracts clean readable text/Markdown from `url` after strict offline & DNS-aware SSRF checks.
    public func fetch(
        url: URL,
        toolName: String,
        toolVersion: String,
        now: Date = Date()
    ) async throws -> FetchedDocPayload {
        try await policy.validate(url: url, resolver: resolver)

        let (data, response) = try await transport.fetch(url: url)

        let finalURL = response.url ?? url
        try await policy.validate(url: finalURL, resolver: resolver)

        guard (200..<300).contains(response.statusCode) else {
            throw WebDocsError.httpStatusError(statusCode: response.statusCode, url: finalURL)
        }

        if data.count > policy.maxBytes {
            throw WebDocsError.responseTooLarge(actualBytes: data.count, maxBytes: policy.maxBytes)
        }

        let contentType = response.value(forHTTPHeaderField: "Content-Type")
        let extractionMode = try Self.classifyContentType(contentType)

        let rawText = String(data: data, encoding: .utf8)
            ?? String(data: data, encoding: .isoLatin1)
            ?? String(decoding: data, as: UTF8.self)

        let extracted: ExtractedDocument
        switch extractionMode {
        case .html:
            extracted = HTMLTextExtractor.extractHTML(rawText)
        case .rawText:
            extracted = HTMLTextExtractor.extractPlainText(rawText)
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

    private enum ExtractionMode {
        case html
        case rawText
    }

    private static func classifyContentType(_ contentType: String?) throws -> ExtractionMode {
        guard let rawMime = contentType?.split(separator: ";").first?
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased(),
            !rawMime.isEmpty
        else {
            return .html
        }

        if htmlContentTypes.contains(rawMime) {
            return .html
        }
        if plainStructuredContentTypes.contains(rawMime) {
            return .rawText
        }
        throw WebDocsError.unsupportedContentType(rawMime)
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
    private static let activeElementRegexes: [NSRegularExpression] = [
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
        )
    ]
    private static let svgTagRegex = try! NSRegularExpression(
        pattern: #"<(/?)svg\b[^>]*>"#,
        options: [.caseInsensitive]
    )
    private static let commentRegex = try! NSRegularExpression(
        pattern: #"<!--.*?-->"#,
        options: [.dotMatchesLineSeparators]
    )
    private static let preBlockRegex = try! NSRegularExpression(
        pattern: #"<pre\b[^>]*>(.*?)</pre\s*>"#,
        options: [.caseInsensitive, .dotMatchesLineSeparators]
    )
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
        pattern: #"</(?:p|div|section|article|header|footer|main|aside|nav|tr|blockquote|ul|ol|table|dl|dt|dd)\s*>"#,
        options: [.caseInsensitive]
    )
    private static let blockOpenRegex = try! NSRegularExpression(
        pattern: #"<(?:p|div|section|article|tr|blockquote)\b[^>]*>"#,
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

        // 1. Strip <script>, <style>, <noscript> and nested <svg> BEFORE HTML comments
        //    so string literals like "<!--" inside inline JS cannot swallow body prose.
        for regex in activeElementRegexes {
            working = replaceMatches(of: regex, in: working, with: "")
        }
        working = stripNestedSVGBlocks(in: working)

        // 2. Strip HTML comments before extracting <title> so commented <title> cannot hijack it.
        working = replaceMatches(of: commentRegex, in: working, with: "")

        let title = extractTitle(from: working)
        working = replaceMatches(of: titleRegex, in: working, with: "")

        // 3. Stash <pre> blocks with placeholders so leading code indentation survives normalization.
        let (withoutPre, preservedPreBlocks) = stashPreBlocks(in: working)
        working = withoutPre

        // 4. Convert structural HTML tags into Markdown/plain text boundaries and strip remaining tags.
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

        // 5. Restore preserved <pre> blocks with exact indentation intact.
        for (token, renderedBlock) in preservedPreBlocks {
            working = working.replacingOccurrences(of: token, with: renderedBlock)
        }
        working = replaceMatches(of: excessNewlinesRegex, in: working, with: "\n\n")
            .trimmingCharacters(in: .whitespacesAndNewlines)

        return ExtractedDocument(title: title, content: working)
    }

    /// Removes arbitrarily nested `<svg>...</svg>` blocks in linear time.
    private static func stripNestedSVGBlocks(in input: String) -> String {
        let nsInput = input as NSString
        let fullRange = NSRange(location: 0, length: nsInput.length)
        let matches = svgTagRegex.matches(in: input, options: [], range: fullRange)
        guard !matches.isEmpty else { return input }

        var output = String()
        output.reserveCapacity(input.count)
        var cursor = 0
        var depth = 0

        for match in matches {
            let tagText = nsInput.substring(with: match.range)
            let isClosing = nsInput.substring(with: match.range(at: 1)) == "/"
            let isSelfClosing = !isClosing && tagText.hasSuffix("/>")

            if depth == 0 {
                if match.range.location > cursor {
                    output.append(nsInput.substring(with: NSRange(location: cursor, length: match.range.location - cursor)))
                }
                if isSelfClosing {
                    cursor = match.range.location + match.range.length
                } else if !isClosing {
                    depth = 1
                    cursor = match.range.location + match.range.length
                } else {
                    // Stray </svg> outside any <svg> block — drop it cleanly.
                    cursor = match.range.location + match.range.length
                }
            } else {
                if isClosing {
                    depth -= 1
                    if depth == 0 {
                        cursor = match.range.location + match.range.length
                    }
                } else if !isSelfClosing {
                    depth += 1
                }
            }
        }

        if depth == 0 && cursor < nsInput.length {
            output.append(nsInput.substring(from: cursor))
        }
        return output
    }

    private static func stashPreBlocks(in input: String) -> (String, [(String, String)]) {
        let nsInput = input as NSString
        let fullRange = NSRange(location: 0, length: nsInput.length)
        let matches = preBlockRegex.matches(in: input, options: [], range: fullRange)
        guard !matches.isEmpty else { return (input, []) }

        let nonce = UUID().uuidString.replacingOccurrences(of: "-", with: "")
        var output = String()
        output.reserveCapacity(input.count)
        var placeholders: [(String, String)] = []
        var cursor = 0

        for (index, match) in matches.enumerated() {
            if match.range.location > cursor {
                output.append(nsInput.substring(with: NSRange(location: cursor, length: match.range.location - cursor)))
            }

            let rawInner = nsInput.substring(with: match.range(at: 1))
            let withLineBreaks = replaceMatches(of: lineBreakRegex, in: rawInner, with: "\n")
            let withoutTags = replaceMatches(of: remainingTagsRegex, in: withLineBreaks, with: "")
            let decoded = decodeHTMLEntities(withoutTags)
                .replacingOccurrences(of: "\r\n", with: "\n")
                .replacingOccurrences(of: "\r", with: "\n")

            // Trim only leading/trailing empty newlines while preserving all leading horizontal indentation.
            let lines = decoded.components(separatedBy: "\n")
            var firstNonEmpty = 0
            while firstNonEmpty < lines.count
                && lines[firstNonEmpty].trimmingCharacters(in: .whitespaces).isEmpty
            {
                firstNonEmpty += 1
            }
            var lastNonEmpty = lines.count - 1
            while lastNonEmpty >= firstNonEmpty
                && lines[lastNonEmpty].trimmingCharacters(in: .whitespaces).isEmpty
            {
                lastNonEmpty -= 1
            }

            let token = "ENDYMIONPREBLOCK\(nonce)IDX\(index)"
            if firstNonEmpty <= lastNonEmpty {
                let preserved = lines[firstNonEmpty...lastNonEmpty].joined(separator: "\n")
                placeholders.append((token, "```\n\(preserved)\n```"))
                output.append("\n\n\(token)\n\n")
            }

            cursor = match.range.location + match.range.length
        }

        if cursor < nsInput.length {
            output.append(nsInput.substring(from: cursor))
        }
        return (output, placeholders)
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
        let collapsed = replaceMatches(
            of: horizontalSpaceRegex,
            in: decoded.replacingOccurrences(of: "\n", with: " "),
            with: " "
        ).trimmingCharacters(in: .whitespacesAndNewlines)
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
               let codePoint = UInt32(nsInput.substring(with: match.range(at: 1)), radix: 10)
            {
                if codePoint == 0 {
                    // Reject NUL character entities (&#0;).
                    decoded = ""
                } else if let scalar = UnicodeScalar(codePoint) {
                    decoded = String(scalar)
                } else {
                    decoded = nsInput.substring(with: match.range)
                }
            } else if match.range(at: 2).location != NSNotFound,
                      let codePoint = UInt32(nsInput.substring(with: match.range(at: 2)), radix: 16)
            {
                if codePoint == 0 {
                    // Reject NUL character entities (&#x0;).
                    decoded = ""
                } else if let scalar = UnicodeScalar(codePoint) {
                    decoded = String(scalar)
                } else {
                    decoded = nsInput.substring(with: match.range)
                }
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
