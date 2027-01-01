import CryptoKit
import Foundation

// MARK: - HTTP Status

/// HTTP/1.1 status code and canonical reason phrase.
public struct HTTPStatus: Sendable, Equatable, Hashable {
    public let code: Int
    public let reasonPhrase: String

    public init(code: Int, reasonPhrase: String) {
        self.code = code
        self.reasonPhrase = reasonPhrase
    }

    public static let ok = HTTPStatus(code: 200, reasonPhrase: "OK")
    public static let created = HTTPStatus(code: 201, reasonPhrase: "Created")
    public static let badRequest = HTTPStatus(code: 400, reasonPhrase: "Bad Request")
    public static let unauthorized = HTTPStatus(code: 401, reasonPhrase: "Unauthorized")
    public static let notFound = HTTPStatus(code: 404, reasonPhrase: "Not Found")
    public static let methodNotAllowed = HTTPStatus(code: 405, reasonPhrase: "Method Not Allowed")
    public static let payloadTooLarge = HTTPStatus(code: 413, reasonPhrase: "Payload Too Large")
    public static let internalServerError = HTTPStatus(code: 500, reasonPhrase: "Internal Server Error")
}

// MARK: - HTTP Request

/// Pure-Swift HTTP/1.1 request value type independent of sockets or `Network.framework`.
public struct HTTPRequest: Sendable, Equatable {
    public let method: String
    public let rawTarget: String
    public let path: String
    public let queryItems: [String: String]
    public let headers: [String: String]
    public let body: Data

    public init(
        method: String,
        target: String,
        headers: [String: String] = [:],
        body: Data = Data()
    ) {
        self.method = method.trimmingCharacters(in: .whitespacesAndNewlines).uppercased()
        self.rawTarget = target

        let (parsedPath, parsedQuery) = Self.parseTarget(target)
        self.path = parsedPath
        self.queryItems = parsedQuery

        var normalizedHeaders: [String: String] = [:]
        normalizedHeaders.reserveCapacity(headers.count)
        for (key, value) in headers {
            normalizedHeaders[key.lowercased()] = value.trimmingCharacters(in: .whitespaces)
        }
        self.headers = normalizedHeaders
        self.body = body
    }

    /// Case-insensitive HTTP header lookup.
    public func header(_ name: String) -> String? {
        headers[name.lowercased()]
    }

    /// Query parameter lookup by exact key.
    public func queryItem(_ name: String) -> String? {
        queryItems[name]
    }

    private static func parseTarget(_ target: String) -> (path: String, query: [String: String]) {
        guard let questionIndex = target.firstIndex(of: "?") else {
            return (normalizePath(target), [:])
        }
        let rawPath = String(target[..<questionIndex])
        let rawQuery = String(target[target.index(after: questionIndex)...])

        var queryDict: [String: String] = [:]
        var components = URLComponents()
        components.percentEncodedQuery = rawQuery
        if let items = components.queryItems {
            for item in items {
                queryDict[item.name] = item.value ?? ""
            }
        } else {
            for pair in rawQuery.split(separator: "&", omittingEmptySubsequences: true) {
                let parts = pair.split(separator: "=", maxSplits: 1, omittingEmptySubsequences: false)
                let rawKey = String(parts[0]).replacingOccurrences(of: "+", with: " ")
                let rawVal = parts.count > 1
                    ? String(parts[1]).replacingOccurrences(of: "+", with: " ")
                    : ""
                let key = rawKey.removingPercentEncoding ?? rawKey
                let val = rawVal.removingPercentEncoding ?? rawVal
                queryDict[key] = val
            }
        }
        return (normalizePath(rawPath), queryDict)
    }

    private static func normalizePath(_ rawPath: String) -> String {
        guard !rawPath.isEmpty else { return "/" }
        if rawPath.count > 1, rawPath.hasSuffix("/") {
            return String(rawPath.dropLast())
        }
        return rawPath
    }
}

// MARK: - HTTP Error Body & Response

/// Canonical JSON error envelope returned for all `4xx`/`5xx` server responses.
public struct HTTPErrorBody: Sendable, Codable, Equatable {
    public let error: String
    public let message: String
    public let status: Int

    public init(error: String, message: String, status: Int) {
        self.error = error
        self.message = message
        self.status = status
    }
}

/// Pure-Swift HTTP/1.1 response value type with deterministic wire serialization.
public struct HTTPResponse: Sendable, Equatable {
    public let status: HTTPStatus
    public let headers: [String: String]
    public let body: Data

    public init(
        status: HTTPStatus,
        headers: [String: String] = [:],
        body: Data = Data()
    ) {
        self.status = status
        self.headers = headers
        self.body = body
    }

    public func header(_ name: String) -> String? {
        let lower = name.lowercased()
        for (key, value) in headers where key.lowercased() == lower {
            return value
        }
        return nil
    }

    public static func json<T: Encodable>(
        _ value: T,
        status: HTTPStatus = .ok,
        extraHeaders: [String: String] = [:]
    ) -> HTTPResponse {
        let encoder = EndymionServerJSON.makeEncoder()
        do {
            let data = try encoder.encode(value)
            var merged = extraHeaders
            merged["Content-Type"] = "application/json; charset=utf-8"
            return HTTPResponse(status: status, headers: merged, body: data)
        } catch {
            return Self.error(
                .internalServerError,
                code: "encoding_failed",
                message: "Failed to encode JSON response."
            )
        }
    }

    public static func error(
        _ status: HTTPStatus,
        code: String,
        message: String,
        extraHeaders: [String: String] = [:]
    ) -> HTTPResponse {
        let payload = HTTPErrorBody(error: code, message: message, status: status.code)
        let encoder = EndymionServerJSON.makeEncoder()
        let data = (try? encoder.encode(payload))
            ?? Data("{\"error\":\"\(code)\",\"status\":\(status.code)}".utf8)
        var merged = extraHeaders
        merged["Content-Type"] = "application/json; charset=utf-8"
        return HTTPResponse(status: status, headers: merged, body: data)
    }

    public static func ndjson(
        _ content: String,
        status: HTTPStatus = .ok,
        extraHeaders: [String: String] = [:]
    ) -> HTTPResponse {
        var merged = extraHeaders
        merged["Content-Type"] = "application/x-ndjson; charset=utf-8"
        return HTTPResponse(status: status, headers: merged, body: Data(content.utf8))
    }

    /// Serializes this response into HTTP/1.1 wire format with safe header sanitization.
    public func serializedHTTP11() -> Data {
        var headerLines: [String] = [
            "HTTP/1.1 \(status.code) \(Self.sanitizeHeaderComponent(status.reasonPhrase))"
        ]

        var hasContentType = false
        for key in headers.keys.sorted() {
            let lower = key.lowercased()
            if lower == "content-length" || lower == "connection" {
                continue
            }
            if lower == "content-type" {
                hasContentType = true
            }
            let safeKey = Self.sanitizeHeaderComponent(key)
            let safeValue = Self.sanitizeHeaderComponent(headers[key] ?? "")
            headerLines.append("\(safeKey): \(safeValue)")
        }

        if !hasContentType {
            headerLines.append("Content-Type: application/octet-stream")
        }
        headerLines.append("Content-Length: \(body.count)")
        headerLines.append("Connection: close")

        let headerBlock = headerLines.joined(separator: "\r\n") + "\r\n\r\n"
        var wire = Data(headerBlock.utf8)
        wire.append(body)
        return wire
    }

    private static func sanitizeHeaderComponent(_ raw: String) -> String {
        raw.replacingOccurrences(of: "\r", with: "")
            .replacingOccurrences(of: "\n", with: "")
    }
}

// MARK: - Consistent JSON Coding

/// Shared ISO-8601 JSON encoder and decoder configuration used by `EndymionServer`.
public enum EndymionServerJSON {
    public static func makeEncoder() -> JSONEncoder {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        encoder.dateEncodingStrategy = .custom { date, encoder in
            var container = encoder.singleValueContainer()
            let formatted = date.formatted(
                Date.ISO8601FormatStyle(includingFractionalSeconds: true)
            )
            try container.encode(formatted)
        }
        return encoder
    }

    public static func makeDecoder() -> JSONDecoder {
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .custom { decoder in
            let container = try decoder.singleValueContainer()
            let raw = try container.decode(String.self)
            let fractional = Date.ISO8601FormatStyle(includingFractionalSeconds: true)
            if let date = try? fractional.parse(raw) {
                return date
            }
            let whole = Date.ISO8601FormatStyle(includingFractionalSeconds: false)
            if let date = try? whole.parse(raw) {
                return date
            }
            throw DecodingError.dataCorruptedError(
                in: container,
                debugDescription: "Expected ISO-8601 date string, got '\(raw)'"
            )
        }
        return decoder
    }
}

// MARK: - Constant-Time Bearer Auth

/// Constant-time bearer-token verifier backed by fixed-length SHA-256 digest comparison
/// so token equality reveals neither byte-position nor length timing differences.
public enum BearerTokenAuthenticator {
    public enum VerificationResult: Sendable, Equatable {
        case authorized
        case missingHeader
        case invalidHeaderOrToken
    }

    public static func verify(
        authorizationHeader: String?,
        expectedToken: String
    ) -> VerificationResult {
        guard let rawHeader = authorizationHeader?.trimmingCharacters(in: .whitespacesAndNewlines),
              !rawHeader.isEmpty
        else {
            return .missingHeader
        }

        let prefix = "bearer "
        guard rawHeader.count > prefix.count,
              rawHeader.lowercased().hasPrefix(prefix)
        else {
            return .invalidHeaderOrToken
        }

        let candidateToken = String(rawHeader.dropFirst(prefix.count))
            .trimmingCharacters(in: .whitespaces)
        guard !candidateToken.isEmpty else {
            return .invalidHeaderOrToken
        }

        return constantTimeEquals(candidateToken, expectedToken)
            ? .authorized
            : .invalidHeaderOrToken
    }

    /// Compares two strings without early-exit or length timing leaks by comparing
    /// their 32-byte SHA-256 digests across every byte unconditionally.
    public static func constantTimeEquals(_ lhs: String, _ rhs: String) -> Bool {
        let lhsDigest = Array(SHA256.hash(data: Data(lhs.utf8)))
        let rhsDigest = Array(SHA256.hash(data: Data(rhs.utf8)))
        var diff: UInt8 = 0
        for index in 0..<lhsDigest.count {
            diff |= lhsDigest[index] ^ rhsDigest[index]
        }
        return diff == 0
    }
}
