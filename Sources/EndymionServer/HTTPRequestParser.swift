import Foundation

/// Outcome of feeding TCP bytes into ``HTTPRequestParser``.
public enum HTTPRequestParseResult: Sendable, Equatable {
    /// More bytes are required before the request is complete.
    case incomplete(shouldSendContinue: Bool)
    /// Complete HTTP/1.1 request parsed within configured limits.
    case complete(HTTPRequest)
    /// Malformed request or limit violation with a ready-to-send error response.
    case failed(HTTPResponse)
}

/// Incremental HTTP/1.1 request parser handling arbitrary TCP chunk boundaries,
/// header size caps, `Content-Length` framing, and early `413 Payload Too Large` rejection.
public struct HTTPRequestParser: Sendable {
    public static let defaultMaxHeaderBytes: Int = 16 * 1024
    public static let defaultMaxBodyBytes: Int = 1_048_576 // 1 MiB

    private static let headerTerminator = Data([0x0D, 0x0A, 0x0D, 0x0A]) // \r\n\r\n

    public let maxHeaderBytes: Int
    public let maxBodyBytes: Int

    private var buffer = Data()
    private var parsedHeader: ParsedHeader?
    private var sentContinue = false

    private struct ParsedHeader: Sendable {
        let method: String
        let target: String
        let headers: [String: String]
        let contentLength: Int
        let bodyStartOffset: Int
    }

    public init(
        maxHeaderBytes: Int = HTTPRequestParser.defaultMaxHeaderBytes,
        maxBodyBytes: Int = HTTPRequestParser.defaultMaxBodyBytes
    ) {
        self.maxHeaderBytes = max(1_024, maxHeaderBytes)
        self.maxBodyBytes = max(1, maxBodyBytes)
    }

    /// Appends newly received socket bytes and advances the incremental HTTP/1.1 parser.
    public mutating func append(_ chunk: Data) -> HTTPRequestParseResult {
        if !chunk.isEmpty {
            buffer.append(chunk)
        }

        if parsedHeader == nil {
            guard let delimiterRange = buffer.range(of: Self.headerTerminator) else {
                if buffer.count > maxHeaderBytes {
                    return .failed(
                        .error(
                            .payloadTooLarge,
                            code: "headers_too_large",
                            message: "HTTP header section exceeds the \(maxHeaderBytes)-byte limit."
                        )
                    )
                }
                return .incomplete(shouldSendContinue: false)
            }

            let headerByteCount = delimiterRange.lowerBound
            if headerByteCount > maxHeaderBytes {
                return .failed(
                    .error(
                        .payloadTooLarge,
                        code: "headers_too_large",
                        message: "HTTP header section exceeds the \(maxHeaderBytes)-byte limit."
                    )
                )
            }

            let headerData = buffer.subdata(in: 0..<headerByteCount)
            guard let headerString = String(data: headerData, encoding: .utf8)
                ?? String(data: headerData, encoding: .isoLatin1)
            else {
                return .failed(
                    .error(
                        .badRequest,
                        code: "invalid_header_encoding",
                        message: "HTTP headers could not be decoded."
                    )
                )
            }

            switch Self.parseHeaderBlock(
                headerString,
                bodyStartOffset: delimiterRange.upperBound,
                maxBodyBytes: maxBodyBytes
            ) {
            case .success(let header):
                self.parsedHeader = header
            case .failure(let errorResponse):
                return .failed(errorResponse)
            }
        }

        guard let header = parsedHeader else {
            return .incomplete(shouldSendContinue: false)
        }

        let availableBodyBytes = buffer.count - header.bodyStartOffset
        if availableBodyBytes < header.contentLength {
            var shouldContinue = false
            if !sentContinue,
               let expect = header.headers["expect"]?.lowercased(),
               expect.contains("100-continue")
            {
                sentContinue = true
                shouldContinue = true
            }
            return .incomplete(shouldSendContinue: shouldContinue)
        }

        let bodyEnd = header.bodyStartOffset + header.contentLength
        let bodyData = header.contentLength > 0
            ? buffer.subdata(in: header.bodyStartOffset..<bodyEnd)
            : Data()

        let request = HTTPRequest(
            method: header.method,
            target: header.target,
            headers: header.headers,
            body: bodyData
        )
        return .complete(request)
    }

    private enum HeaderParseOutcome {
        case success(ParsedHeader)
        case failure(HTTPResponse)
    }

    private static func parseHeaderBlock(
        _ raw: String,
        bodyStartOffset: Int,
        maxBodyBytes: Int
    ) -> HeaderParseOutcome {
        let lines = raw.components(separatedBy: "\r\n")
        guard let requestLine = lines.first, !requestLine.isEmpty else {
            return .failure(
                .error(
                    .badRequest,
                    code: "malformed_request_line",
                    message: "Missing HTTP request line."
                )
            )
        }

        let requestParts = requestLine.split(separator: " ", omittingEmptySubsequences: false)
        guard requestParts.count == 3 else {
            return .failure(
                .error(
                    .badRequest,
                    code: "malformed_request_line",
                    message: "Malformed HTTP request line."
                )
            )
        }

        let method = String(requestParts[0]).uppercased()
        let target = String(requestParts[1])
        let httpVersion = String(requestParts[2]).uppercased()

        guard !method.isEmpty,
              target.hasPrefix("/"),
              httpVersion == "HTTP/1.1" || httpVersion == "HTTP/1.0"
        else {
            return .failure(
                .error(
                    .badRequest,
                    code: "invalid_request_line",
                    message: "Unsupported HTTP version or invalid request target."
                )
            )
        }

        var headers: [String: String] = [:]
        var seenContentLength: Int?

        for line in lines.dropFirst() where !line.isEmpty {
            guard let colonIndex = line.firstIndex(of: ":") else {
                return .failure(
                    .error(
                        .badRequest,
                        code: "malformed_header",
                        message: "Malformed HTTP header line."
                    )
                )
            }
            let name = String(line[..<colonIndex])
                .trimmingCharacters(in: .whitespaces)
                .lowercased()
            let value = String(line[line.index(after: colonIndex)...])
                .trimmingCharacters(in: .whitespaces)
            guard !name.isEmpty else {
                return .failure(
                    .error(
                        .badRequest,
                        code: "malformed_header",
                        message: "Empty HTTP header name."
                    )
                )
            }

            if name == "content-length" {
                guard let parsedLength = Int(value), parsedLength >= 0 else {
                    return .failure(
                        .error(
                            .badRequest,
                            code: "invalid_content_length",
                            message: "Invalid Content-Length header."
                        )
                    )
                }
                if let existing = seenContentLength, existing != parsedLength {
                    return .failure(
                        .error(
                            .badRequest,
                            code: "conflicting_content_length",
                            message: "Conflicting duplicate Content-Length headers."
                        )
                    )
                }
                seenContentLength = parsedLength
            }

            if let existing = headers[name], name != "content-length" {
                headers[name] = "\(existing), \(value)"
            } else {
                headers[name] = value
            }
        }

        if let transferEncoding = headers["transfer-encoding"]?.lowercased(),
           !transferEncoding.isEmpty,
           transferEncoding != "identity"
        {
            return .failure(
                .error(
                    .badRequest,
                    code: "unsupported_transfer_encoding",
                    message: "Only Content-Length request framing is supported."
                )
            )
        }

        let contentLength = seenContentLength ?? 0
        if contentLength > maxBodyBytes {
            return .failure(
                .error(
                    .payloadTooLarge,
                    code: "payload_too_large",
                    message: "Request body (\(contentLength) bytes) exceeds the \(maxBodyBytes)-byte limit."
                )
            )
        }

        return .success(
            ParsedHeader(
                method: method,
                target: target,
                headers: headers,
                contentLength: contentLength,
                bodyStartOffset: bodyStartOffset
            )
        )
    }
}
