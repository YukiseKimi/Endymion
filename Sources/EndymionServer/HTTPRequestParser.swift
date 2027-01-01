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
/// strict RFC 9110 anti-smuggling validation, header size caps, `Content-Length` framing,
/// and early `413 Payload Too Large` rejection.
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
        let isHTTP11: Bool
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
            switch Self.parseHeaderBlock(
                headerData,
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
            if header.isHTTP11,
               !sentContinue,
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
        _ headerData: Data,
        bodyStartOffset: Int,
        maxBodyBytes: Int
    ) -> HeaderParseOutcome {
        // Split strictly on CRLF (`\r\n`) at the byte level and reject any bare CR or bare LF.
        guard let lines = splitStrictCRLF(headerData) else {
            return .failure(
                .error(
                    .badRequest,
                    code: "bare_cr_or_lf",
                    message: "HTTP header block contains bare CR or LF characters."
                )
            )
        }

        guard let requestLineBytes = lines.first,
              !requestLineBytes.isEmpty,
              let requestLine = String(data: requestLineBytes, encoding: .ascii)
        else {
            return .failure(
                .error(
                    .badRequest,
                    code: "malformed_request_line",
                    message: "Missing or non-ASCII HTTP request line."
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

        let method = String(requestParts[0])
        let target = String(requestParts[1])
        let httpVersion = String(requestParts[2])

        guard isValidToken(method),
              target.hasPrefix("/"),
              !target.utf8.contains(where: { $0 <= 0x20 || $0 == 0x7F }),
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

        let isHTTP11 = (httpVersion == "HTTP/1.1")
        var headers: [String: String] = [:]
        var seenContentLength: Int?

        for lineBytes in lines.dropFirst() {
            if lineBytes.isEmpty {
                return .failure(
                    .error(
                        .badRequest,
                        code: "malformed_header",
                        message: "Unexpected empty line inside HTTP header block."
                    )
                )
            }
            guard let line = String(data: lineBytes, encoding: .utf8)
                ?? String(data: lineBytes, encoding: .isoLatin1),
                let colonIndex = line.firstIndex(of: ":")
            else {
                return .failure(
                    .error(
                        .badRequest,
                        code: "malformed_header",
                        message: "Malformed HTTP header line."
                    )
                )
            }

            // Strictly validate raw header name (RFC 9110 tchar, NO whitespace before ':').
            let rawName = String(line[..<colonIndex])
            guard isValidToken(rawName) else {
                return .failure(
                    .error(
                        .badRequest,
                        code: "invalid_header_name",
                        message: "Invalid HTTP header name."
                    )
                )
            }

            let rawValue = String(line[line.index(after: colonIndex)...])
            guard isValidHeaderValue(rawValue) else {
                return .failure(
                    .error(
                        .badRequest,
                        code: "invalid_header_value",
                        message: "Invalid control character in HTTP header value."
                    )
                )
            }

            let name = rawName.lowercased()
            let value = trimOptionalWhitespace(rawValue)

            // Reject ANY Transfer-Encoding header unconditionally to prevent CL.TE/TE.CL smuggling.
            if name == "transfer-encoding" {
                return .failure(
                    .error(
                        .badRequest,
                        code: "unsupported_transfer_encoding",
                        message: "Transfer-Encoding is not supported; use Content-Length framing."
                    )
                )
            }

            if name == "content-length" {
                // RFC 9110: Content-Length must be strictly 1*DIGIT (rejects +5, -1, spaces, hex).
                guard !value.isEmpty,
                      value.utf8.allSatisfy({ (0x30...0x39).contains($0) }),
                      let parsedLength = Int(value),
                      parsedLength >= 0
                else {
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
                method: method.uppercased(),
                target: target,
                isHTTP11: isHTTP11,
                headers: headers,
                contentLength: contentLength,
                bodyStartOffset: bodyStartOffset
            )
        )
    }

    // MARK: - RFC 9110 Validation Helpers

    /// Splits raw header bytes strictly on `\r\n`, returning `nil` if any lone `\r` or `\n` occurs.
    private static func splitStrictCRLF(_ data: Data) -> [Data]? {
        let bytes = Array(data)
        var lines: [Data] = []
        var lineStart = 0
        var index = 0

        while index < bytes.count {
            let byte = bytes[index]
            if byte == 0x0D { // \r
                guard index + 1 < bytes.count, bytes[index + 1] == 0x0A else {
                    return nil // bare CR
                }
                lines.append(Data(bytes[lineStart..<index]))
                index += 2
                lineStart = index
            } else if byte == 0x0A { // bare LF
                return nil
            } else {
                index += 1
            }
        }

        lines.append(Data(bytes[lineStart..<bytes.count]))
        return lines
    }

    /// RFC 9110 `token = 1*tchar` where `tchar = "!" / "#" / "$" / "%" / "&" / "'" / "*" / "+" / "-" / "." / "^" / "_" / "`" / "|" / "~" / DIGIT / ALPHA`.
    private static func isValidToken(_ string: String) -> Bool {
        guard !string.isEmpty else { return false }
        for byte in string.utf8 {
            if !isTokenChar(byte) {
                return false
            }
        }
        return true
    }

    private static func isTokenChar(_ byte: UInt8) -> Bool {
        if (0x30...0x39).contains(byte) // 0-9
            || (0x41...0x5A).contains(byte) // A-Z
            || (0x61...0x7A).contains(byte) // a-z
        {
            return true
        }
        switch byte {
        case 0x21, // !
             0x23, // #
             0x24, // $
             0x25, // %
             0x26, // &
             0x27, // '
             0x2A, // *
             0x2B, // +
             0x2D, // -
             0x2E, // .
             0x5E, // ^
             0x5F, // _
             0x60, // `
             0x7C, // |
             0x7E: // ~
            return true
        default:
            return false
        }
    }

    /// Rejects CTL characters (except HTAB 0x09) inside HTTP field values.
    private static func isValidHeaderValue(_ string: String) -> Bool {
        for byte in string.utf8 {
            if (byte < 0x20 && byte != 0x09) || byte == 0x7F {
                return false
            }
        }
        return true
    }

    /// Trims RFC 9110 OWS (SP 0x20 and HTAB 0x09) from the edges of a field value.
    private static func trimOptionalWhitespace(_ string: String) -> String {
        var start = string.startIndex
        var end = string.endIndex
        while start < end, string[start] == " " || string[start] == "\t" {
            start = string.index(after: start)
        }
        while end > start {
            let prev = string.index(before: end)
            if string[prev] == " " || string[prev] == "\t" {
                end = prev
            } else {
                break
            }
        }
        return String(string[start..<end])
    }
}
