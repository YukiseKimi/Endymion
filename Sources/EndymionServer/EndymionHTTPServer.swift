import Foundation
import Network
import Synchronization

// MARK: - Server Bind Mode, Configuration & Errors

/// Network interface binding mode for ``EndymionHTTPServer``.
public enum ServerBindMode: String, Sendable, Codable, Equatable, CaseIterable {
    /// Strict loopback binding (`127.0.0.1` only). Default safe mode.
    case loopback
    /// Home LAN binding across interfaces (`0.0.0.0` / IPv6). Requires a non-empty `bearerToken`.
    case lan
}

/// Configuration for ``EndymionHTTPServer``.
public struct EndymionServerConfiguration: Sendable, Equatable {
    public static let defaultPort: UInt16 = 8484
    public static let bonjourServiceType = "_endymion._tcp"

    public let bindMode: ServerBindMode
    public let port: UInt16
    public let bearerToken: String?
    public let enableBonjour: Bool
    public let bonjourServiceName: String
    public let maxHeaderBytes: Int
    public let maxRequestBodyBytes: Int
    public let connectionTimeoutSeconds: TimeInterval

    public init(
        bindMode: ServerBindMode = .loopback,
        port: UInt16 = EndymionServerConfiguration.defaultPort,
        bearerToken: String? = nil,
        enableBonjour: Bool = false,
        bonjourServiceName: String = "Endymion Tutor",
        maxHeaderBytes: Int = HTTPRequestParser.defaultMaxHeaderBytes,
        maxRequestBodyBytes: Int = EndymionServerRouter.defaultMaxRequestBodyBytes,
        connectionTimeoutSeconds: TimeInterval = 30.0
    ) {
        let trimmedToken = bearerToken?.trimmingCharacters(in: .whitespacesAndNewlines)
        self.bindMode = bindMode
        self.port = port
        self.bearerToken = (trimmedToken?.isEmpty == false) ? trimmedToken : nil
        self.enableBonjour = enableBonjour
        self.bonjourServiceName = bonjourServiceName
        self.maxHeaderBytes = max(1_024, maxHeaderBytes)
        self.maxRequestBodyBytes = max(1, maxRequestBodyBytes)
        self.connectionTimeoutSeconds = max(1.0, connectionTimeoutSeconds)
    }

    /// Validates safety invariants: `.lan` binding is strictly forbidden without a non-empty bearer token.
    public func validate() throws {
        if bindMode == .lan {
            guard let token = bearerToken, !token.isEmpty else {
                throw EndymionServerError.lanRequiresBearerToken
            }
        }
    }
}

/// Typed errors raised while configuring or running ``EndymionHTTPServer``.
public enum EndymionServerError: Error, LocalizedError, Sendable, Equatable {
    case lanRequiresBearerToken
    case invalidPort(UInt16)
    case alreadyRunning
    case listenerFailed(String)

    public var errorDescription: String? {
        switch self {
        case .lanRequiresBearerToken:
            return "Refusing to bind EndymionServer on LAN without a non-empty bearer token."
        case .invalidPort(let port):
            return "Invalid TCP listen port \(port)."
        case .alreadyRunning:
            return "EndymionHTTPServer is already running."
        case .listenerFailed(let detail):
            return "Network listener failed: \(detail)"
        }
    }
}

// MARK: - EndymionHTTPServer Actor

/// Lightweight HTTP/1.1 + optional Bonjour (`_endymion._tcp`) server built on Apple's
/// native `Network.framework` (`NWListener` + `NWConnection`) with zero third-party dependencies.
public actor EndymionHTTPServer {
    nonisolated public let configuration: EndymionServerConfiguration
    nonisolated public let router: EndymionServerRouter

    private let listenerQueue: DispatchQueue
    private let connectionQueue: DispatchQueue
    private var listener: NWListener?
    private var boundPort: UInt16?
    private var activeConnections: [UUID: NWConnection] = [:]

    public init(
        configuration: EndymionServerConfiguration = .init(),
        router: EndymionServerRouter
    ) throws {
        try configuration.validate()
        if configuration.bindMode == .lan {
            guard let routerToken = router.bearerToken, !routerToken.isEmpty else {
                throw EndymionServerError.lanRequiresBearerToken
            }
        }
        self.configuration = configuration
        self.router = router
        self.listenerQueue = DispatchQueue(
            label: "dev.endymion.server.listener",
            qos: .userInitiated
        )
        self.connectionQueue = DispatchQueue(
            label: "dev.endymion.server.connections",
            qos: .userInitiated,
            attributes: .concurrent
        )
    }

    /// Actual TCP port currently bound by the listener (especially useful when configured with port `0`).
    public var actualPort: UInt16? {
        boundPort
    }

    /// Whether the HTTP listener is currently accepting connections.
    public var isRunning: Bool {
        listener != nil && boundPort != nil
    }

    /// Starts listening on the configured interface and port, returning the bound TCP port.
    @discardableResult
    public func start() async throws -> UInt16 {
        try configuration.validate()
        if configuration.bindMode == .lan {
            guard let routerToken = router.bearerToken, !routerToken.isEmpty else {
                throw EndymionServerError.lanRequiresBearerToken
            }
        }
        guard listener == nil else {
            throw EndymionServerError.alreadyRunning
        }

        let nwListener = try makeListener()
        if configuration.enableBonjour {
            let trimmedName = configuration.bonjourServiceName
                .trimmingCharacters(in: .whitespacesAndNewlines)
            let serviceName = trimmedName.isEmpty ? "Endymion Tutor" : trimmedName
            nwListener.service = NWListener.Service(
                name: serviceName,
                type: EndymionServerConfiguration.bonjourServiceType
            )
        }

        nwListener.newConnectionHandler = { [weak self] connection in
            Task { [weak self] in
                await self?.accept(connection: connection)
            }
        }

        let startupGate = Mutex<Bool>(false)
        let resolvedPort: UInt16 = try await withCheckedThrowingContinuation { continuation in
            nwListener.stateUpdateHandler = { state in
                switch state {
                case .ready:
                    let shouldResume = startupGate.withLock { resumed -> Bool in
                        guard !resumed else { return false }
                        resumed = true
                        return true
                    }
                    guard shouldResume else { return }
                    if let port = nwListener.port?.rawValue, port > 0 {
                        continuation.resume(returning: port)
                    } else {
                        nwListener.cancel()
                        continuation.resume(
                            throwing: EndymionServerError.listenerFailed("Listener became ready without a bound port.")
                        )
                    }

                case .failed(let error):
                    let shouldResume = startupGate.withLock { resumed -> Bool in
                        guard !resumed else { return false }
                        resumed = true
                        return true
                    }
                    nwListener.cancel()
                    if shouldResume {
                        continuation.resume(
                            throwing: EndymionServerError.listenerFailed(error.localizedDescription)
                        )
                    }

                case .cancelled:
                    let shouldResume = startupGate.withLock { resumed -> Bool in
                        guard !resumed else { return false }
                        resumed = true
                        return true
                    }
                    if shouldResume {
                        continuation.resume(
                            throwing: EndymionServerError.listenerFailed("Listener cancelled before becoming ready.")
                        )
                    }

                case .setup, .waiting:
                    break

                @unknown default:
                    break
                }
            }
            nwListener.start(queue: listenerQueue)
        }

        self.listener = nwListener
        self.boundPort = resolvedPort
        return resolvedPort
    }

    /// Gracefully stops the listener and cancels all active client connections (idempotent).
    public func stop() async {
        let existingListener = listener
        listener = nil
        boundPort = nil
        existingListener?.newConnectionHandler = nil
        existingListener?.stateUpdateHandler = nil
        existingListener?.cancel()

        let openConnections = activeConnections.values
        activeConnections.removeAll()
        for connection in openConnections {
            connection.cancel()
        }

        await router.flushAllBookkeeping()
    }

    // MARK: - Listener & Connection Management

    private func makeListener() throws -> NWListener {
        let parameters = NWParameters.tcp
        parameters.allowLocalEndpointReuse = true

        switch configuration.bindMode {
        case .loopback:
            let nwPort: NWEndpoint.Port
            if configuration.port == 0 {
                nwPort = .any
            } else if let explicit = NWEndpoint.Port(rawValue: configuration.port) {
                nwPort = explicit
            } else {
                throw EndymionServerError.invalidPort(configuration.port)
            }
            parameters.requiredLocalEndpoint = NWEndpoint.hostPort(
                host: .ipv4(.loopback),
                port: nwPort
            )
            return try NWListener(using: parameters)

        case .lan:
            if configuration.port == 0 {
                return try NWListener(using: parameters)
            }
            guard let explicit = NWEndpoint.Port(rawValue: configuration.port) else {
                throw EndymionServerError.invalidPort(configuration.port)
            }
            return try NWListener(using: parameters, on: explicit)
        }
    }

    private func accept(connection: NWConnection) {
        let connectionID = UUID()
        activeConnections[connectionID] = connection

        let router = self.router
        let config = self.configuration
        let queue = self.connectionQueue

        Task.detached(priority: .userInitiated) { [weak self] in
            await Self.serve(
                connection: connection,
                queue: queue,
                router: router,
                configuration: config
            )
            await self?.removeConnection(id: connectionID)
        }
    }

    private func removeConnection(id: UUID) {
        activeConnections.removeValue(forKey: id)
    }

    // MARK: - Per-Connection HTTP/1.1 Loop

    private static func serve(
        connection: NWConnection,
        queue: DispatchQueue,
        router: EndymionServerRouter,
        configuration: EndymionServerConfiguration
    ) async {
        connection.start(queue: queue)
        defer {
            connection.cancel()
        }

        let timeoutNanoseconds = UInt64(configuration.connectionTimeoutSeconds * 1_000_000_000)
        let timeoutTask = Task.detached(priority: .utility) {
            try? await Task.sleep(nanoseconds: timeoutNanoseconds)
            if !Task.isCancelled {
                connection.cancel()
            }
        }
        defer {
            timeoutTask.cancel()
        }

        var parser = HTTPRequestParser(
            maxHeaderBytes: configuration.maxHeaderBytes,
            maxBodyBytes: configuration.maxRequestBodyBytes
        )
        var receivedAnyBytes = false

        while true {
            guard let received = await receiveChunk(from: connection) else {
                return
            }

            if !received.data.isEmpty {
                receivedAnyBytes = true
            }

            let parseOutcome = parser.append(received.data)
            switch parseOutcome {
            case .incomplete(let shouldSendContinue):
                if shouldSendContinue {
                    let sent = await sendBytes(
                        Data("HTTP/1.1 100 Continue\r\n\r\n".utf8),
                        isFinal: false,
                        on: connection
                    )
                    if !sent {
                        return
                    }
                }
                if received.isEOF {
                    if receivedAnyBytes {
                        let badRequest = HTTPResponse.error(
                            .badRequest,
                            code: "incomplete_request",
                            message: "Client closed connection before completing HTTP request."
                        )
                        _ = await sendBytes(badRequest.serializedHTTP11(), isFinal: true, on: connection)
                    }
                    return
                }

            case .failed(let errorResponse):
                _ = await sendBytes(errorResponse.serializedHTTP11(), isFinal: true, on: connection)
                return

            case .complete(let request):
                let response = await router.handle(request)
                _ = await sendBytes(response.serializedHTTP11(), isFinal: true, on: connection)
                return
            }
        }
    }

    private struct ReceivedChunk: Sendable {
        let data: Data
        let isEOF: Bool
    }

    private static func receiveChunk(from connection: NWConnection) async -> ReceivedChunk? {
        await withCheckedContinuation { continuation in
            connection.receive(minimumIncompleteLength: 1, maximumLength: 65_536) { data, _, isComplete, error in
                if error != nil {
                    continuation.resume(returning: nil)
                    return
                }
                continuation.resume(
                    returning: ReceivedChunk(
                        data: data ?? Data(),
                        isEOF: isComplete
                    )
                )
            }
        }
    }

    private static func sendBytes(
        _ data: Data,
        isFinal: Bool,
        on connection: NWConnection
    ) async -> Bool {
        await withCheckedContinuation { continuation in
            let context: NWConnection.ContentContext = isFinal ? .finalMessage : .defaultMessage
            connection.send(
                content: data,
                contentContext: context,
                isComplete: isFinal,
                completion: .contentProcessed { error in
                    continuation.resume(returning: error == nil)
                }
            )
        }
    }
}
