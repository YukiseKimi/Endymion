import Foundation
import Network
import Synchronization

// MARK: - Server Bind Mode, Configuration & Errors

/// Network interface binding mode for ``EndymionHTTPServer``.
public enum ServerBindMode: String, Sendable, Codable, Equatable, CaseIterable {
    /// Strict loopback binding (`127.0.0.1` or `::1` only). Default safe mode.
    case loopback
    /// Home LAN binding across interfaces (`0.0.0.0` / IPv6 or explicit host). Requires a non-empty `bearerToken`.
    case lan
}

/// Configuration for ``EndymionHTTPServer``.
public struct EndymionServerConfiguration: Sendable, Equatable {
    public static let defaultPort: UInt16 = 8484
    public static let defaultMaxConcurrentConnections: Int = 64
    public static let bonjourServiceType = "_endymion._tcp"

    public let bindMode: ServerBindMode
    /// Optional explicit bind host (e.g., `"127.0.0.1"`, `"::1"`, `"0.0.0.0"`, or a specific LAN IP).
    public let bindHost: String?
    public let port: UInt16
    public let bearerToken: String?
    public let enableBonjour: Bool
    public let bonjourServiceName: String
    public let maxHeaderBytes: Int
    public let maxRequestBodyBytes: Int
    public let maxConcurrentConnections: Int
    public let connectionTimeoutSeconds: TimeInterval

    public init(
        bindMode: ServerBindMode = .loopback,
        bindHost: String? = nil,
        port: UInt16 = EndymionServerConfiguration.defaultPort,
        bearerToken: String? = nil,
        enableBonjour: Bool = false,
        bonjourServiceName: String = "Endymion Tutor",
        maxHeaderBytes: Int = HTTPRequestParser.defaultMaxHeaderBytes,
        maxRequestBodyBytes: Int = EndymionServerRouter.defaultMaxRequestBodyBytes,
        maxConcurrentConnections: Int = EndymionServerConfiguration.defaultMaxConcurrentConnections,
        connectionTimeoutSeconds: TimeInterval = 30.0
    ) {
        let trimmedHost = bindHost?.trimmingCharacters(in: .whitespacesAndNewlines)
        let trimmedToken = bearerToken?.trimmingCharacters(in: .whitespacesAndNewlines)
        self.bindMode = bindMode
        self.bindHost = (trimmedHost?.isEmpty == false) ? trimmedHost : nil
        self.port = port
        self.bearerToken = (trimmedToken?.isEmpty == false) ? trimmedToken : nil
        self.enableBonjour = enableBonjour
        self.bonjourServiceName = bonjourServiceName
        self.maxHeaderBytes = max(1_024, maxHeaderBytes)
        self.maxRequestBodyBytes = max(1, maxRequestBodyBytes)
        self.maxConcurrentConnections = max(1, maxConcurrentConnections)
        self.connectionTimeoutSeconds = min(max(connectionTimeoutSeconds, 0.01), 86_400.0)
    }

    /// Validates safety invariants:
    /// - `.lan` binding is strictly forbidden without a non-empty bearer token.
    /// - `.loopback` binding rejects any explicit non-loopback `bindHost`.
    public func validate() throws {
        if bindMode == .lan {
            guard let token = bearerToken, !token.isEmpty else {
                throw EndymionServerError.lanRequiresBearerToken
            }
        } else if let host = bindHost {
            guard Self.isLoopbackHost(host) else {
                throw EndymionServerError.invalidHost(host)
            }
        }
    }

    /// Returns whether `host` refers to IPv4/IPv6 loopback (`127.0.0.1`, `localhost`, or `::1`).
    public static func isLoopbackHost(_ rawHost: String) -> Bool {
        var normalized = rawHost.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if normalized.hasPrefix("[") && normalized.hasSuffix("]") && normalized.count >= 2 {
            normalized.removeFirst()
            normalized.removeLast()
        }
        return normalized == "127.0.0.1" || normalized == "localhost" || normalized == "::1"
    }
}

/// Typed errors raised while configuring or running ``EndymionHTTPServer``.
public enum EndymionServerError: Error, LocalizedError, Sendable, Equatable {
    case lanRequiresBearerToken
    case bearerTokenMismatch
    case invalidHost(String)
    case invalidPort(UInt16)
    case alreadyRunning
    case listenerFailed(String)

    public var errorDescription: String? {
        switch self {
        case .lanRequiresBearerToken:
            return "Refusing to bind EndymionServer on LAN without a non-empty bearer token."
        case .bearerTokenMismatch:
            return "EndymionServerConfiguration bearerToken does not match EndymionServerRouter bearerToken."
        case .invalidHost(let host):
            return "Bind host '\(host)' is invalid for the selected bind mode."
        case .invalidPort(let port):
            return "Invalid TCP listen port \(port)."
        case .alreadyRunning:
            return "EndymionHTTPServer is already starting or running."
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

    private enum LifecycleState {
        case idle
        case starting(NWListener, cancelStartup: @Sendable () -> Void)
        case running(NWListener, UInt16)
    }

    private struct ActiveConnection {
        let connection: NWConnection
        let task: Task<Void, Never>
    }

    private struct StartupGateState {
        var continuation: CheckedContinuation<UInt16, Error>?
        var pendingResult: Result<UInt16, Error>?
        var finished = false
    }

    private let listenerQueue: DispatchQueue
    private let connectionQueue: DispatchQueue
    private var lifecycle: LifecycleState = .idle
    private var activeConnections: [UUID: ActiveConnection] = [:]

    public init(
        configuration: EndymionServerConfiguration = .init(),
        router: EndymionServerRouter
    ) throws {
        try configuration.validate()
        let tokensMatch: Bool
        switch (configuration.bearerToken, router.bearerToken) {
        case (nil, nil):
            tokensMatch = true
        case let (configToken?, routerToken?):
            tokensMatch = BearerTokenAuthenticator.constantTimeEquals(configToken, routerToken)
        default:
            tokensMatch = false
        }
        guard tokensMatch else {
            throw EndymionServerError.bearerTokenMismatch
        }

        self.configuration = configuration
        self.router = router
        self.listenerQueue = DispatchQueue(
            label: "dev.endymion.server.listener",
            qos: .userInitiated
        )
        // Serial queue for NWConnection event delivery per Network.framework contract.
        self.connectionQueue = DispatchQueue(
            label: "dev.endymion.server.connections",
            qos: .userInitiated
        )
    }

    /// Actual TCP port currently bound by the listener (especially useful when configured with port `0`).
    public var actualPort: UInt16? {
        if case .running(_, let port) = lifecycle {
            return port
        }
        return nil
    }

    /// Whether the HTTP listener is currently accepting connections.
    public var isRunning: Bool {
        if case .running = lifecycle {
            return true
        }
        return false
    }

    /// Starts listening on the configured interface and port, returning the bound TCP port.
    @discardableResult
    public func start() async throws -> UInt16 {
        try configuration.validate()
        guard case .idle = lifecycle else {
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

        let startupGate = Mutex(StartupGateState())
        let finishStartup: @Sendable (Result<UInt16, Error>) -> Void = { outcome in
            let continuationToResume: CheckedContinuation<UInt16, Error>? = startupGate.withLock { state in
                guard !state.finished else { return nil }
                if let cont = state.continuation {
                    state.finished = true
                    state.continuation = nil
                    return cont
                }
                if state.pendingResult == nil {
                    state.pendingResult = outcome
                }
                return nil
            }
            if let continuationToResume {
                switch outcome {
                case .success(let port):
                    continuationToResume.resume(returning: port)
                case .failure(let error):
                    continuationToResume.resume(throwing: error)
                }
            }
        }

        lifecycle = .starting(nwListener) {
            finishStartup(
                .failure(
                    EndymionServerError.listenerFailed("Listener was stopped during startup.")
                )
            )
        }

        nwListener.newConnectionHandler = { [weak self] connection in
            Task { [weak self] in
                await self?.accept(connection: connection)
            }
        }

        nwListener.stateUpdateHandler = { [weak self] state in
            switch state {
            case .ready:
                if let port = nwListener.port?.rawValue, port > 0 {
                    finishStartup(.success(port))
                } else {
                    nwListener.cancel()
                    finishStartup(
                        .failure(
                            EndymionServerError.listenerFailed("Listener became ready without a bound port.")
                        )
                    )
                }

            case .waiting(let error):
                // macOS reports EADDRINUSE / bind conflicts as `.waiting(error)` rather than `.failed`.
                // Cancel and fail startup immediately instead of hanging indefinitely.
                let stillStarting = startupGate.withLock { !$0.finished }
                if stillStarting {
                    nwListener.cancel()
                    finishStartup(.failure(EndymionServerError.listenerFailed(error.localizedDescription)))
                }

            case .failed(let error):
                nwListener.cancel()
                finishStartup(.failure(EndymionServerError.listenerFailed(error.localizedDescription)))
                Task { [weak self] in
                    await self?.handleListenerTerminated(nwListener)
                }

            case .cancelled:
                finishStartup(.failure(EndymionServerError.listenerFailed("Listener cancelled before becoming ready.")))
                Task { [weak self] in
                    await self?.handleListenerTerminated(nwListener)
                }

            case .setup:
                break

            @unknown default:
                break
            }
        }

        do {
            let resolvedPort: UInt16 = try await withTaskCancellationHandler {
                try await withCheckedThrowingContinuation { continuation in
                    let immediate: Result<UInt16, Error>? = startupGate.withLock { state in
                        if let pending = state.pendingResult {
                            state.finished = true
                            state.pendingResult = nil
                            return pending
                        }
                        if Task.isCancelled {
                            state.finished = true
                            return .failure(CancellationError())
                        }
                        state.continuation = continuation
                        return nil
                    }
                    if let immediate {
                        if case .failure = immediate {
                            nwListener.cancel()
                        }
                        switch immediate {
                        case .success(let port):
                            continuation.resume(returning: port)
                        case .failure(let error):
                            continuation.resume(throwing: error)
                        }
                    } else {
                        nwListener.start(queue: listenerQueue)
                    }
                }
            } onCancel: {
                nwListener.cancel()
                finishStartup(.failure(CancellationError()))
            }

            // Ensure stop() was not called concurrently while awaiting startup.
            if case .starting(let current, _) = lifecycle, current === nwListener {
                lifecycle = .running(nwListener, resolvedPort)
                return resolvedPort
            }

            nwListener.cancel()
            throw EndymionServerError.listenerFailed("Listener was stopped during startup.")
        } catch {
            if case .starting(let current, _) = lifecycle, current === nwListener {
                lifecycle = .idle
            }
            nwListener.newConnectionHandler = nil
            nwListener.stateUpdateHandler = nil
            nwListener.cancel()
            throw error
        }
    }

    /// Gracefully stops the listener, cancels and awaits all active client connection tasks,
    /// and flushes pending router bookkeeping (idempotent).
    public func stop() async {
        let existingListener: NWListener?
        let cancelStartup: (@Sendable () -> Void)?
        switch lifecycle {
        case .idle:
            existingListener = nil
            cancelStartup = nil
        case .starting(let listener, let startupCanceller):
            existingListener = listener
            cancelStartup = startupCanceller
        case .running(let listener, _):
            existingListener = listener
            cancelStartup = nil
        }
        lifecycle = .idle

        existingListener?.newConnectionHandler = nil
        existingListener?.stateUpdateHandler = nil
        existingListener?.cancel()
        cancelStartup?()

        let openEntries = Array(activeConnections.values)
        activeConnections.removeAll()
        for entry in openEntries {
            entry.connection.cancel()
            entry.task.cancel()
        }
        for entry in openEntries {
            await entry.task.value
        }

        await router.flushAllBookkeeping()
    }

    // MARK: - Listener & Connection Management

    private func handleListenerTerminated(_ terminatedListener: NWListener) {
        switch lifecycle {
        case .starting(let current, _) where current === terminatedListener:
            lifecycle = .idle
        case .running(let current, _) where current === terminatedListener:
            lifecycle = .idle
        default:
            break
        }
    }

    private func makeListener() throws -> NWListener {
        let parameters = NWParameters.tcp
        parameters.allowLocalEndpointReuse = true

        let nwPort: NWEndpoint.Port
        if configuration.port == 0 {
            nwPort = .any
        } else if let explicit = NWEndpoint.Port(rawValue: configuration.port) {
            nwPort = explicit
        } else {
            throw EndymionServerError.invalidPort(configuration.port)
        }

        switch configuration.bindMode {
        case .loopback:
            let host = resolveLoopbackEndpointHost(configuration.bindHost)
            parameters.requiredLocalEndpoint = NWEndpoint.hostPort(host: host, port: nwPort)
            return try NWListener(using: parameters)

        case .lan:
            if let explicitHost = configuration.bindHost {
                let normalized = stripBrackets(explicitHost).lowercased()
                if normalized != "0.0.0.0" && normalized != "::" && normalized != "*" {
                    let nwHost = NWEndpoint.Host(stripBrackets(explicitHost))
                    parameters.requiredLocalEndpoint = NWEndpoint.hostPort(host: nwHost, port: nwPort)
                    return try NWListener(using: parameters)
                }
            }
            if configuration.port == 0 {
                return try NWListener(using: parameters)
            }
            return try NWListener(using: parameters, on: nwPort)
        }
    }

    private func resolveLoopbackEndpointHost(_ rawHost: String?) -> NWEndpoint.Host {
        guard let rawHost else {
            return .ipv4(.loopback)
        }
        let normalized = stripBrackets(rawHost).lowercased()
        if normalized == "::1" {
            return .ipv6(.loopback)
        }
        return .ipv4(.loopback)
    }

    private func stripBrackets(_ rawHost: String) -> String {
        var host = rawHost.trimmingCharacters(in: .whitespacesAndNewlines)
        if host.hasPrefix("[") && host.hasSuffix("]") && host.count >= 2 {
            host.removeFirst()
            host.removeLast()
        }
        return host
    }

    private func accept(connection: NWConnection) {
        guard case .running = lifecycle,
              activeConnections.count < configuration.maxConcurrentConnections
        else {
            connection.cancel()
            return
        }

        let connectionID = UUID()
        let router = self.router
        let config = self.configuration
        let queue = self.connectionQueue

        let task = Task.detached(priority: .userInitiated) { [weak self] in
            await Self.serve(
                connection: connection,
                queue: queue,
                router: router,
                configuration: config
            )
            await self?.removeConnection(id: connectionID)
        }
        activeConnections[connectionID] = ActiveConnection(connection: connection, task: task)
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
        guard !Task.isCancelled else {
            connection.cancel()
            return
        }
        connection.start(queue: queue)
        defer {
            connection.cancel()
        }

        // Timeout is strictly scoped to reading/parsing the incoming HTTP request —
        // cancelled immediately once parsed so long LLM generations are never aborted.
        let timeoutSeconds = min(max(configuration.connectionTimeoutSeconds, 0.01), 86_400.0)
        let readTimeoutTask = Task.detached(priority: .utility) {
            try? await Task.sleep(for: .seconds(timeoutSeconds))
            if !Task.isCancelled {
                connection.cancel()
            }
        }
        defer {
            readTimeoutTask.cancel()
        }

        var parser = HTTPRequestParser(
            maxHeaderBytes: configuration.maxHeaderBytes,
            maxBodyBytes: configuration.maxRequestBodyBytes
        )
        var receivedAnyBytes = false

        while !Task.isCancelled {
            guard let received = await receiveChunk(from: connection) else {
                return
            }

            if !received.data.isEmpty {
                receivedAnyBytes = true
            } else if !received.isEOF {
                // Guard against empty non-EOF deliveries spinning the read loop.
                return
            }

            let parseOutcome = parser.append(received.data)
            switch parseOutcome {
            case .incomplete(let shouldSendContinue):
                if shouldSendContinue && !received.isEOF {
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
                    readTimeoutTask.cancel()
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
                readTimeoutTask.cancel()
                _ = await sendBytes(errorResponse.serializedHTTP11(), isFinal: true, on: connection)
                return

            case .complete(let request):
                // Cancel request-read timeout BEFORE executing potentially long Qwen 3.5 inference.
                readTimeoutTask.cancel()
                guard !Task.isCancelled else { return }
                let response = await router.handle(request)
                guard !Task.isCancelled else { return }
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
