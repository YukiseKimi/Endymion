import Dispatch
import EndymionCore
import EndymionInference
import EndymionMemory
import EndymionRAG
import EndymionServer
import EndymionTools
import Foundation
import Synchronization

private enum ServerEmbedderChoice: String, Sendable {
    case hash
    case mlx
}

private struct ServerCLIOptions: Sendable {
    var host: String = "127.0.0.1"
    var port: UInt16 = EndymionServerConfiguration.defaultPort
    var databasePath: String = ServerCLIOptions.defaultDatabasePath
    var modelID: String? = nil
    var embedder: ServerEmbedderChoice = .hash
    var bindLAN: Bool = false
    var bearerToken: String? = nil
    var allowOnlineDocs: Bool = false
    var enableBonjour: Bool = false
    var showHelp: Bool = false

    static var defaultDatabasePath: String {
        let appSupport = FileManager.default.urls(
            for: .applicationSupportDirectory,
            in: .userDomainMask
        ).first ?? FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/Application Support", isDirectory: true)
        return appSupport
            .appendingPathComponent("Endymion", isDirectory: true)
            .appendingPathComponent("endymion.sqlite")
            .path
    }
}

private enum ServerCLIError: LocalizedError {
    case missingValue(String)
    case invalidPort(String)
    case invalidHost(String)
    case invalidEmbedder(String)
    case unknownFlag(String)

    var errorDescription: String? {
        switch self {
        case .missingValue(let flag):
            return "Flag '\(flag)' requires a value."
        case .invalidPort(let value):
            return "Invalid TCP port '\(value)'. Expected an integer in 0...65535."
        case .invalidHost(let host):
            return "Host '\(host)' requires '--bind-lan --token <secret>' for non-loopback binding."
        case .invalidEmbedder(let value):
            return "Invalid embedder '\(value)'. Expected 'hash' or 'mlx'."
        case .unknownFlag(let flag):
            return "Unknown flag '\(flag)'. Run 'endymion-server --help' for usage."
        }
    }
}

private func parseServerCLIArguments(_ args: [String]) throws -> ServerCLIOptions {
    var options = ServerCLIOptions()
    var index = 0

    while index < args.count {
        let flag = args[index]
        switch flag {
        case "-h", "--help":
            options.showHelp = true
        case "--host":
            index += 1
            guard index < args.count else { throw ServerCLIError.missingValue(flag) }
            options.host = args[index].trimmingCharacters(in: .whitespacesAndNewlines)
        case "--port":
            index += 1
            guard index < args.count else { throw ServerCLIError.missingValue(flag) }
            guard let parsed = UInt16(args[index]) else {
                throw ServerCLIError.invalidPort(args[index])
            }
            options.port = parsed
        case "--db":
            index += 1
            guard index < args.count else { throw ServerCLIError.missingValue(flag) }
            options.databasePath = NSString(string: args[index]).expandingTildeInPath
        case "--model":
            index += 1
            guard index < args.count else { throw ServerCLIError.missingValue(flag) }
            options.modelID = args[index]
        case "--embedder":
            index += 1
            guard index < args.count else { throw ServerCLIError.missingValue(flag) }
            guard let choice = ServerEmbedderChoice(rawValue: args[index].lowercased()) else {
                throw ServerCLIError.invalidEmbedder(args[index])
            }
            options.embedder = choice
        case "--bind-lan":
            options.bindLAN = true
        case "--token":
            index += 1
            guard index < args.count else { throw ServerCLIError.missingValue(flag) }
            options.bearerToken = args[index]
        case "--online-docs":
            options.allowOnlineDocs = true
        case "--bonjour":
            options.enableBonjour = true
        default:
            throw ServerCLIError.unknownFlag(flag)
        }
        index += 1
    }

    if !options.bindLAN && !EndymionServerConfiguration.isLoopbackHost(options.host) {
        throw ServerCLIError.invalidHost(options.host)
    }

    return options
}

private func printServerUsage() {
    print("""
    Endymion Server — Local HTTP/1.1 + Bonjour Cognitive Tutor Companion

    Usage:
      endymion-server [options]

    Options:
      --host <addr>      Bind address (default: 127.0.0.1; accepts ::1/localhost; non-loopback requires --bind-lan)
      --port <uint16>    TCP listen port, or 0 for ephemeral port (default: \(EndymionServerConfiguration.defaultPort))
      --db <path>        SQLite database path (default: ~/Library/Application Support/Endymion/endymion.sqlite)
      --model <hf-id>    Qwen 3.5 MLX model ID (default: hardware-recommended interactive model)
      --embedder <mode>  RAG embedder: 'hash' (zero-download offline default) or 'mlx' (BGE-small on-demand)
      --bind-lan         Bind across LAN interfaces (REQUIRES --token <secret>)
      --token <secret>   Bearer token protecting /api/* routes (or ENDYMION_SERVER_TOKEN env var)
      --online-docs      Enable opt-in fetch_latest_docs tool (default: Offline Mode)
      --bonjour          Advertise _endymion._tcp over Bonjour on the local network
      -h, --help         Show this help text
    """)
}

private func waitForShutdownSignal() async {
    await withCheckedContinuation { (continuation: CheckedContinuation<Void, Never>) in
        signal(SIGINT, SIG_IGN)
        signal(SIGTERM, SIG_IGN)

        let queue = DispatchQueue(label: "dev.endymion.server.signals")
        let sigint = DispatchSource.makeSignalSource(signal: SIGINT, queue: queue)
        let sigterm = DispatchSource.makeSignalSource(signal: SIGTERM, queue: queue)
        let resumed = Mutex<Bool>(false)

        let finish: @Sendable () -> Void = {
            let shouldResume = resumed.withLock { already -> Bool in
                guard !already else { return false }
                already = true
                return true
            }
            guard shouldResume else { return }
            sigint.cancel()
            sigterm.cancel()
            continuation.resume()
        }

        sigint.setEventHandler(handler: finish)
        sigterm.setEventHandler(handler: finish)
        sigint.resume()
        sigterm.resume()
    }
}

do {
    let options = try parseServerCLIArguments(Array(CommandLine.arguments.dropFirst()))
    if options.showHelp {
        printServerUsage()
        exit(0)
    }

    let hardwareProfile = HardwareProfile.detect()
    let modelID = options.modelID ?? hardwareProfile.defaultInteractiveModelID
    let envToken = ProcessInfo.processInfo.environment["ENDYMION_SERVER_TOKEN"]
    let effectiveToken = options.bearerToken ?? envToken
    let bindMode: ServerBindMode = options.bindLAN ? .lan : .loopback
    let explicitHost: String? = (bindMode == .lan && options.host == "127.0.0.1") ? nil : options.host

    let serverConfig = EndymionServerConfiguration(
        bindMode: bindMode,
        bindHost: explicitHost,
        port: options.port,
        bearerToken: effectiveToken,
        enableBonjour: options.enableBonjour
    )
    try serverConfig.validate()

    let dbURL = URL(fileURLWithPath: options.databasePath)
    let parentDir = dbURL.deletingLastPathComponent()
    try FileManager.default.createDirectory(at: parentDir, withIntermediateDirectories: true)

    let database = try EndymionDatabase.open(atPath: dbURL.path)
    let memoryStore = MemoryStore(database: database)
    _ = try memoryStore.fetchOrCreateDefaultProfile()

    let watchdog = MemoryPressureWatchdog(cacheClearer: MemoryPressureWatchdog.mlxCacheClearer)

    let embedder: any TextEmbeddingProvider
    switch options.embedder {
    case .hash:
        embedder = DeterministicHashEmbedder()
    case .mlx:
        let mlxEmbedder = MLXTextEmbedder()
        watchdog.addObserver { _ in
            Task {
                await mlxEmbedder.unload()
            }
        }
        embedder = mlxEmbedder
    }

    let ragPipeline = RAGPipeline(
        store: memoryStore,
        embedder: embedder,
        autoUnloadEmbedder: true
    )
    let engine = Qwen35Engine(
        modelID: modelID,
        hardwareProfile: hardwareProfile,
        watchdog: watchdog
    )
    await engine.attachMemoryPressureWatchdog()

    let router = EndymionServerRouter(
        memoryStore: memoryStore,
        ragPipeline: ragPipeline,
        engine: engine,
        codeVerifier: CodeSnippetVerifier(),
        webDocsFetcher: WebDocsFetcher(policy: DocsPolicy(allowOnlineDocs: options.allowOnlineDocs)),
        hardwareProfile: hardwareProfile,
        watchdog: watchdog,
        modelID: modelID,
        allowOnlineDocs: options.allowOnlineDocs,
        bearerToken: serverConfig.bearerToken
    )

    let server = try EndymionHTTPServer(configuration: serverConfig, router: router)
    let actualPort = try await server.start()

    let displayHost = explicitHost ?? (bindMode == .lan ? "0.0.0.0" : "127.0.0.1")
    let listenLabel = "\(displayHost):\(actualPort) (\(bindMode.rawValue))"
    let authLabel = serverConfig.bearerToken == nil ? "disabled (loopback only)" : "Bearer token enabled"
    let docsLabel = options.allowOnlineDocs ? "Online Docs opt-in ENABLED" : "Offline Mode"
    let bonjourLabel = options.enableBonjour ? "_endymion._tcp advertised" : "disabled"
    let embedderLabel = options.embedder == .mlx ? "MLXTextEmbedder (BGE-small, auto-unload)" : "DeterministicHashEmbedder (zero-weight offline)"

    print("""
    === Endymion Server Running ===
    Listen:        http://\(listenLabel)
    Auth:          \(authLabel)
    Bonjour:       \(bonjourLabel)
    Hardware Tier: \(hardwareProfile.tier.rawValue) (\(String(format: "%.1f GiB", hardwareProfile.physicalMemoryGiB)), MLX cap \(hardwareProfile.mlxCacheLimitMiB) MiB)
    Model:         \(modelID)
    Embedder:      \(embedderLabel)
    Docs Policy:   \(docsLabel)
    Database:      \(dbURL.path)
    Press Ctrl+C to stop cleanly.
    """)
    fflush(stdout)

    await waitForShutdownSignal()
    print("\n[endymion-server] Shutting down cleanly...")
    await server.stop()
    await engine.unload()
    await embedder.unload()
    watchdog.stop()
} catch {
    fputs("Error: \(error.localizedDescription)\n", stderr)
    exit(1)
}
