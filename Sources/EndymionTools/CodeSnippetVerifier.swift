import Darwin
import Foundation
import Synchronization

/// Result of compiling (for Swift/C) and executing a code snippet in an isolated local sandbox.
public struct CodeVerificationResult: Sendable, Codable, Equatable {
    public let language: CodeLanguage
    public let succeeded: Bool
    public let timedOut: Bool
    public let compileExitCode: Int32?
    public let runExitCode: Int32?
    public let stdout: String
    public let stderr: String
    public let expectedOutputMatched: Bool?
    public let durationSeconds: Double
    public let stdoutTruncated: Bool
    public let stderrTruncated: Bool

    public init(
        language: CodeLanguage,
        succeeded: Bool,
        timedOut: Bool,
        compileExitCode: Int32?,
        runExitCode: Int32?,
        stdout: String,
        stderr: String,
        expectedOutputMatched: Bool?,
        durationSeconds: Double,
        stdoutTruncated: Bool = false,
        stderrTruncated: Bool = false
    ) {
        self.language = language
        self.succeeded = succeeded
        self.timedOut = timedOut
        self.compileExitCode = compileExitCode
        self.runExitCode = runExitCode
        self.stdout = stdout
        self.stderr = stderr
        self.expectedOutputMatched = expectedOutputMatched
        self.durationSeconds = durationSeconds
        self.stdoutTruncated = stdoutTruncated
        self.stderrTruncated = stderrTruncated
    }
}

/// Errors thrown when the local sandbox or toolchain cannot be launched.
public enum CodeSnippetVerifierError: Error, LocalizedError, Sendable, Equatable {
    case executableNotFound(String)
    case launchFailed(executable: String, detail: String)

    public var errorDescription: String? {
        switch self {
        case .executableNotFound(let path):
            return "Required local toolchain executable not found at '\(path)'."
        case .launchFailed(let executable, let detail):
            return "Failed to launch '\(executable)': \(detail)."
        }
    }
}

/// Sandboxed local compiler/runner for `verify_code_snippet` supporting Swift, C, and Python.
///
/// Each execution runs inside a fresh ephemeral temporary directory (always removed in `defer`)
/// with a sanitized minimal environment (`PATH`, `HOME`, `TMPDIR` redirected into the sandbox),
/// `stdin` attached to `/dev/null`, capped stdout/stderr capture, and non-blocking timeouts.
public struct CodeSnippetVerifier: Sendable {
    public static let defaultCompileTimeoutSeconds: TimeInterval = 15.0
    public static let defaultRunTimeoutSeconds: TimeInterval = 3.0
    public static let defaultMaxOutputBytes: Int = 32 * 1024

    public let compileTimeoutSeconds: TimeInterval
    public let runTimeoutSeconds: TimeInterval
    public let maxOutputBytes: Int
    public let temporaryDirectoryBase: URL

    private static let swiftcPath = "/usr/bin/swiftc"
    private static let clangPath = "/usr/bin/clang"
    private static let python3Path = "/usr/bin/python3"

    public init(
        compileTimeoutSeconds: TimeInterval = CodeSnippetVerifier.defaultCompileTimeoutSeconds,
        runTimeoutSeconds: TimeInterval = CodeSnippetVerifier.defaultRunTimeoutSeconds,
        maxOutputBytes: Int = CodeSnippetVerifier.defaultMaxOutputBytes,
        temporaryDirectoryBase: URL = FileManager.default.temporaryDirectory
    ) {
        self.compileTimeoutSeconds = max(0.05, compileTimeoutSeconds)
        self.runTimeoutSeconds = max(0.05, runTimeoutSeconds)
        self.maxOutputBytes = max(1, maxOutputBytes)
        self.temporaryDirectoryBase = temporaryDirectoryBase
    }

    /// Verifies a decoded `verify_code_snippet` tool invocation.
    public func verify(_ arguments: VerifyCodeSnippetArguments) async throws -> CodeVerificationResult {
        try arguments.validate()
        return try await verify(
            language: arguments.language,
            code: arguments.code,
            expectedOutput: arguments.expectedOutput
        )
    }

    /// Compiles (if applicable) and runs `code` in an isolated temporary directory.
    public func verify(
        language: CodeLanguage,
        code: String,
        expectedOutput: String? = nil
    ) async throws -> CodeVerificationResult {
        try VerifyCodeSnippetArguments(
            language: language,
            code: code,
            expectedOutput: expectedOutput
        ).validate()

        let startInstant = ContinuousClock.now
        let rawWorkDir = temporaryDirectoryBase.appendingPathComponent(
            "endymion-verify-\(UUID().uuidString)",
            isDirectory: true
        )
        try FileManager.default.createDirectory(at: rawWorkDir, withIntermediateDirectories: true)
        let workDir = Self.canonicalRealPath(for: rawWorkDir)
        defer { try? FileManager.default.removeItem(at: workDir) }

        let sanitizedEnv: [String: String] = [
            "PATH": "/usr/bin:/bin:/usr/sbin:/sbin",
            "HOME": workDir.path,
            "TMPDIR": workDir.path,
            "LANG": "en_US.UTF-8"
        ]

        switch language {
        case .swift:
            return try await verifyCompiled(
                language: .swift,
                compilerPath: Self.swiftcPath,
                sourceFilename: "main.swift",
                code: code,
                expectedOutput: expectedOutput,
                workDir: workDir,
                environment: sanitizedEnv,
                startInstant: startInstant
            ) { sourceURL, binaryURL in
                let moduleCacheURL = workDir.appendingPathComponent("module-cache", isDirectory: true)
                return [
                    "-module-cache-path", moduleCacheURL.path,
                    sourceURL.path,
                    "-o", binaryURL.path
                ]
            }

        case .c:
            return try await verifyCompiled(
                language: .c,
                compilerPath: Self.clangPath,
                sourceFilename: "main.c",
                code: code,
                expectedOutput: expectedOutput,
                workDir: workDir,
                environment: sanitizedEnv,
                startInstant: startInstant
            ) { sourceURL, binaryURL in
                [
                    "-std=c17",
                    sourceURL.path,
                    "-o", binaryURL.path
                ]
            }

        case .python:
            guard FileManager.default.isExecutableFile(atPath: Self.python3Path) else {
                throw CodeSnippetVerifierError.executableNotFound(Self.python3Path)
            }

            let sourceURL = workDir.appendingPathComponent("main.py")
            try Data(code.utf8).write(to: sourceURL, options: .atomic)

            let runOutcome = try await ProcessRunner.run(
                executableURL: URL(fileURLWithPath: Self.python3Path),
                arguments: ["-I", "-B", sourceURL.path],
                workingDirectory: workDir,
                environment: sanitizedEnv,
                timeoutSeconds: runTimeoutSeconds,
                maxOutputBytes: maxOutputBytes
            )

            let elapsed = elapsedSeconds(since: startInstant)
            let ranCleanly = !runOutcome.timedOut && runOutcome.exitCode == 0
            let expectedMatched = Self.evaluateExpectedOutput(
                expectedOutput: expectedOutput,
                actualStdout: runOutcome.stdout,
                stdoutTruncated: runOutcome.stdoutTruncated,
                executedCleanly: ranCleanly
            )
            let succeeded = ranCleanly && (expectedMatched ?? true)

            return CodeVerificationResult(
                language: .python,
                succeeded: succeeded,
                timedOut: runOutcome.timedOut,
                compileExitCode: nil,
                runExitCode: runOutcome.exitCode,
                stdout: runOutcome.stdout,
                stderr: runOutcome.stderr,
                expectedOutputMatched: expectedMatched,
                durationSeconds: elapsed,
                stdoutTruncated: runOutcome.stdoutTruncated,
                stderrTruncated: runOutcome.stderrTruncated
            )
        }
    }

    private func verifyCompiled(
        language: CodeLanguage,
        compilerPath: String,
        sourceFilename: String,
        code: String,
        expectedOutput: String?,
        workDir: URL,
        environment: [String: String],
        startInstant: ContinuousClock.Instant,
        compilerArguments: (URL, URL) -> [String]
    ) async throws -> CodeVerificationResult {
        guard FileManager.default.isExecutableFile(atPath: compilerPath) else {
            throw CodeSnippetVerifierError.executableNotFound(compilerPath)
        }

        let sourceURL = workDir.appendingPathComponent(sourceFilename)
        let binaryURL = workDir.appendingPathComponent("snippet")
        try Data(code.utf8).write(to: sourceURL, options: .atomic)

        let compileOutcome = try await ProcessRunner.run(
            executableURL: URL(fileURLWithPath: compilerPath),
            arguments: compilerArguments(sourceURL, binaryURL),
            workingDirectory: workDir,
            environment: environment,
            timeoutSeconds: compileTimeoutSeconds,
            maxOutputBytes: maxOutputBytes
        )

        if compileOutcome.timedOut || compileOutcome.exitCode != 0 {
            let elapsed = elapsedSeconds(since: startInstant)
            return CodeVerificationResult(
                language: language,
                succeeded: false,
                timedOut: compileOutcome.timedOut,
                compileExitCode: compileOutcome.exitCode,
                runExitCode: nil,
                stdout: compileOutcome.stdout,
                stderr: compileOutcome.stderr,
                expectedOutputMatched: expectedOutput == nil ? nil : false,
                durationSeconds: elapsed,
                stdoutTruncated: compileOutcome.stdoutTruncated,
                stderrTruncated: compileOutcome.stderrTruncated
            )
        }

        let runOutcome = try await ProcessRunner.run(
            executableURL: binaryURL,
            arguments: [],
            workingDirectory: workDir,
            environment: environment,
            timeoutSeconds: runTimeoutSeconds,
            maxOutputBytes: maxOutputBytes
        )

        let elapsed = elapsedSeconds(since: startInstant)
        let ranCleanly = !runOutcome.timedOut && runOutcome.exitCode == 0
        let expectedMatched = Self.evaluateExpectedOutput(
            expectedOutput: expectedOutput,
            actualStdout: runOutcome.stdout,
            stdoutTruncated: runOutcome.stdoutTruncated,
            executedCleanly: ranCleanly
        )
        let succeeded = ranCleanly && (expectedMatched ?? true)

        return CodeVerificationResult(
            language: language,
            succeeded: succeeded,
            timedOut: runOutcome.timedOut,
            compileExitCode: compileOutcome.exitCode,
            runExitCode: runOutcome.exitCode,
            stdout: runOutcome.stdout,
            stderr: runOutcome.stderr,
            expectedOutputMatched: expectedMatched,
            durationSeconds: elapsed,
            stdoutTruncated: runOutcome.stdoutTruncated,
            stderrTruncated: runOutcome.stderrTruncated
        )
    }

    private func elapsedSeconds(since start: ContinuousClock.Instant) -> Double {
        let duration = ContinuousClock.now - start
        let components = duration.components
        return Double(components.seconds) + Double(components.attoseconds) / 1e18
    }

    private static func evaluateExpectedOutput(
        expectedOutput: String?,
        actualStdout: String,
        stdoutTruncated: Bool,
        executedCleanly: Bool
    ) -> Bool? {
        guard let expectedOutput else { return nil }
        guard executedCleanly, !stdoutTruncated else { return false }
        return normalizeOutput(actualStdout) == normalizeOutput(expectedOutput)
    }

    private static func normalizeOutput(_ text: String) -> String {
        text
            .replacingOccurrences(of: "\r\n", with: "\n")
            .trimmingCharacters(in: .whitespacesAndNewlines)
    }

    /// Resolves `/var` -> `/private/var` via POSIX `realpath` so `HOME`, `TMPDIR`,
    /// and `currentDirectoryURL` match `getcwd()` inside child processes.
    private static func canonicalRealPath(for url: URL) -> URL {
        guard let cPath = Darwin.realpath(url.path, nil) else {
            return url.resolvingSymlinksInPath()
        }
        defer { free(cPath) }
        return URL(fileURLWithPath: String(cString: cPath), isDirectory: true)
    }
}

// MARK: - Non-Blocking Bounded Subprocess Runner

private struct ProcessOutcome: Sendable {
    let exitCode: Int32
    let timedOut: Bool
    let stdout: String
    let stderr: String
    let stdoutTruncated: Bool
    let stderrTruncated: Bool
}

/// Bounded byte collector that caps retained bytes while still draining the pipe to EOF
/// so noisy child processes cannot deadlock on a full pipe or OOM the host.
private final class CappedByteCollector: Sendable {
    private struct Storage {
        var data = Data()
        var truncated = false
    }

    private let maxBytes: Int
    private let storage = Mutex(Storage())

    init(maxBytes: Int) {
        self.maxBytes = maxBytes
    }

    func append(_ chunk: Data) {
        guard !chunk.isEmpty else { return }
        storage.withLock { state in
            let remaining = maxBytes - state.data.count
            if remaining <= 0 {
                state.truncated = true
                return
            }
            if chunk.count <= remaining {
                state.data.append(chunk)
            } else {
                state.data.append(chunk.prefix(remaining))
                state.truncated = true
            }
        }
    }

    func snapshot() -> (String, Bool) {
        storage.withLock { state in
            (String(decoding: state.data, as: UTF8.self), state.truncated)
        }
    }
}

/// Coordinates Foundation `Process` lifecycle, termination escalation, and Swift async resumption.
///
/// `@unchecked Sendable` is safe because all mutable state is isolated inside `Mutex<State>`,
/// and `process` is only accessed for `terminate()` / `processIdentifier` after launch.
private final class ProcessLifecycleCoordinator: @unchecked Sendable {
    private struct State {
        var terminated = false
        var timedOut = false
        var cancelled = false
        var exitCode: Int32 = -1
        var exitContinuation: CheckedContinuation<Int32, Never>?
        var pid: pid_t = 0
    }

    private let process: Process
    private let state = Mutex(State())
    private let controlQueue: DispatchQueue

    init(process: Process, controlQueue: DispatchQueue) {
        self.process = process
        self.controlQueue = controlQueue
    }

    func recordLaunchedPID(_ pid: pid_t) {
        state.withLock { $0.pid = pid }
    }

    func handleTermination(exitCode: Int32) {
        let continuation: CheckedContinuation<Int32, Never>? = state.withLock { s in
            s.terminated = true
            s.exitCode = exitCode
            let cont = s.exitContinuation
            s.exitContinuation = nil
            return cont
        }
        continuation?.resume(returning: exitCode)
    }

    func waitForExit() async -> Int32 {
        await withCheckedContinuation { continuation in
            let immediateExitCode: Int32? = state.withLock { s in
                if s.terminated {
                    return s.exitCode
                }
                s.exitContinuation = continuation
                return nil
            }
            if let immediateExitCode {
                continuation.resume(returning: immediateExitCode)
            }
        }
    }

    func triggerTimeout() {
        let shouldKill: pid_t? = state.withLock { s in
            guard !s.terminated else { return nil }
            s.timedOut = true
            return s.pid
        }
        if let pid = shouldKill {
            terminateWithEscalation(pid: pid)
        }
    }

    func triggerCancellation() {
        let shouldKill: pid_t? = state.withLock { s in
            guard !s.terminated else { return nil }
            s.cancelled = true
            return s.pid
        }
        if let pid = shouldKill {
            terminateWithEscalation(pid: pid)
        }
    }

    func snapshotFlags() -> (timedOut: Bool, cancelled: Bool) {
        state.withLock { ($0.timedOut, $0.cancelled) }
    }

    private func terminateWithEscalation(pid: pid_t) {
        if process.isRunning {
            process.terminate()
        } else if pid > 0 {
            _ = Darwin.kill(pid, SIGTERM)
        }

        // Escalate to SIGKILL if the process ignores SIGTERM.
        controlQueue.asyncAfter(deadline: .now() + .milliseconds(75)) { [weak self] in
            guard let self else { return }
            let stillAlive = self.state.withLock { !$0.terminated }
            if stillAlive, pid > 0 {
                _ = Darwin.kill(pid, SIGKILL)
            }
        }
    }
}

/// Thread-safe, idempotent wrapper around a pipe's reading `FileHandle` so both the
/// background drain loop and any timeout fallback can safely close it at most once.
private final class PipeReadHandle: @unchecked Sendable {
    private let handle: FileHandle
    private let closed = Mutex(false)

    init(_ handle: FileHandle) {
        self.handle = handle
    }

    func readChunk(maxBytes: Int = 4096) -> Data? {
        do {
            return try handle.read(upToCount: maxBytes)
        } catch {
            return nil
        }
    }

    func closeOnce() {
        let shouldClose = closed.withLock { alreadyClosed -> Bool in
            guard !alreadyClosed else { return false }
            alreadyClosed = true
            return true
        }
        if shouldClose {
            try? handle.close()
        }
    }
}

private enum ProcessRunner {
    private static let pipeReaderQueue = DispatchQueue(
        label: "dev.endymion.tools.pipe-reader",
        qos: .userInitiated,
        attributes: .concurrent
    )
    private static let controlQueue = DispatchQueue(
        label: "dev.endymion.tools.process-control",
        qos: .userInitiated
    )

    static func run(
        executableURL: URL,
        arguments: [String],
        workingDirectory: URL,
        environment: [String: String],
        timeoutSeconds: TimeInterval,
        maxOutputBytes: Int
    ) async throws -> ProcessOutcome {
        try Task.checkCancellation()

        let process = Process()
        let stdoutPipe = Pipe()
        let stderrPipe = Pipe()

        process.executableURL = executableURL
        process.arguments = arguments
        process.currentDirectoryURL = workingDirectory
        process.environment = environment
        process.standardInput = FileHandle.nullDevice
        process.standardOutput = stdoutPipe
        process.standardError = stderrPipe

        let coordinator = ProcessLifecycleCoordinator(process: process, controlQueue: controlQueue)
        let stdoutCollector = CappedByteCollector(maxBytes: maxOutputBytes)
        let stderrCollector = CappedByteCollector(maxBytes: maxOutputBytes)

        process.terminationHandler = { finishedProcess in
            coordinator.handleTermination(exitCode: finishedProcess.terminationStatus)
        }

        do {
            try process.run()
        } catch {
            throw CodeSnippetVerifierError.launchFailed(
                executable: executableURL.path,
                detail: error.localizedDescription
            )
        }

        coordinator.recordLaunchedPID(process.processIdentifier)

        let pipeGroup = DispatchGroup()
        let stdoutHandle = PipeReadHandle(stdoutPipe.fileHandleForReading)
        let stderrHandle = PipeReadHandle(stderrPipe.fileHandleForReading)

        drainPipe(stdoutHandle, into: stdoutCollector, group: pipeGroup)
        drainPipe(stderrHandle, into: stderrCollector, group: pipeGroup)

        let timer = DispatchSource.makeTimerSource(queue: controlQueue)
        let timeoutNanos = max(1_000_000, Int64(timeoutSeconds * 1_000_000_000))
        timer.schedule(deadline: .now() + .nanoseconds(Int(timeoutNanos)))
        timer.setEventHandler {
            coordinator.triggerTimeout()
        }
        timer.resume()

        let exitCode = await withTaskCancellationHandler {
            await coordinator.waitForExit()
        } onCancel: {
            coordinator.triggerCancellation()
        }

        timer.cancel()

        let flags = coordinator.snapshotFlags()
        let drainGraceMs = (flags.timedOut || flags.cancelled) ? 250 : 2_000
        await waitForPipeDrain(
            group: pipeGroup,
            handles: [stdoutHandle, stderrHandle],
            graceMilliseconds: drainGraceMs
        )

        if flags.cancelled && !flags.timedOut {
            throw CancellationError()
        }

        let (stdout, stdoutTruncated) = stdoutCollector.snapshot()
        let (stderr, stderrTruncated) = stderrCollector.snapshot()

        return ProcessOutcome(
            exitCode: exitCode,
            timedOut: flags.timedOut,
            stdout: stdout,
            stderr: stderr,
            stdoutTruncated: stdoutTruncated,
            stderrTruncated: stderrTruncated
        )
    }

    private static func drainPipe(
        _ handle: PipeReadHandle,
        into collector: CappedByteCollector,
        group: DispatchGroup
    ) {
        group.enter()
        pipeReaderQueue.async {
            defer {
                handle.closeOnce()
                group.leave()
            }
            while let chunk = handle.readChunk(), !chunk.isEmpty {
                collector.append(chunk)
            }
        }
    }

    private static func waitForPipeDrain(
        group: DispatchGroup,
        handles: [PipeReadHandle],
        graceMilliseconds: Int
    ) async {
        await withCheckedContinuation { (continuation: CheckedContinuation<Void, Never>) in
            let resumed = Mutex(false)
            let resumeOnce: @Sendable () -> Void = {
                let shouldResume = resumed.withLock { alreadyResumed -> Bool in
                    guard !alreadyResumed else { return false }
                    alreadyResumed = true
                    return true
                }
                if shouldResume {
                    continuation.resume()
                }
            }

            group.notify(queue: controlQueue) {
                resumeOnce()
            }

            controlQueue.asyncAfter(deadline: .now() + .milliseconds(graceMilliseconds)) {
                let alreadyDone = resumed.withLock { $0 }
                if !alreadyDone {
                    for handle in handles {
                        handle.closeOnce()
                    }
                    resumeOnce()
                }
            }
        }
    }
}
