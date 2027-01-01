import Darwin
import Foundation

/// Result of compiling (for Swift/C) and executing a code snippet in a Seatbelt-sandboxed local workspace.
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
/// Each invocation runs inside a fresh `0o700` temporary directory (always removed in `defer`,
/// even if the snippet marks workspace files read-only), wrapped in a macOS Seatbelt profile
/// via `/usr/bin/sandbox-exec` that blocks all network access, all writes outside the scratch
/// workspace, and all reads inside the real user home directory outside the scratch workspace.
/// Processes spawn in their own process group via `posix_spawn(POSIX_SPAWN_SETPGROUP)` so
/// timeouts and cancellations cleanly terminate any forked grandchildren.
public struct CodeSnippetVerifier: Sendable {
    public static let defaultCompileTimeoutSeconds: TimeInterval = 15.0
    public static let defaultRunTimeoutSeconds: TimeInterval = 3.0
    public static let minTimeoutSeconds: TimeInterval = 0.05
    public static let maxTimeoutSeconds: TimeInterval = 3600.0
    public static let defaultMaxOutputBytes: Int = 32 * 1024

    public let compileTimeoutSeconds: TimeInterval
    public let runTimeoutSeconds: TimeInterval
    public let maxOutputBytes: Int
    public let temporaryDirectoryBase: URL

    private static let sandboxExecPath = "/usr/bin/sandbox-exec"

    public init(
        compileTimeoutSeconds: TimeInterval = CodeSnippetVerifier.defaultCompileTimeoutSeconds,
        runTimeoutSeconds: TimeInterval = CodeSnippetVerifier.defaultRunTimeoutSeconds,
        maxOutputBytes: Int = CodeSnippetVerifier.defaultMaxOutputBytes,
        temporaryDirectoryBase: URL = FileManager.default.temporaryDirectory
    ) {
        self.compileTimeoutSeconds = Self.clampTimeout(
            compileTimeoutSeconds,
            fallback: Self.defaultCompileTimeoutSeconds
        )
        self.runTimeoutSeconds = Self.clampTimeout(
            runTimeoutSeconds,
            fallback: Self.defaultRunTimeoutSeconds
        )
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

    /// Compiles (if applicable) and runs `code` inside a Seatbelt-sandboxed ephemeral workspace.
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

        guard FileManager.default.isExecutableFile(atPath: Self.sandboxExecPath) else {
            throw CodeSnippetVerifierError.executableNotFound(Self.sandboxExecPath)
        }

        let startInstant = ContinuousClock.now
        let rawWorkDir = temporaryDirectoryBase.appendingPathComponent(
            "endymion-verify-\(UUID().uuidString)",
            isDirectory: true
        )
        try FileManager.default.createDirectory(
            at: rawWorkDir,
            withIntermediateDirectories: true,
            attributes: [.posixPermissions: 0o700]
        )
        let workDir = Self.canonicalRealPath(for: rawWorkDir)
        _ = Darwin.chmod(workDir.path, 0o700)
        defer { Self.removeWorkspaceDirectory(at: workDir) }

        let realHomePath = Self.canonicalRealPath(
            for: URL(fileURLWithPath: NSHomeDirectory(), isDirectory: true)
        ).path
        let seatbeltProfile = Self.makeSeatbeltProfile(
            workDirPath: workDir.path,
            realHomePath: realHomePath
        )

        let toolchain = await ToolchainCache.shared.resolve()
        let baseEnv: [String: String] = [
            "PATH": "/usr/bin:/bin:/usr/sbin:/sbin",
            "HOME": workDir.path,
            "TMPDIR": workDir.path,
            "LANG": "en_US.UTF-8"
        ]
        var compileEnv = baseEnv
        if let sdkRoot = toolchain.sdkRoot {
            compileEnv["SDKROOT"] = sdkRoot
        }

        switch language {
        case .swift:
            return try await verifyCompiled(
                language: .swift,
                compilerPath: toolchain.swiftcPath,
                sourceFilename: "main.swift",
                code: code,
                expectedOutput: expectedOutput,
                workDir: workDir,
                compileEnvironment: compileEnv,
                runEnvironment: baseEnv,
                seatbeltProfile: seatbeltProfile,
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
                compilerPath: toolchain.clangPath,
                sourceFilename: "main.c",
                code: code,
                expectedOutput: expectedOutput,
                workDir: workDir,
                compileEnvironment: compileEnv,
                runEnvironment: baseEnv,
                seatbeltProfile: seatbeltProfile,
                startInstant: startInstant
            ) { sourceURL, binaryURL in
                [
                    "-std=c17",
                    sourceURL.path,
                    "-o", binaryURL.path
                ]
            }

        case .python:
            let pythonPath = toolchain.python3Path
            guard FileManager.default.isExecutableFile(atPath: pythonPath) else {
                throw CodeSnippetVerifierError.executableNotFound(pythonPath)
            }

            let sourceURL = workDir.appendingPathComponent("main.py")
            try Data(code.utf8).write(to: sourceURL, options: .atomic)

            let runOutcome = try await runSandboxed(
                executablePath: pythonPath,
                arguments: ["-I", "-B", sourceURL.path],
                seatbeltProfile: seatbeltProfile,
                workingDirectory: workDir,
                environment: baseEnv,
                timeoutSeconds: runTimeoutSeconds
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
        compileEnvironment: [String: String],
        runEnvironment: [String: String],
        seatbeltProfile: String,
        startInstant: ContinuousClock.Instant,
        compilerArguments: (URL, URL) -> [String]
    ) async throws -> CodeVerificationResult {
        guard FileManager.default.isExecutableFile(atPath: compilerPath) else {
            throw CodeSnippetVerifierError.executableNotFound(compilerPath)
        }

        let sourceURL = workDir.appendingPathComponent(sourceFilename)
        let binaryURL = workDir.appendingPathComponent("snippet")
        try Data(code.utf8).write(to: sourceURL, options: .atomic)

        let compileOutcome = try await runSandboxed(
            executablePath: compilerPath,
            arguments: compilerArguments(sourceURL, binaryURL),
            seatbeltProfile: seatbeltProfile,
            workingDirectory: workDir,
            environment: compileEnvironment,
            timeoutSeconds: compileTimeoutSeconds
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

        let runOutcome = try await runSandboxed(
            executablePath: binaryURL.path,
            arguments: [],
            seatbeltProfile: seatbeltProfile,
            workingDirectory: workDir,
            environment: runEnvironment,
            timeoutSeconds: runTimeoutSeconds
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

    private func runSandboxed(
        executablePath: String,
        arguments: [String],
        seatbeltProfile: String,
        workingDirectory: URL,
        environment: [String: String],
        timeoutSeconds: TimeInterval
    ) async throws -> ProcessOutcome {
        try await PosixProcessRunner.run(
            executablePath: Self.sandboxExecPath,
            arguments: ["-p", seatbeltProfile, executablePath] + arguments,
            workingDirectory: workingDirectory,
            environment: environment,
            timeoutSeconds: timeoutSeconds,
            maxOutputBytes: maxOutputBytes
        )
    }

    private func elapsedSeconds(since start: ContinuousClock.Instant) -> Double {
        let duration = ContinuousClock.now - start
        let components = duration.components
        return Double(components.seconds) + Double(components.attoseconds) / 1e18
    }

    private static func clampTimeout(_ value: TimeInterval, fallback: TimeInterval) -> TimeInterval {
        guard !value.isNaN else { return fallback }
        if value.isInfinite {
            return value > 0 ? maxTimeoutSeconds : minTimeoutSeconds
        }
        return min(max(value, minTimeoutSeconds), maxTimeoutSeconds)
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

    /// Builds a Seatbelt profile denying all networking, external writes, and real-home reads
    /// while permitting reads/writes within `workDirPath`.
    private static func makeSeatbeltProfile(workDirPath: String, realHomePath: String) -> String {
        let escapedWorkDir = escapeSeatbeltString(workDirPath)
        let escapedRealHome = escapeSeatbeltString(realHomePath)
        return """
        (version 1)
        (allow default)
        (deny network*)
        (deny file-write*)
        (allow file-write* (subpath "\(escapedWorkDir)"))
        (allow file-write-data
            (literal "/dev/null")
            (literal "/dev/zero")
            (literal "/dev/dtracehelper"))
        (deny file-read* (subpath "\(escapedRealHome)"))
        (allow file-read* (subpath "\(escapedWorkDir)"))
        """
    }

    private static func escapeSeatbeltString(_ path: String) -> String {
        path
            .replacingOccurrences(of: "\\", with: "\\\\")
            .replacingOccurrences(of: "\"", with: "\\\"")
    }

    /// Resolves `/var` -> `/private/var` via POSIX `realpath` so `HOME`, `TMPDIR`,
    /// Seatbelt paths, and `chdir` match `getcwd()` inside child processes.
    private static func canonicalRealPath(for url: URL) -> URL {
        guard let cPath = Darwin.realpath(url.path, nil) else {
            return url.resolvingSymlinksInPath()
        }
        defer { free(cPath) }
        return URL(fileURLWithPath: String(cString: cPath), isDirectory: true)
    }

    /// Removes `workDir`, recursively restoring owner permissions if a snippet
    /// marked files or subdirectories read-only (e.g., `chmod 0o500`).
    private static func removeWorkspaceDirectory(at url: URL) {
        let fm = FileManager.default
        do {
            try fm.removeItem(at: url)
        } catch {
            restoreWritablePermissionsRecursively(at: url)
            try? fm.removeItem(at: url)
        }
    }

    private static func restoreWritablePermissionsRecursively(at directoryURL: URL) {
        var dirStat = stat()
        guard Darwin.lstat(directoryURL.path, &dirStat) == 0 else { return }
        guard (dirStat.st_mode & S_IFMT) == S_IFDIR else { return }

        _ = Darwin.chmod(directoryURL.path, 0o700)

        guard let children = try? FileManager.default.contentsOfDirectory(
            at: directoryURL,
            includingPropertiesForKeys: nil,
            options: []
        ) else {
            return
        }

        for child in children {
            var childStat = stat()
            guard Darwin.lstat(child.path, &childStat) == 0 else { continue }
            let fileType = childStat.st_mode & S_IFMT
            if fileType == S_IFLNK {
                // Never follow or chmod symlinks.
                continue
            } else if fileType == S_IFDIR {
                restoreWritablePermissionsRecursively(at: child)
            } else {
                _ = Darwin.chmod(child.path, 0o600)
            }
        }
    }
}

// MARK: - Cached Host Toolchain Resolution

/// Resolves real Xcode toolchain binaries once asynchronously via `/usr/bin/xcrun` so sandboxed
/// runs bypass `/usr/bin/*` xcrun shims (eliminating per-run `xcrun_db` writes and ~1.3s shim
/// overhead without ever blocking Swift's cooperative thread pool).
private struct ToolchainPaths: Sendable {
    let swiftcPath: String
    let clangPath: String
    let python3Path: String
    let sdkRoot: String?
}

private actor ToolchainCache {
    static let shared = ToolchainCache()

    private var cached: ToolchainPaths?
    private var inFlight: Task<ToolchainPaths, Never>?

    func resolve() async -> ToolchainPaths {
        if let cached {
            return cached
        }
        if let inFlight {
            return await inFlight.value
        }
        let task = Task<ToolchainPaths, Never> {
            async let swiftc = Self.xcrunQuery(["--find", "swiftc"])
            async let clang = Self.xcrunQuery(["--find", "clang"])
            async let python3 = Self.xcrunQuery(["--find", "python3"])
            async let sdkRoot = Self.xcrunQuery(["--show-sdk-path"])
            return ToolchainPaths(
                swiftcPath: await swiftc ?? "/usr/bin/swiftc",
                clangPath: await clang ?? "/usr/bin/clang",
                python3Path: await python3 ?? "/usr/bin/python3",
                sdkRoot: await sdkRoot
            )
        }
        self.inFlight = task
        let resolved = await task.value
        self.cached = resolved
        self.inFlight = nil
        return resolved
    }

    private static func xcrunQuery(_ arguments: [String]) async -> String? {
        let xcrunPath = "/usr/bin/xcrun"
        guard FileManager.default.isExecutableFile(atPath: xcrunPath) else { return nil }

        let env = ProcessInfo.processInfo.environment
        let cwd = FileManager.default.temporaryDirectory
        guard let outcome = try? await PosixProcessRunner.run(
            executablePath: xcrunPath,
            arguments: arguments,
            workingDirectory: cwd,
            environment: env,
            timeoutSeconds: 5.0,
            maxOutputBytes: 4_096
        ), !outcome.timedOut, outcome.exitCode == 0 else {
            return nil
        }
        let trimmed = outcome.stdout.trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.isEmpty ? nil : trimmed
    }
}

// MARK: - POSIX Process-Group Runner on a Single Serial Queue

private struct ProcessOutcome: Sendable {
    let exitCode: Int32
    let timedOut: Bool
    let stdout: String
    let stderr: String
    let stdoutTruncated: Bool
    let stderrTruncated: Bool
}

/// Manages a single `posix_spawn`-launched process group entirely on one serial `DispatchQueue`.
///
/// `@unchecked Sendable` is safe because all mutable state, `DispatchSource` callbacks,
/// non-blocking pipe `read`/`close` calls, and `waitpid` reaping execute exclusively on `queue`.
private final class PosixProcessSession: @unchecked Sendable {
    private let pid: pid_t
    private let stdoutFD: Int32
    private let stderrFD: Int32
    private let timeoutSeconds: TimeInterval
    private let maxOutputBytes: Int
    private let queue: DispatchQueue

    private var stdoutData = Data()
    private var stderrData = Data()
    private var stdoutTruncated = false
    private var stderrTruncated = false
    private var stdoutClosed = false
    private var stderrClosed = false

    private var processExited = false
    private var exitCode: Int32 = -1
    private var timedOut = false
    private var cancelled = false
    private var terminationRequested = false
    private var completed = false

    private var continuation: CheckedContinuation<ProcessOutcome, Error>?
    private var stdoutSource: DispatchSourceRead?
    private var stderrSource: DispatchSourceRead?
    private var processSource: DispatchSourceProcess?
    private var timeoutWorkItem: DispatchWorkItem?
    private var killEscalationWorkItem: DispatchWorkItem?
    private var postExitDrainWorkItem: DispatchWorkItem?

    init(
        pid: pid_t,
        stdoutFD: Int32,
        stderrFD: Int32,
        timeoutSeconds: TimeInterval,
        maxOutputBytes: Int
    ) {
        self.pid = pid
        self.stdoutFD = stdoutFD
        self.stderrFD = stderrFD
        self.timeoutSeconds = timeoutSeconds
        self.maxOutputBytes = maxOutputBytes
        self.queue = DispatchQueue(
            label: "dev.endymion.tools.posix-process.\(pid)",
            qos: .userInitiated
        )
    }

    /// Arms all `DispatchSource`s and timeout timers on the serial queue immediately after spawn.
    func arm() {
        queue.async {
            self.setupOnQueue()
        }
    }

    /// Attaches the awaiting Swift continuation (resolving immediately if the session already finished).
    func attach(continuation: CheckedContinuation<ProcessOutcome, Error>) {
        queue.async {
            self.continuation = continuation
            self.tryFinishOnQueue()
        }
    }

    /// Requests process-group termination due to Swift `Task` cancellation.
    func requestCancellation() {
        queue.async {
            guard !self.completed else { return }
            self.cancelled = true
            self.requestProcessGroupTerminationOnQueue()
        }
    }

    private func setupOnQueue() {
        // Non-blocking stdout read source — fd closed solely in setCancelHandler on this serial queue.
        let outFD = stdoutFD
        let outSource = DispatchSource.makeReadSource(fileDescriptor: outFD, queue: queue)
        outSource.setEventHandler { [weak self] in
            self?.drainPipeOnQueue(isStdout: true)
        }
        outSource.setCancelHandler { [weak self] in
            _ = Darwin.close(outFD)
            guard let self else { return }
            self.stdoutClosed = true
            self.stdoutSource = nil
            self.tryFinishOnQueue()
        }
        self.stdoutSource = outSource
        outSource.resume()

        // Non-blocking stderr read source — fd closed solely in setCancelHandler on this serial queue.
        let errFD = stderrFD
        let errSource = DispatchSource.makeReadSource(fileDescriptor: errFD, queue: queue)
        errSource.setEventHandler { [weak self] in
            self?.drainPipeOnQueue(isStdout: false)
        }
        errSource.setCancelHandler { [weak self] in
            _ = Darwin.close(errFD)
            guard let self else { return }
            self.stderrClosed = true
            self.stderrSource = nil
            self.tryFinishOnQueue()
        }
        self.stderrSource = errSource
        errSource.resume()

        // Process-exit source — kills any surviving grandchildren in `-pid` before reaping `pid`.
        let procSource = DispatchSource.makeProcessSource(
            identifier: pid,
            eventMask: .exit,
            queue: queue
        )
        procSource.setEventHandler { [weak self] in
            self?.handleProcessExitEventOnQueue()
        }
        procSource.setCancelHandler { [weak self] in
            self?.processSource = nil
        }
        self.processSource = procSource
        procSource.resume()

        // Schedule strict non-blocking timeout on the same serial queue.
        let timeoutItem = DispatchWorkItem { [weak self] in
            guard let self, !self.processExited, !self.completed else { return }
            self.timedOut = true
            self.requestProcessGroupTerminationOnQueue()
        }
        self.timeoutWorkItem = timeoutItem
        let timeoutNanos = Int(timeoutSeconds * 1_000_000_000.0)
        queue.asyncAfter(deadline: .now() + .nanoseconds(timeoutNanos), execute: timeoutItem)

        // Handle the race where an ultra-short process already exited before procSource armed.
        reapIfAlreadyExitedOnQueue()
    }

    private func drainPipeOnQueue(isStdout: Bool) {
        let fd = isStdout ? stdoutFD : stderrFD
        let source = isStdout ? stdoutSource : stderrSource
        guard let source else { return }

        var buffer = [UInt8](repeating: 0, count: 4096)
        while true {
            let bytesRead = Darwin.read(fd, &buffer, buffer.count)
            if bytesRead > 0 {
                appendBytesOnQueue(buffer, count: bytesRead, isStdout: isStdout)
            } else if bytesRead == 0 {
                // Clean EOF.
                source.cancel()
                return
            } else {
                let err = errno
                if err == EINTR {
                    continue
                }
                if err == EAGAIN || err == EWOULDBLOCK {
                    return
                }
                source.cancel()
                return
            }
        }
    }

    private func appendBytesOnQueue(_ buffer: [UInt8], count: Int, isStdout: Bool) {
        if isStdout {
            let remaining = maxOutputBytes - stdoutData.count
            if remaining <= 0 {
                stdoutTruncated = true
            } else if count <= remaining {
                stdoutData.append(contentsOf: buffer[0..<count])
            } else {
                stdoutData.append(contentsOf: buffer[0..<remaining])
                stdoutTruncated = true
            }
        } else {
            let remaining = maxOutputBytes - stderrData.count
            if remaining <= 0 {
                stderrTruncated = true
            } else if count <= remaining {
                stderrData.append(contentsOf: buffer[0..<count])
            } else {
                stderrData.append(contentsOf: buffer[0..<remaining])
                stderrTruncated = true
            }
        }
    }

    private func handleProcessExitEventOnQueue() {
        guard !processExited else { return }
        // `NOTE_EXIT` has fired so `pid` is already exiting and `pgid == pid` cannot be reused
        // until reaped. Terminate any surviving forked grandchildren in the process group first,
        // then reap `pid` with blocking `waitpid(..., 0)` (safe because `NOTE_EXIT` already fired
        // and avoids the XNU window between `NOTE_EXIT` delivery and `WNOHANG` zombie visibility).
        _ = Darwin.kill(-pid, SIGKILL)
        reapProcessOnQueue(blocking: true)
    }

    private func reapIfAlreadyExitedOnQueue() {
        reapProcessOnQueue(blocking: false)
    }

    private func reapProcessOnQueue(blocking: Bool) {
        guard !processExited else { return }

        var status: Int32 = 0
        var reaped: pid_t = 0
        let options: Int32 = blocking ? 0 : WNOHANG
        repeat {
            reaped = Darwin.waitpid(pid, &status, options)
        } while reaped < 0 && errno == EINTR

        guard reaped == pid || (reaped < 0 && errno == ECHILD) else {
            return
        }

        processExited = true
        exitCode = reaped == pid ? Self.decodeWaitStatus(status) : -1

        timeoutWorkItem?.cancel()
        timeoutWorkItem = nil
        killEscalationWorkItem?.cancel()
        killEscalationWorkItem = nil
        processSource?.cancel()

        // Safety fallback in case a grandchild detached its session/pgid and kept a pipe fd open.
        let graceMs = (timedOut || cancelled) ? 250 : 1_500
        let drainFallback = DispatchWorkItem { [weak self] in
            guard let self, !self.completed else { return }
            self.stdoutSource?.cancel()
            self.stderrSource?.cancel()
        }
        self.postExitDrainWorkItem = drainFallback
        queue.asyncAfter(deadline: .now() + .milliseconds(graceMs), execute: drainFallback)

        tryFinishOnQueue()
    }

    private func requestProcessGroupTerminationOnQueue() {
        guard !terminationRequested, !processExited else { return }
        terminationRequested = true

        // Signal the entire process group (-pid) so compilers and forked grandchildren terminate.
        _ = Darwin.kill(-pid, SIGTERM)

        let escalation = DispatchWorkItem { [weak self] in
            guard let self, !self.processExited else { return }
            _ = Darwin.kill(-self.pid, SIGKILL)
        }
        self.killEscalationWorkItem = escalation
        queue.asyncAfter(deadline: .now() + .milliseconds(75), execute: escalation)
    }

    private func tryFinishOnQueue() {
        guard !completed, processExited, stdoutClosed, stderrClosed, let continuation else {
            return
        }
        completed = true
        self.continuation = nil

        timeoutWorkItem?.cancel()
        timeoutWorkItem = nil
        killEscalationWorkItem?.cancel()
        killEscalationWorkItem = nil
        postExitDrainWorkItem?.cancel()
        postExitDrainWorkItem = nil

        if cancelled && !timedOut {
            continuation.resume(throwing: CancellationError())
            return
        }

        let outcome = ProcessOutcome(
            exitCode: exitCode,
            timedOut: timedOut,
            stdout: String(decoding: stdoutData, as: UTF8.self),
            stderr: String(decoding: stderrData, as: UTF8.self),
            stdoutTruncated: stdoutTruncated,
            stderrTruncated: stderrTruncated
        )
        continuation.resume(returning: outcome)
    }

    /// Decodes POSIX `waitpid` status into normal exit code or `128 + signal`.
    private static func decodeWaitStatus(_ status: Int32) -> Int32 {
        let signal = status & 0x7F
        if signal == 0 {
            return (status >> 8) & 0xFF
        }
        if signal != 0x7F {
            return 128 + signal
        }
        return -1
    }
}

private enum PosixProcessRunner {
    static func run(
        executablePath: String,
        arguments: [String],
        workingDirectory: URL,
        environment: [String: String],
        timeoutSeconds: TimeInterval,
        maxOutputBytes: Int
    ) async throws -> ProcessOutcome {
        try Task.checkCancellation()

        var stdoutFDs: [Int32] = [-1, -1]
        guard Darwin.pipe(&stdoutFDs) == 0 else {
            throw CodeSnippetVerifierError.launchFailed(
                executable: executablePath,
                detail: "pipe(stdout) failed: \(String(cString: strerror(errno)))"
            )
        }
        configurePipeFDs(readFD: stdoutFDs[0], writeFD: stdoutFDs[1])

        var stderrFDs: [Int32] = [-1, -1]
        guard Darwin.pipe(&stderrFDs) == 0 else {
            let err = errno
            _ = Darwin.close(stdoutFDs[0])
            _ = Darwin.close(stdoutFDs[1])
            throw CodeSnippetVerifierError.launchFailed(
                executable: executablePath,
                detail: "pipe(stderr) failed: \(String(cString: strerror(err)))"
            )
        }
        configurePipeFDs(readFD: stderrFDs[0], writeFD: stderrFDs[1])

        var fileActions: posix_spawn_file_actions_t?
        posix_spawn_file_actions_init(&fileActions)
        defer { posix_spawn_file_actions_destroy(&fileActions) }

        if #available(macOS 26.0, *) {
            posix_spawn_file_actions_addchdir(&fileActions, workingDirectory.path)
        } else {
            posix_spawn_file_actions_addchdir_np(&fileActions, workingDirectory.path)
        }
        posix_spawn_file_actions_addopen(&fileActions, STDIN_FILENO, "/dev/null", O_RDONLY, 0)
        posix_spawn_file_actions_adddup2(&fileActions, stdoutFDs[1], STDOUT_FILENO)
        posix_spawn_file_actions_adddup2(&fileActions, stderrFDs[1], STDERR_FILENO)

        var spawnAttr: posix_spawnattr_t?
        posix_spawnattr_init(&spawnAttr)
        defer { posix_spawnattr_destroy(&spawnAttr) }

        let flags = Int16(POSIX_SPAWN_SETPGROUP | POSIX_SPAWN_CLOEXEC_DEFAULT)
        posix_spawnattr_setflags(&spawnAttr, flags)
        posix_spawnattr_setpgroup(&spawnAttr, 0)

        var argv: [UnsafeMutablePointer<CChar>?] = ([executablePath] + arguments).map { strdup($0) }
        argv.append(nil)
        defer {
            for ptr in argv where ptr != nil {
                free(ptr)
            }
        }

        var envp: [UnsafeMutablePointer<CChar>?] = environment.map { strdup("\($0.key)=\($0.value)") }
        envp.append(nil)
        defer {
            for ptr in envp where ptr != nil {
                free(ptr)
            }
        }

        var childPID: pid_t = 0
        let spawnResult = Darwin.posix_spawn(
            &childPID,
            executablePath,
            &fileActions,
            &spawnAttr,
            &argv,
            &envp
        )

        // Parent immediately closes pipe write ends regardless of spawn outcome.
        _ = Darwin.close(stdoutFDs[1])
        _ = Darwin.close(stderrFDs[1])

        guard spawnResult == 0 else {
            _ = Darwin.close(stdoutFDs[0])
            _ = Darwin.close(stderrFDs[0])
            throw CodeSnippetVerifierError.launchFailed(
                executable: executablePath,
                detail: String(cString: strerror(spawnResult))
            )
        }

        let session = PosixProcessSession(
            pid: childPID,
            stdoutFD: stdoutFDs[0],
            stderrFD: stderrFDs[0],
            timeoutSeconds: timeoutSeconds,
            maxOutputBytes: maxOutputBytes
        )
        session.arm()

        return try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { continuation in
                session.attach(continuation: continuation)
            }
        } onCancel: {
            session.requestCancellation()
        }
    }

    private static func configurePipeFDs(readFD: Int32, writeFD: Int32) {
        // Prevent parallel posix_spawn invocations from inheriting each other's pipe descriptors.
        _ = Darwin.fcntl(readFD, F_SETFD, FD_CLOEXEC)
        _ = Darwin.fcntl(writeFD, F_SETFD, FD_CLOEXEC)

        // Make parent read descriptor non-blocking for DispatchSourceRead draining.
        let currentFlags = Darwin.fcntl(readFD, F_GETFL, 0)
        if currentFlags >= 0 {
            _ = Darwin.fcntl(readFD, F_SETFL, currentFlags | O_NONBLOCK)
        }
    }
}
