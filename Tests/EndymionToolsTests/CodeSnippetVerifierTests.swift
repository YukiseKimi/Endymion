import Foundation
import Testing
@testable import EndymionTools

@Suite("Sandboxed CodeSnippetVerifier", .timeLimit(.minutes(1)))
struct CodeSnippetVerifierTests {
    private func makeIsolatedScratchRoot() throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("endymion-verifier-suite-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    @Test("Valid Swift snippet compiles, runs, matches expectedOutput, and cleans up temp workspace")
    func validSwiftSnippet() async throws {
        let scratchRoot = try makeIsolatedScratchRoot()
        defer { try? FileManager.default.removeItem(at: scratchRoot) }

        let verifier = CodeSnippetVerifier(temporaryDirectoryBase: scratchRoot)
        let result = try await verifier.verify(
            language: .swift,
            code: """
            let values = [2, 4, 6]
            print(values.reduce(0, +))
            """,
            expectedOutput: "12"
        )

        #expect(result.language == .swift)
        #expect(result.succeeded)
        #expect(!result.timedOut)
        #expect(result.compileExitCode == 0)
        #expect(result.runExitCode == 0)
        #expect(result.expectedOutputMatched == true)
        #expect(result.stdout.trimmingCharacters(in: .whitespacesAndNewlines) == "12")
        #expect(result.durationSeconds > 0)

        let leftover = try FileManager.default.contentsOfDirectory(atPath: scratchRoot.path)
        #expect(leftover.isEmpty)
    }

    @Test("Valid C snippet compiles with clang, runs, and matches expectedOutput")
    func validCSnippet() async throws {
        let scratchRoot = try makeIsolatedScratchRoot()
        defer { try? FileManager.default.removeItem(at: scratchRoot) }

        let verifier = CodeSnippetVerifier(temporaryDirectoryBase: scratchRoot)
        let result = try await verifier.verify(
            language: .c,
            code: """
            #include <stdio.h>
            int main(void) {
                int x = 21 * 2;
                printf("answer=%d\\n", x);
                return 0;
            }
            """,
            expectedOutput: "answer=42"
        )

        #expect(result.language == .c)
        #expect(result.succeeded)
        #expect(!result.timedOut)
        #expect(result.compileExitCode == 0)
        #expect(result.runExitCode == 0)
        #expect(result.expectedOutputMatched == true)

        let leftover = try FileManager.default.contentsOfDirectory(atPath: scratchRoot.path)
        #expect(leftover.isEmpty)
    }

    @Test("Valid Python snippet runs in isolated mode (-I) and matches expectedOutput")
    func validPythonSnippet() async throws {
        let scratchRoot = try makeIsolatedScratchRoot()
        defer { try? FileManager.default.removeItem(at: scratchRoot) }

        let verifier = CodeSnippetVerifier(temporaryDirectoryBase: scratchRoot)
        let result = try await verifier.verify(
            language: .python,
            code: """
            import os, sys
            assert sys.flags.isolated == 1
            assert os.environ["HOME"] == os.getcwd()
            assert os.environ["TMPDIR"] == os.getcwd()
            assert "SSH_AUTH_SOCK" not in os.environ
            print("isolated-ok")
            """,
            expectedOutput: "isolated-ok"
        )

        #expect(result.language == .python)
        #expect(result.succeeded)
        #expect(!result.timedOut)
        #expect(result.compileExitCode == nil)
        #expect(result.runExitCode == 0)
        #expect(result.expectedOutputMatched == true)

        let leftover = try FileManager.default.contentsOfDirectory(atPath: scratchRoot.path)
        #expect(leftover.isEmpty)
    }

    @Test("Mismatched expectedOutput fails verification even when exit code is 0")
    func mismatchedExpectedOutputFails() async throws {
        let verifier = CodeSnippetVerifier()
        let result = try await verifier.verify(
            language: .python,
            code: "print('actual-value')",
            expectedOutput: "expected-value"
        )

        #expect(!result.succeeded)
        #expect(!result.timedOut)
        #expect(result.runExitCode == 0)
        #expect(result.expectedOutputMatched == false)
        #expect(result.stdout.trimmingCharacters(in: .whitespacesAndNewlines) == "actual-value")
    }

    @Test("Invalid Swift and C syntax report compile error with nil runExitCode")
    func invalidSyntaxReportsCompileError() async throws {
        let verifier = CodeSnippetVerifier()

        let swiftResult = try await verifier.verify(
            language: .swift,
            code: "let broken: Int = \"not an int\"",
            expectedOutput: "anything"
        )
        #expect(!swiftResult.succeeded)
        #expect(!swiftResult.timedOut)
        #expect(swiftResult.compileExitCode != nil && swiftResult.compileExitCode != 0)
        #expect(swiftResult.runExitCode == nil)
        #expect(swiftResult.expectedOutputMatched == false)
        #expect(!swiftResult.stderr.isEmpty)

        let cResult = try await verifier.verify(
            language: .c,
            code: "int main(void) { missing_symbol( ; }"
        )
        #expect(!cResult.succeeded)
        #expect(!cResult.timedOut)
        #expect(cResult.compileExitCode != nil && cResult.compileExitCode != 0)
        #expect(cResult.runExitCode == nil)
        #expect(cResult.expectedOutputMatched == nil)
        #expect(!cResult.stderr.isEmpty)
    }

    @Test("Python infinite loop times out cleanly within 0.5s budget and deletes its temp directory")
    func pythonInfiniteLoopTimesOutAndCleansUp() async throws {
        let scratchRoot = try makeIsolatedScratchRoot()
        defer { try? FileManager.default.removeItem(at: scratchRoot) }

        let verifier = CodeSnippetVerifier(
            runTimeoutSeconds: 0.5,
            temporaryDirectoryBase: scratchRoot
        )

        let result = try await verifier.verify(
            language: .python,
            code: "while True: pass"
        )

        #expect(!result.succeeded)
        #expect(result.timedOut)
        #expect(result.compileExitCode == nil)
        #expect(result.durationSeconds < 3.0)

        let leftover = try FileManager.default.contentsOfDirectory(atPath: scratchRoot.path)
        #expect(leftover.isEmpty)
    }

    @Test("Process ignoring SIGTERM is escalated to SIGKILL cleanly without hanging or leaking workspace")
    func sigtermIgnoringLoopEscalatesToSIGKILL() async throws {
        let scratchRoot = try makeIsolatedScratchRoot()
        defer { try? FileManager.default.removeItem(at: scratchRoot) }

        let verifier = CodeSnippetVerifier(
            runTimeoutSeconds: 0.35,
            temporaryDirectoryBase: scratchRoot
        )

        let result = try await verifier.verify(
            language: .python,
            code: """
            import signal, time
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            while True:
                time.sleep(0.05)
            """
        )

        #expect(!result.succeeded)
        #expect(result.timedOut)
        #expect(result.durationSeconds < 3.0)

        let leftover = try FileManager.default.contentsOfDirectory(atPath: scratchRoot.path)
        #expect(leftover.isEmpty)
    }

    @Test("Runaway stdout loop is capped at maxOutputBytes and never deadlocks or OOMs")
    func runawayStdoutIsCapped() async throws {
        let scratchRoot = try makeIsolatedScratchRoot()
        defer { try? FileManager.default.removeItem(at: scratchRoot) }

        let byteCap = 4_096
        let verifier = CodeSnippetVerifier(
            runTimeoutSeconds: 0.5,
            maxOutputBytes: byteCap,
            temporaryDirectoryBase: scratchRoot
        )

        let result = try await verifier.verify(
            language: .python,
            code: """
            import sys
            chunk = "X" * 2048 + "\\n"
            while True:
                sys.stdout.write(chunk)
                sys.stdout.flush()
            """,
            expectedOutput: "X"
        )

        #expect(!result.succeeded)
        #expect(result.timedOut)
        #expect(result.stdoutTruncated)
        #expect(result.stdout.utf8.count <= byteCap)
        #expect(result.expectedOutputMatched == false)

        let leftover = try FileManager.default.contentsOfDirectory(atPath: scratchRoot.path)
        #expect(leftover.isEmpty)
    }
}
