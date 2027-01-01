import EndymionInference
import Foundation
import MLXLMCommon
import Testing

@Suite("ModelConfigurationResolver")
struct ModelConfigurationResolverTests {
    @Test("Resolves Hugging Face repo identifiers to ModelConfiguration.Identifier.id")
    func resolvesHuggingFaceRepoID() throws {
        let config = try ModelConfigurationResolver.resolve("mlx-community/Qwen3.5-9B-MLX-4bit")
        guard case .id(let resolvedID, _) = config.id else {
            Issue.record("Expected .id configuration, got \(config.id)")
            return
        }
        #expect(resolvedID == "mlx-community/Qwen3.5-9B-MLX-4bit")
    }

    @Test("Resolves existing local checkpoint directories and file URLs to .directory")
    func resolvesLocalDirectoryAndFileURL() throws {
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("endymion-model-resolver-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let fromPath = try ModelConfigurationResolver.resolve(tempDir.path)
        guard case .directory(let resolvedPathURL) = fromPath.id else {
            Issue.record("Expected .directory for local path, got \(fromPath.id)")
            return
        }
        #expect(resolvedPathURL.standardizedFileURL == tempDir.standardizedFileURL)

        let fromFileURL = try ModelConfigurationResolver.resolve(tempDir.absoluteString)
        guard case .directory(let resolvedFileURL) = fromFileURL.id else {
            Issue.record("Expected .directory for file:// URL, got \(fromFileURL.id)")
            return
        }
        #expect(resolvedFileURL.standardizedFileURL == tempDir.standardizedFileURL)
    }

    @Test("Fails fast on empty reference or missing local-looking path instead of hitting Hub")
    func rejectsEmptyAndMissingLocalPaths() throws {
        #expect(throws: ModelConfigurationError.emptyModelReference) {
            _ = try ModelConfigurationResolver.resolve("   ")
        }

        let missingAbs = "/tmp/endymion-definitely-missing-\(UUID().uuidString)"
        #expect(throws: ModelConfigurationError.localModelDirectoryNotFound(missingAbs)) {
            _ = try ModelConfigurationResolver.resolve(missingAbs)
        }

        #expect(throws: ModelConfigurationError.localModelDirectoryNotFound("./does-not-exist-model")) {
            _ = try ModelConfigurationResolver.resolve("./does-not-exist-model")
        }

        let missingFileURL = "file:///tmp/endymion-missing-\(UUID().uuidString)"
        #expect(throws: ModelConfigurationError.localModelDirectoryNotFound(missingFileURL)) {
            _ = try ModelConfigurationResolver.resolve(missingFileURL)
        }
    }
}
