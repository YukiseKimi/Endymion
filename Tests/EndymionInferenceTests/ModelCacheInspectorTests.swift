import EndymionInference
import Foundation
import Synchronization
import Testing

@Suite("ModelCacheInspector & BenchmarkRunner", .timeLimit(.minutes(1)))
struct ModelCacheInspectorTests {
    private func makeTempDir(prefix: String) throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("\(prefix)-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    // MARK: - Local Directory Inspection

    @Test("Valid local checkpoint (single or complete sharded) returns .cached; weightless index-only dir is rejected")
    func localCheckpointCachedWithExactSize() throws {
        let tempRoot = try makeTempDir(prefix: "endymion-local-ckpt")
        defer { try? FileManager.default.removeItem(at: tempRoot) }

        let configData = Data(repeating: 0x41, count: 120)
        let weightData = Data(repeating: 0x42, count: 2_048)
        let nestedData = Data(repeating: 0x43, count: 300)

        try configData.write(to: tempRoot.appendingPathComponent("config.json"))
        try weightData.write(to: tempRoot.appendingPathComponent("model.safetensors"))
        let tokenizerDir = tempRoot.appendingPathComponent("tokenizer", isDirectory: true)
        try FileManager.default.createDirectory(at: tokenizerDir, withIntermediateDirectories: true)
        try nestedData.write(to: tokenizerDir.appendingPathComponent("vocab.json"))

        let inspector = ModelCacheInspector(hubCacheDirectory: tempRoot.appendingPathComponent("unused-hub"))
        let status = inspector.status(for: tempRoot.path)

        #expect(status == .cached(directory: tempRoot.standardizedFileURL, sizeBytes: 2_468))
        #expect(status.isCached == true)
        #expect(status.formattedSize == "2.5 KB")

        // Weightless index-only directory (no .safetensors files) MUST be rejected.
        let indexOnlyDir = try makeTempDir(prefix: "endymion-local-index-only")
        defer { try? FileManager.default.removeItem(at: indexOnlyDir) }
        try Data("{}".utf8).write(to: indexOnlyDir.appendingPathComponent("config.json"))
        try Data(#"{"weight_map":{"w":"model-00001-of-00002.safetensors"}}"#.utf8)
            .write(to: indexOnlyDir.appendingPathComponent("model.safetensors.index.json"))

        if case .invalidLocalPath = inspector.status(for: indexOnlyDir.path) {
            // Expected
        } else {
            Issue.record("Expected .invalidLocalPath for weightless index-only directory")
        }

        // Complete multi-shard directory with index + all referenced shards returns .cached with exact bytes.
        let completeShardedDir = try makeTempDir(prefix: "endymion-local-sharded-complete")
        defer { try? FileManager.default.removeItem(at: completeShardedDir) }
        let shardedCfg = Data("{}".utf8)
        let shardedIdx = Data(#"{"weight_map":{"a":"model-00001-of-00002.safetensors","b":"model-00002-of-00002.safetensors"}}"#.utf8)
        let shard1 = Data(repeating: 0x11, count: 512)
        let shard2 = Data(repeating: 0x22, count: 768)
        try shardedCfg.write(to: completeShardedDir.appendingPathComponent("config.json"))
        try shardedIdx.write(to: completeShardedDir.appendingPathComponent("model.safetensors.index.json"))
        try shard1.write(to: completeShardedDir.appendingPathComponent("model-00001-of-00002.safetensors"))
        try shard2.write(to: completeShardedDir.appendingPathComponent("model-00002-of-00002.safetensors"))

        let shardedStatus = inspector.status(for: completeShardedDir.path)
        let expectedBytes = Int64(shardedCfg.count + shardedIdx.count + shard1.count + shard2.count)
        #expect(shardedStatus == .cached(directory: completeShardedDir.standardizedFileURL, sizeBytes: expectedBytes))
    }

    @Test("Partial multi-shard checkpoints, missing numbered shards, and index path traversal are rejected")
    func shardedCheckpointRejectsPartialShardsAndPathTraversal() throws {
        let tempRoot = try makeTempDir(prefix: "endymion-sharded-security")
        defer { try? FileManager.default.removeItem(at: tempRoot) }

        let hubRoot = tempRoot.appendingPathComponent("hub", isDirectory: true)
        let inspector = ModelCacheInspector(hubCacheDirectory: hubRoot)

        // 1. Local directory with index listing 4 shards, only 1 shard present -> .invalidLocalPath
        let partialLocal = tempRoot.appendingPathComponent("partial-local", isDirectory: true)
        try FileManager.default.createDirectory(at: partialLocal, withIntermediateDirectories: true)
        let fourShardIndex = """
        {"weight_map":{
          "l1":"model-00001-of-00004.safetensors",
          "l2":"model-00002-of-00004.safetensors",
          "l3":"model-00003-of-00004.safetensors",
          "l4":"model-00004-of-00004.safetensors"
        }}
        """
        try Data("{}".utf8).write(to: partialLocal.appendingPathComponent("config.json"))
        try Data(fourShardIndex.utf8).write(to: partialLocal.appendingPathComponent("model.safetensors.index.json"))
        try Data(repeating: 0x01, count: 64).write(to: partialLocal.appendingPathComponent("model-00001-of-00004.safetensors"))

        if case .invalidLocalPath(let msg) = inspector.status(for: partialLocal.path) {
            #expect(msg.contains("model-00002-of-00004.safetensors"))
        } else {
            Issue.record("Expected .invalidLocalPath for partial 1-of-4 sharded local directory")
        }

        // 2. HF snapshot with index listing 4 shards, only 1 shard present -> .notCached
        let repoDir = hubRoot.appendingPathComponent("models--org--sharded-9b", isDirectory: true)
        let blobsDir = repoDir.appendingPathComponent("blobs", isDirectory: true)
        let snapDir = repoDir.appendingPathComponent("snapshots/rev_partial", isDirectory: true)
        for d in [blobsDir, snapDir] {
            try FileManager.default.createDirectory(at: d, withIntermediateDirectories: true)
        }
        try Data("{}".utf8).write(to: blobsDir.appendingPathComponent("b_cfg"))
        try Data(fourShardIndex.utf8).write(to: blobsDir.appendingPathComponent("b_idx"))
        try Data(repeating: 0x01, count: 64).write(to: blobsDir.appendingPathComponent("b_s1"))
        try FileManager.default.createSymbolicLink(atPath: snapDir.appendingPathComponent("config.json").path, withDestinationPath: "../../blobs/b_cfg")
        try FileManager.default.createSymbolicLink(atPath: snapDir.appendingPathComponent("model.safetensors.index.json").path, withDestinationPath: "../../blobs/b_idx")
        try FileManager.default.createSymbolicLink(atPath: snapDir.appendingPathComponent("model-00001-of-00004.safetensors").path, withDestinationPath: "../../blobs/b_s1")
        #expect(inspector.status(for: "org/sharded-9b") == .notCached)

        // 3. Numbered shard filename without index missing remaining shards -> rejected
        let noIndexPartial = tempRoot.appendingPathComponent("noindex-partial", isDirectory: true)
        try FileManager.default.createDirectory(at: noIndexPartial, withIntermediateDirectories: true)
        try Data("{}".utf8).write(to: noIndexPartial.appendingPathComponent("config.json"))
        try Data(repeating: 0x02, count: 64).write(to: noIndexPartial.appendingPathComponent("model-00001-of-00003.safetensors"))
        if case .invalidLocalPath(let msg) = inspector.status(for: noIndexPartial.path) {
            #expect(msg.contains("model-00002-of-00003.safetensors"))
        } else {
            Issue.record("Expected .invalidLocalPath for missing numbered shard without index")
        }

        // 4. Index `weight_map` path traversal (`../outside.safetensors`) MUST be rejected even if target exists
        let outsideFile = tempRoot.appendingPathComponent("outside.safetensors")
        try Data(repeating: 0xAA, count: 64).write(to: outsideFile)
        let traversalDir = tempRoot.appendingPathComponent("traversal-ckpt", isDirectory: true)
        try FileManager.default.createDirectory(at: traversalDir, withIntermediateDirectories: true)
        try Data("{}".utf8).write(to: traversalDir.appendingPathComponent("config.json"))
        try Data(repeating: 0xBB, count: 64).write(to: traversalDir.appendingPathComponent("model.safetensors"))
        try Data(#"{"weight_map":{"w":"../outside.safetensors"}}"#.utf8)
            .write(to: traversalDir.appendingPathComponent("model.safetensors.index.json"))

        if case .invalidLocalPath(let msg) = inspector.status(for: traversalDir.path) {
            #expect(msg.contains("unsafe shard path"))
        } else {
            Issue.record("Expected .invalidLocalPath for '../' shard path traversal")
        }

        // 5. Local symlinked shard resolving outside checkpoint directory MUST be rejected
        let symlinkEscapeDir = tempRoot.appendingPathComponent("symlink-escape-ckpt", isDirectory: true)
        try FileManager.default.createDirectory(at: symlinkEscapeDir, withIntermediateDirectories: true)
        try Data("{}".utf8).write(to: symlinkEscapeDir.appendingPathComponent("config.json"))
        try FileManager.default.createSymbolicLink(
            at: symlinkEscapeDir.appendingPathComponent("shard.safetensors"),
            withDestinationURL: outsideFile
        )
        try Data(#"{"weight_map":{"w":"shard.safetensors"}}"#.utf8)
            .write(to: symlinkEscapeDir.appendingPathComponent("model.safetensors.index.json"))

        if case .invalidLocalPath(let msg) = inspector.status(for: symlinkEscapeDir.path) {
            #expect(msg.contains("resolves outside"))
        } else {
            Issue.record("Expected .invalidLocalPath when local index shard symlink resolves outside checkpoint")
        }

        // 6. Empty `weight_map` and malformed index JSON rejected
        let emptyMapDir = tempRoot.appendingPathComponent("empty-map-ckpt", isDirectory: true)
        try FileManager.default.createDirectory(at: emptyMapDir, withIntermediateDirectories: true)
        try Data("{}".utf8).write(to: emptyMapDir.appendingPathComponent("config.json"))
        try Data(repeating: 0x01, count: 32).write(to: emptyMapDir.appendingPathComponent("model.safetensors"))
        try Data(#"{"weight_map":{}}"#.utf8).write(to: emptyMapDir.appendingPathComponent("model.safetensors.index.json"))
        if case .invalidLocalPath = inspector.status(for: emptyMapDir.path) {
            // Expected
        } else {
            Issue.record("Expected .invalidLocalPath for empty weight_map in safetensors index")
        }
    }

    @Test("Missing local paths and directories missing config.json or .safetensors return .invalidLocalPath")
    func localCheckpointRejectsMissingAndIncompletePaths() throws {
        let tempRoot = try makeTempDir(prefix: "endymion-invalid-ckpt")
        defer { try? FileManager.default.removeItem(at: tempRoot) }

        let inspector = ModelCacheInspector(hubCacheDirectory: tempRoot.appendingPathComponent("hub"))

        // Empty / whitespace
        if case .invalidLocalPath = inspector.status(for: "   ") {
            // Expected
        } else {
            Issue.record("Expected .invalidLocalPath for whitespace model reference")
        }

        // Missing absolute path
        let missingPath = "/tmp/endymion-definitely-missing-\(UUID().uuidString)"
        if case .invalidLocalPath(let msg) = inspector.status(for: missingPath) {
            #expect(msg.contains(missingPath))
        } else {
            Issue.record("Expected .invalidLocalPath for missing absolute path")
        }

        // Existing directory with config.json only (no weights)
        let missingWeightsDir = tempRoot.appendingPathComponent("no-weights", isDirectory: true)
        try FileManager.default.createDirectory(at: missingWeightsDir, withIntermediateDirectories: true)
        try Data("{}".utf8).write(to: missingWeightsDir.appendingPathComponent("config.json"))

        if case .invalidLocalPath(let msg) = inspector.status(for: missingWeightsDir.path) {
            #expect(msg.contains(".safetensors"))
        } else {
            Issue.record("Expected .invalidLocalPath when .safetensors is missing")
        }

        // Existing directory with weights only (no config.json)
        let missingConfigDir = tempRoot.appendingPathComponent("no-config", isDirectory: true)
        try FileManager.default.createDirectory(at: missingConfigDir, withIntermediateDirectories: true)
        try Data(repeating: 0x01, count: 64).write(to: missingConfigDir.appendingPathComponent("model.safetensors"))

        if case .invalidLocalPath(let msg) = inspector.status(for: missingConfigDir.path) {
            #expect(msg.contains("config.json"))
        } else {
            Issue.record("Expected .invalidLocalPath when config.json is missing")
        }
    }

    @Test("Symlink cycles and duplicate file symlinks terminate safely and deduplicate byte counts")
    func localCheckpointHandlesSymlinkCyclesAndDuplicateLinks() throws {
        let tempRoot = try makeTempDir(prefix: "endymion-symlink-cycle")
        defer { try? FileManager.default.removeItem(at: tempRoot) }

        let configURL = tempRoot.appendingPathComponent("config.json")
        let weightURL = tempRoot.appendingPathComponent("model.safetensors")
        try Data(repeating: 0x10, count: 100).write(to: configURL)
        try Data(repeating: 0x20, count: 1_000).write(to: weightURL)

        // Duplicate symlink pointing to the same weight inode
        let aliasURL = tempRoot.appendingPathComponent("alias.safetensors")
        try FileManager.default.createSymbolicLink(at: aliasURL, withDestinationURL: weightURL)

        // Directory symlink cycle: nested/loop -> ..
        let nestedDir = tempRoot.appendingPathComponent("nested", isDirectory: true)
        try FileManager.default.createDirectory(at: nestedDir, withIntermediateDirectories: true)
        try FileManager.default.createSymbolicLink(
            atPath: nestedDir.appendingPathComponent("loop").path,
            withDestinationPath: ".."
        )

        let inspector = ModelCacheInspector(hubCacheDirectory: tempRoot.appendingPathComponent("hub"))
        let status = inspector.status(for: tempRoot.path)

        #expect(status == .cached(directory: tempRoot.standardizedFileURL, sizeBytes: 1_100))
    }

    // MARK: - Hugging Face Hub Cache Inspection

    @Test("Inspects HF models--org--repo/snapshots/<rev> preferring refs/main and deduplicating symlinked blob sizes")
    func huggingFaceCachePrefersRefsMainAndDeduplicatesBlobs() throws {
        let hubRoot = try makeTempDir(prefix: "endymion-hf-hub")
        defer { try? FileManager.default.removeItem(at: hubRoot) }

        let repoDir = hubRoot.appendingPathComponent("models--mlx-community--Qwen3.5-4B-MLX-4bit", isDirectory: true)
        let blobsDir = repoDir.appendingPathComponent("blobs", isDirectory: true)
        let refsDir = repoDir.appendingPathComponent("refs", isDirectory: true)
        let mainSnap = repoDir.appendingPathComponent("snapshots/rev_main_abc", isDirectory: true)
        let olderSnap = repoDir.appendingPathComponent("snapshots/rev_older_111", isDirectory: true)

        for dir in [blobsDir, refsDir, mainSnap, olderSnap] {
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        }

        // Write actual content-addressed blobs
        try Data(repeating: 0x01, count: 128).write(to: blobsDir.appendingPathComponent("etag_config"))
        try Data(repeating: 0x02, count: 4_096).write(to: blobsDir.appendingPathComponent("etag_weights"))
        try Data("rev_main_abc\n".utf8).write(to: refsDir.appendingPathComponent("main"))

        // Populate main snapshot with standard HF relative symlinks (including a duplicate symlink to same blob)
        try FileManager.default.createSymbolicLink(
            atPath: mainSnap.appendingPathComponent("config.json").path,
            withDestinationPath: "../../blobs/etag_config"
        )
        try FileManager.default.createSymbolicLink(
            atPath: mainSnap.appendingPathComponent("model.safetensors").path,
            withDestinationPath: "../../blobs/etag_weights"
        )
        try FileManager.default.createSymbolicLink(
            atPath: mainSnap.appendingPathComponent("model-copy-link.safetensors").path,
            withDestinationPath: "../../blobs/etag_weights"
        )

        // Populate older snapshot too to prove refs/main is preferred
        try FileManager.default.createSymbolicLink(
            atPath: olderSnap.appendingPathComponent("config.json").path,
            withDestinationPath: "../../blobs/etag_config"
        )
        try FileManager.default.createSymbolicLink(
            atPath: olderSnap.appendingPathComponent("model.safetensors").path,
            withDestinationPath: "../../blobs/etag_weights"
        )

        let inspector = ModelCacheInspector(hubCacheDirectory: hubRoot)
        let cachedStatus = inspector.status(for: "mlx-community/Qwen3.5-4B-MLX-4bit")
        #expect(cachedStatus == .cached(directory: mainSnap.standardizedFileURL, sizeBytes: 4_224))

        // Uncached repo must return .notCached without hitting network
        let missingStatus = inspector.status(for: "mlx-community/Qwen3.5-9B-MLX-4bit")
        #expect(missingStatus == .notCached)
    }

    @Test("HF cache falls back to valid snapshot when refs/main is absent or has dangling symlinks")
    func huggingFaceCacheFallbackAndDanglingSymlinkGuard() throws {
        let hubRoot = try makeTempDir(prefix: "endymion-hf-fallback")
        defer { try? FileManager.default.removeItem(at: hubRoot) }

        let repoDir = hubRoot.appendingPathComponent("models--mlx-community--Qwen3.5-9B-MLX-4bit", isDirectory: true)
        let blobsDir = repoDir.appendingPathComponent("blobs", isDirectory: true)
        let refsDir = repoDir.appendingPathComponent("refs", isDirectory: true)
        let brokenSnap = repoDir.appendingPathComponent("snapshots/rev_broken", isDirectory: true)
        let goodSnap = repoDir.appendingPathComponent("snapshots/rev_good", isDirectory: true)

        for dir in [blobsDir, refsDir, brokenSnap, goodSnap] {
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        }

        try Data(repeating: 0x05, count: 64).write(to: blobsDir.appendingPathComponent("etag_cfg"))
        try Data(repeating: 0x06, count: 2_000).write(to: blobsDir.appendingPathComponent("etag_w"))
        try Data("rev_broken".utf8).write(to: refsDir.appendingPathComponent("main"))

        // rev_broken has valid config.json but a dangling weight symlink
        try FileManager.default.createSymbolicLink(
            atPath: brokenSnap.appendingPathComponent("config.json").path,
            withDestinationPath: "../../blobs/etag_cfg"
        )
        try FileManager.default.createSymbolicLink(
            atPath: brokenSnap.appendingPathComponent("model.safetensors").path,
            withDestinationPath: "../../blobs/does_not_exist"
        )

        let inspector = ModelCacheInspector(hubCacheDirectory: hubRoot)

        // While rev_good is still empty, broken snapshot must report .notCached
        #expect(inspector.status(for: "mlx-community/Qwen3.5-9B-MLX-4bit") == .notCached)

        // Once rev_good has valid files, inspector falls back cleanly to rev_good
        try FileManager.default.createSymbolicLink(
            atPath: goodSnap.appendingPathComponent("config.json").path,
            withDestinationPath: "../../blobs/etag_cfg"
        )
        try FileManager.default.createSymbolicLink(
            atPath: goodSnap.appendingPathComponent("model.safetensors").path,
            withDestinationPath: "../../blobs/etag_w"
        )

        let fallbackStatus = inspector.status(for: "mlx-community/Qwen3.5-9B-MLX-4bit")
        #expect(fallbackStatus == .cached(directory: goodSnap.standardizedFileURL, sizeBytes: 2_064))
    }

    @Test("refs/main rejects traversal paths, absolute paths, NUL bytes, symlinks, and oversized files")
    func refsMainHardeningRejectsUnsafeRefs() throws {
        let hubRoot = try makeTempDir(prefix: "endymion-hf-refs-hardening")
        defer { try? FileManager.default.removeItem(at: hubRoot) }

        let repoDir = hubRoot.appendingPathComponent("models--org--refs-test", isDirectory: true)
        let blobsDir = repoDir.appendingPathComponent("blobs", isDirectory: true)
        let refsDir = repoDir.appendingPathComponent("refs", isDirectory: true)
        let snapshotsDir = repoDir.appendingPathComponent("snapshots", isDirectory: true)
        for d in [blobsDir, refsDir, snapshotsDir] {
            try FileManager.default.createDirectory(at: d, withIntermediateDirectories: true)
        }

        // Put valid model files inside `blobs/` to ensure `refs/main = "../blobs"` NEVER resolves to blobs!
        try Data("{}".utf8).write(to: blobsDir.appendingPathComponent("config.json"))
        try Data(repeating: 0x09, count: 128).write(to: blobsDir.appendingPathComponent("model.safetensors"))

        let inspector = ModelCacheInspector(hubCacheDirectory: hubRoot)
        let refMain = refsDir.appendingPathComponent("main")

        // Traversal (`../blobs`), absolute path, NUL byte, oversized (>256B)
        let maliciousPayloads: [Data] = [
            Data("../blobs".utf8),
            Data(blobsDir.path.utf8),
            Data("rev_ok\0evil".utf8),
            Data(repeating: 0x61, count: 512)
        ]

        for payload in maliciousPayloads {
            try? FileManager.default.removeItem(at: refMain)
            try payload.write(to: refMain)
            #expect(inspector.status(for: "org/refs-test") == .notCached)
        }

        // Symlinked refs/main pointing to a real file containing a valid revision name must also be rejected by lstat
        let externalRef = hubRoot.appendingPathComponent("external_ref")
        let validSnap = snapshotsDir.appendingPathComponent("rev_valid", isDirectory: true)
        try FileManager.default.createDirectory(at: validSnap, withIntermediateDirectories: true)
        try Data("rev_valid".utf8).write(to: externalRef)
        try? FileManager.default.removeItem(at: refMain)
        try FileManager.default.createSymbolicLink(at: refMain, withDestinationURL: externalRef)

        // With no valid files inside rev_valid yet, symlinked ref is ignored safely
        #expect(inspector.status(for: "org/refs-test") == .notCached)
    }

    @Test("defaultHubCacheDirectory respects HF_HUB_CACHE > HF_HOME/hub > ~/.cache/huggingface/hub precedence")
    func defaultHubCacheDirectoryPrecedence() {
        let fakeHome = URL(fileURLWithPath: "/Users/example-learner", isDirectory: true)

        let fromHubCache = ModelCacheInspector.defaultHubCacheDirectory(
            environment: [
                "HF_HUB_CACHE": "/Volumes/SSD/custom-hub-cache",
                "HF_HOME": "/Volumes/SSD/hf-home"
            ],
            homeDirectory: fakeHome
        )
        #expect(fromHubCache.path == "/Volumes/SSD/custom-hub-cache")

        let fromHFHome = ModelCacheInspector.defaultHubCacheDirectory(
            environment: [
                "HF_HOME": "/Volumes/SSD/hf-home"
            ],
            homeDirectory: fakeHome
        )
        #expect(fromHFHome.path == "/Volumes/SSD/hf-home/hub")

        let fromDefault = ModelCacheInspector.defaultHubCacheDirectory(
            environment: [:],
            homeDirectory: fakeHome
        )
        #expect(fromDefault.path == "/Users/example-learner/.cache/huggingface/hub")
    }

    // MARK: - BenchmarkReport, Budget Gate & BenchmarkRunner

    @Test("BenchmarkEntry enforces strict < 11,264.0 MiB 16 GB companion budget boundary")
    func benchmarkCompanionBudgetBoundary() {
        let miniProfile = HardwareProfile.detect(physicalMemoryBytes: 16 * (1 << 30))

        let justUnder = BenchmarkEntry(
            modelReference: "mlx-community/Qwen3.5-9B-MLX-4bit",
            hardwareProfile: miniProfile,
            runs: 3,
            meanLoadSeconds: 1.8,
            meanPromptTokensPerSecond: 180.0,
            meanGenerationTokensPerSecond: 18.5,
            peakMemoryMiB: 11_263.9
        )
        #expect(justUnder.within16GBCompanionBudget == true)

        let exactBoundary = BenchmarkEntry(
            modelReference: "mlx-community/Qwen3.5-9B-MLX-4bit",
            hardwareProfile: miniProfile,
            runs: 3,
            meanLoadSeconds: 1.8,
            meanPromptTokensPerSecond: 180.0,
            meanGenerationTokensPerSecond: 18.5,
            peakMemoryMiB: 11_264.0
        )
        #expect(exactBoundary.within16GBCompanionBudget == false)

        let overBudget = BenchmarkEntry(
            modelReference: "mlx-community/Qwen3.5-27B-6bit",
            hardwareProfile: miniProfile,
            runs: 1,
            meanLoadSeconds: 4.5,
            meanPromptTokensPerSecond: 90.0,
            meanGenerationTokensPerSecond: 8.0,
            peakMemoryMiB: 14_500.0
        )
        #expect(overBudget.within16GBCompanionBudget == false)
    }

    @Test("BenchmarkReport computes accurate BenchmarkDelta, round-trips Codable JSON, and renders Markdown")
    func benchmarkReportDeltaCodableAndMarkdown() throws {
        let workstationProfile = HardwareProfile.detect(physicalMemoryBytes: 64 * (1 << 30))
        let primary = BenchmarkEntry(
            modelReference: "mlx-community/Qwen3.5-9B-MLX-4bit",
            hardwareProfile: workstationProfile,
            runs: 3,
            meanLoadSeconds: 2.0,
            meanPromptTokensPerSecond: 400.0,
            meanGenerationTokensPerSecond: 40.0,
            peakMemoryMiB: 6_200.0
        )
        let comparison = BenchmarkEntry(
            modelReference: "/tmp/endymion-qwen35-9b-fused-4bit",
            hardwareProfile: workstationProfile,
            runs: 3,
            meanLoadSeconds: 1.5,
            meanPromptTokensPerSecond: 440.0,
            meanGenerationTokensPerSecond: 50.0,
            peakMemoryMiB: 5_900.0
        )

        let report = BenchmarkReport(
            generatedAt: Date(timeIntervalSince1970: 1_750_000_000),
            prompt: "Explain WAL invariants.",
            maxTokens: 160,
            primary: primary,
            comparison: comparison
        )

        let delta = try #require(report.delta)
        #expect(abs(delta.loadSecondsDelta - (-0.5)) < 1e-9)
        #expect(abs(delta.promptTokensPerSecondDelta - 40.0) < 1e-9)
        #expect(abs(delta.generationTokensPerSecondDelta - 10.0) < 1e-9)
        #expect(abs(delta.generationSpeedupFactor - 1.25) < 1e-9)
        #expect(abs(delta.peakMemoryMiBDelta - (-300.0)) < 1e-9)

        // JSON round-trip via writeJSON
        let tempDir = try makeTempDir(prefix: "endymion-bench-json")
        defer { try? FileManager.default.removeItem(at: tempDir) }
        let jsonURL = tempDir.appendingPathComponent("report.json")
        try report.writeJSON(to: jsonURL)

        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        let decoded = try decoder.decode(BenchmarkReport.self, from: Data(contentsOf: jsonURL))
        #expect(decoded == report)

        // Markdown rendering includes table rows, budget PASS, and delta summary
        let markdown = report.renderMarkdown()
        #expect(markdown.contains("Endymion Cross-Mac Benchmark Report"))
        #expect(markdown.contains("`mlx-community/Qwen3.5-9B-MLX-4bit`"))
        #expect(markdown.contains("`/tmp/endymion-qwen35-9b-fused-4bit`"))
        #expect(markdown.contains("PASS"))
        #expect(markdown.contains("1.25x"))
        #expect(markdown.contains("-300.00 MiB"))
    }

    @Test("BenchmarkRunner aggregates multi-run means/max peak and clears MLX cache between models")
    func benchmarkRunnerAggregatesRunsAndClearsCacheBetweenModels() async throws {
        let profile = HardwareProfile.detect(physicalMemoryBytes: 16 * (1 << 30))
        let config = BenchmarkConfiguration(
            primaryModelReference: "base-4b",
            compareModelReference: "fused-4b",
            runs: 2,
            maxTokens: 128,
            prompt: "Explain TLB shootdowns."
        )

        let events = Mutex<[String]>([])

        let report = try await BenchmarkRunner.run(
            configuration: config,
            hardwareProfile: profile,
            clearCache: {
                events.withLock { $0.append("clearCache") }
            },
            sampleRunner: { request, _, runIndex in
                #expect(request.temperature == 0.0)
                #expect(request.disableThinking == true)
                #expect(request.maxTokens == 128)
                events.withLock { $0.append("run:\(request.modelID):\(runIndex)") }

                if request.modelID == "base-4b" {
                    return BenchmarkSample(
                        loadDurationSeconds: runIndex == 1 ? 2.0 : 1.0,
                        promptTokensPerSecond: runIndex == 1 ? 200.0 : 220.0,
                        generationTokensPerSecond: runIndex == 1 ? 30.0 : 34.0,
                        peakMemoryMiB: runIndex == 1 ? 2_500.0 : 2_700.0
                    )
                } else {
                    return BenchmarkSample(
                        loadDurationSeconds: runIndex == 1 ? 1.4 : 1.2,
                        promptTokensPerSecond: runIndex == 1 ? 240.0 : 260.0,
                        generationTokensPerSecond: runIndex == 1 ? 38.0 : 42.0,
                        peakMemoryMiB: runIndex == 1 ? 2_400.0 : 2_450.0
                    )
                }
            }
        )

        #expect(report.primary.runs == 2)
        #expect(abs(report.primary.meanLoadSeconds - 1.5) < 1e-9)
        #expect(abs(report.primary.meanPromptTokensPerSecond - 210.0) < 1e-9)
        #expect(abs(report.primary.meanGenerationTokensPerSecond - 32.0) < 1e-9)
        #expect(abs(report.primary.peakMemoryMiB - 2_700.0) < 1e-9)
        #expect(report.primary.within16GBCompanionBudget == true)

        let comparison = try #require(report.comparison)
        #expect(comparison.runs == 2)
        #expect(abs(comparison.meanLoadSeconds - 1.3) < 1e-9)
        #expect(abs(comparison.meanGenerationTokensPerSecond - 40.0) < 1e-9)
        #expect(abs(comparison.peakMemoryMiB - 2_450.0) < 1e-9)

        let delta = try #require(report.delta)
        #expect(abs(delta.generationTokensPerSecondDelta - 8.0) < 1e-9)
        #expect(abs(delta.generationSpeedupFactor - 1.25) < 1e-9)

        // Verify cache was cleared between primary run 2 and compare run 1
        let trace = events.withLock { $0 }
        let lastPrimaryIdx = try #require(trace.lastIndex(of: "run:base-4b:2"))
        let firstCompareIdx = try #require(trace.firstIndex(of: "run:fused-4b:1"))
        let clearsBetween = trace[(lastPrimaryIdx + 1)..<firstCompareIdx].filter { $0 == "clearCache" }
        #expect(!clearsBetween.isEmpty)
    }

    @Test("Benchmark edge cases: zero primary tok/s delta, empty/NaN companion budget rejection, mutated runs = 0, and throw cache clear")
    func benchmarkEdgeCasesAndSafetyGuards() async throws {
        let profile = HardwareProfile.detect(physicalMemoryBytes: 16 * (1 << 30))

        // 1. Empty aggregate and NaN / Infinity peak memory MUST NOT pass the 16 GB companion budget gate
        let emptyEntry = BenchmarkEntry.aggregate(
            modelReference: "empty-model",
            hardwareProfile: profile,
            samples: []
        )
        #expect(emptyEntry.runs == 0)
        #expect(emptyEntry.within16GBCompanionBudget == false)

        let nanPeakEntry = BenchmarkEntry(
            modelReference: "nan-model",
            hardwareProfile: profile,
            runs: 1,
            meanLoadSeconds: 1.0,
            meanPromptTokensPerSecond: 100.0,
            meanGenerationTokensPerSecond: 0.0,
            peakMemoryMiB: .nan
        )
        #expect(nanPeakEntry.within16GBCompanionBudget == false)

        let infPeakEntry = BenchmarkEntry(
            modelReference: "inf-model",
            hardwareProfile: profile,
            runs: 1,
            meanLoadSeconds: 1.0,
            meanPromptTokensPerSecond: 100.0,
            meanGenerationTokensPerSecond: 20.0,
            peakMemoryMiB: .infinity
        )
        #expect(infPeakEntry.within16GBCompanionBudget == false)

        // 2. BenchmarkDelta with 0.0 primary generation tok/s yields finite 0.0 speedup factor (no NaN/Inf)
        let delta = BenchmarkDelta(primary: nanPeakEntry, comparison: infPeakEntry)
        #expect(delta.generationSpeedupFactor == 0.0)
        #expect(delta.generationSpeedupFactor.isFinite)

        // 3. Mutated configuration.runs = 0 clamps to 1 without trapping
        var mutatedConfig = BenchmarkConfiguration(primaryModelReference: "clamped-model", runs: 3)
        mutatedConfig.runs = 0

        let report = try await BenchmarkRunner.run(
            configuration: mutatedConfig,
            hardwareProfile: profile,
            clearCache: {},
            sampleRunner: { _, _, _ in
                BenchmarkSample(
                    loadDurationSeconds: 1.0,
                    promptTokensPerSecond: 120.0,
                    generationTokensPerSecond: 30.0,
                    peakMemoryMiB: 2_500.0
                )
            }
        )
        #expect(report.primary.runs == 1)
        #expect(report.primary.within16GBCompanionBudget == true)

        // 4. Throwing inside sampleRunner still invokes clearCache via defer
        struct SyntheticBenchmarkFailure: Error {}
        let clearCountAfterThrow = Mutex(0)
        let sawThrow = Mutex(false)

        do {
            _ = try await BenchmarkRunner.run(
                configuration: BenchmarkConfiguration(primaryModelReference: "throwing-model", runs: 2),
                hardwareProfile: profile,
                clearCache: {
                    if sawThrow.withLock({ $0 }) {
                        clearCountAfterThrow.withLock { $0 += 1 }
                    }
                },
                sampleRunner: { _, _, _ in
                    sawThrow.withLock { $0 = true }
                    throw SyntheticBenchmarkFailure()
                }
            )
            Issue.record("Expected SyntheticBenchmarkFailure")
        } catch is SyntheticBenchmarkFailure {
            // Expected
        }
        #expect(clearCountAfterThrow.withLock { $0 } >= 1)
    }
}
