import Darwin
import Foundation
import HuggingFace
import MLX
import MLXHuggingFace
import MLXLLM
import MLXLMCommon
import MLXVLM
import Tokenizers

/// Local disk cache inspection state for a Hugging Face model ID or local checkpoint directory.
public enum ModelCacheStatus: Sendable, Equatable {
    case cached(directory: URL, sizeBytes: Int64)
    case notCached
    case invalidLocalPath(String)

    public var isCached: Bool {
        if case .cached = self {
            return true
        }
        return false
    }

    public var cachedDirectory: URL? {
        if case .cached(let directory, _) = self {
            return directory
        }
        return nil
    }

    public var sizeBytes: Int64? {
        if case .cached(_, let sizeBytes) = self {
            return sizeBytes
        }
        return nil
    }

    /// Human-readable size label matching macOS file size conventions (e.g., `2.5 GB`, `512 MB`).
    public var formattedSize: String? {
        guard let sizeBytes else { return nil }
        return Self.formatByteCount(sizeBytes)
    }

    public static func formatByteCount(_ bytes: Int64) -> String {
        let clamped = max(Int64(0), bytes)
        let gb = Double(clamped) / 1_000_000_000.0
        if gb >= 1.0 {
            return String(format: "%.1f GB", gb)
        }
        let mb = Double(clamped) / 1_000_000.0
        if mb >= 1.0 {
            return String(format: "%.1f MB", mb)
        }
        let kb = Double(clamped) / 1_000.0
        if kb >= 1.0 {
            return String(format: "%.1f KB", kb)
        }
        return "\(clamped) B"
    }
}

/// Errors raised during model download or local checkpoint validation.
public enum ModelDownloadError: Error, LocalizedError, Sendable, Equatable {
    case invalidLocalModel(String)

    public var errorDescription: String? {
        switch self {
        case .invalidLocalModel(let detail):
            return detail
        }
    }
}

/// Offline disk inspector checking whether a Hugging Face MLX model ID or local fused/quantized
/// checkpoint directory is already cached with valid `config.json` and `.safetensors` weights.
///
/// Never performs network requests. Safely resolves Hugging Face `snapshots/<rev>/* -> ../../blobs/*`
/// symlinks with inode deduplication and cycle protection.
public struct ModelCacheInspector: Sendable {
    public let hubCacheDirectory: URL

    public init(
        hubCacheDirectory: URL = ModelCacheInspector.defaultHubCacheDirectory()
    ) {
        self.hubCacheDirectory = hubCacheDirectory.standardizedFileURL
    }

    /// Resolves the default Hugging Face Hub cache directory following standard precedence:
    /// 1. `HF_HUB_CACHE`
    /// 2. `HF_HOME/hub`
    /// 3. `~/.cache/huggingface/hub` (or `Library/Caches/huggingface/hub` inside an App Sandbox)
    public static func defaultHubCacheDirectory(
        environment: [String: String] = ProcessInfo.processInfo.environment,
        homeDirectory: URL = FileManager.default.homeDirectoryForCurrentUser
    ) -> URL {
        if let rawHubCache = environment["HF_HUB_CACHE"]?
            .trimmingCharacters(in: .whitespacesAndNewlines),
           !rawHubCache.isEmpty
        {
            let expanded = NSString(string: rawHubCache).expandingTildeInPath
            return URL(fileURLWithPath: expanded, isDirectory: true).standardizedFileURL
        }

        if let rawHFHome = environment["HF_HOME"]?
            .trimmingCharacters(in: .whitespacesAndNewlines),
           !rawHFHome.isEmpty
        {
            let expanded = NSString(string: rawHFHome).expandingTildeInPath
            return URL(fileURLWithPath: expanded, isDirectory: true)
                .appendingPathComponent("hub", isDirectory: true)
                .standardizedFileURL
        }

        if environment["APP_SANDBOX_CONTAINER_ID"] != nil {
            return URL.cachesDirectory
                .appendingPathComponent("huggingface", isDirectory: true)
                .appendingPathComponent("hub", isDirectory: true)
                .standardizedFileURL
        }

        return homeDirectory
            .appendingPathComponent(".cache", isDirectory: true)
            .appendingPathComponent("huggingface", isDirectory: true)
            .appendingPathComponent("hub", isDirectory: true)
            .standardizedFileURL
    }

    /// Inspects local disk status for either a local checkpoint directory or a Hugging Face repo ID.
    /// Never hits the network.
    public func status(for modelReference: String) -> ModelCacheStatus {
        let trimmed = modelReference.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            return .invalidLocalPath("Model reference must not be empty.")
        }

        let configuration: ModelConfiguration
        do {
            configuration = try ModelConfigurationResolver.resolve(trimmed)
        } catch ModelConfigurationError.emptyModelReference {
            return .invalidLocalPath("Model reference must not be empty.")
        } catch ModelConfigurationError.localModelDirectoryNotFound(let path) {
            return .invalidLocalPath("Local model directory does not exist: '\(path)'.")
        } catch {
            return .invalidLocalPath(error.localizedDescription)
        }

        switch configuration.id {
        case .directory(let directoryURL):
            return inspectLocalDirectory(directoryURL)
        case .id(let repoID, let revision):
            return inspectHuggingFaceRepository(repoID: repoID, preferredRevision: revision)
        }
    }

    /// Returns the expected Hugging Face Hub repository cache directory (`models--<org>--<repo>`)
    /// when `modelReference` is a valid Hub repository identifier.
    public func repositoryDirectory(for repoID: String) -> URL? {
        guard Self.isSafeRepoIdentifier(repoID) else { return nil }
        let encoded = repoID.replacingOccurrences(of: "/", with: "--")
        return hubCacheDirectory
            .appendingPathComponent("models--\(encoded)", isDirectory: true)
            .standardizedFileURL
    }

    // MARK: - Private Inspection Helpers

    private struct FileIdentity: Hashable {
        let device: dev_t
        let inode: ino_t
    }

    private func inspectLocalDirectory(_ directoryURL: URL) -> ModelCacheStatus {
        let standardized = directoryURL.standardizedFileURL
        guard let validation = validateCheckpointDirectory(
            standardized,
            allowIndexOnlyWithoutShard: true
        ) else {
            return .invalidLocalPath(
                "Local directory '\(standardized.lastPathComponent)' could not be read."
            )
        }

        guard validation.hasConfigJSON else {
            return .invalidLocalPath(
                "Local checkpoint '\(standardized.lastPathComponent)' is missing config.json."
            )
        }
        guard validation.hasSafetensorsFile || validation.hasSafetensorsIndex else {
            return .invalidLocalPath(
                "Local checkpoint '\(standardized.lastPathComponent)' is missing .safetensors weight files."
            )
        }

        let sizeBytes = computeDeduplicatedDirectoryBytes(standardized)
        return .cached(directory: standardized, sizeBytes: sizeBytes)
    }

    private func inspectHuggingFaceRepository(
        repoID: String,
        preferredRevision: String
    ) -> ModelCacheStatus {
        guard let repoDir = repositoryDirectory(for: repoID) else {
            return .notCached
        }

        let fileManager = FileManager.default
        let snapshotsDir = repoDir.appendingPathComponent("snapshots", isDirectory: true)
        var isDir: ObjCBool = false
        guard fileManager.fileExists(atPath: snapshotsDir.path, isDirectory: &isDir),
              isDir.boolValue
        else {
            return .notCached
        }

        var candidateSnapshots: [URL] = []
        var seenSnapshotPaths: Set<String> = []

        // 1. Prefer refs/<preferredRevision> (or refs/main) commit hash if present.
        let refNames = preferredRevision == "main" ? ["main"] : [preferredRevision, "main"]
        for refName in refNames {
            if let commitHash = readSafeRefCommitHash(repoDir: repoDir, refName: refName) {
                let refSnapshot = snapshotsDir
                    .appendingPathComponent(commitHash, isDirectory: true)
                    .standardizedFileURL
                if isExistingDirectory(refSnapshot),
                   seenSnapshotPaths.insert(refSnapshot.path).inserted
                {
                    candidateSnapshots.append(refSnapshot)
                }
            }
        }

        // 2. Fallback to any other snapshot directory under snapshots/* (newest first, deterministic).
        if let rawEntries = try? fileManager.contentsOfDirectory(
            at: snapshotsDir,
            includingPropertiesForKeys: [.contentModificationDateKey, .isDirectoryKey],
            options: [.skipsHiddenFiles]
        ) {
            let sortedEntries = rawEntries
                .map(\.standardizedFileURL)
                .filter { isExistingDirectory($0) }
                .sorted { lhs, rhs in
                    let lhsDate = (try? lhs.resourceValues(forKeys: [.contentModificationDateKey]))?
                        .contentModificationDate ?? .distantPast
                    let rhsDate = (try? rhs.resourceValues(forKeys: [.contentModificationDateKey]))?
                        .contentModificationDate ?? .distantPast
                    if lhsDate != rhsDate {
                        return lhsDate > rhsDate
                    }
                    return lhs.lastPathComponent > rhs.lastPathComponent
                }

            for entry in sortedEntries where seenSnapshotPaths.insert(entry.path).inserted {
                candidateSnapshots.append(entry)
            }
        }

        for snapshotDir in candidateSnapshots {
            guard let validation = validateCheckpointDirectory(
                snapshotDir,
                allowIndexOnlyWithoutShard: false
            ) else {
                continue
            }
            if validation.hasConfigJSON && validation.hasSafetensorsFile {
                let sizeBytes = computeDeduplicatedDirectoryBytes(snapshotDir)
                return .cached(directory: snapshotDir, sizeBytes: sizeBytes)
            }
        }

        return .notCached
    }

    private struct CheckpointValidation {
        let hasConfigJSON: Bool
        let hasSafetensorsFile: Bool
        let hasSafetensorsIndex: Bool
    }

    private func validateCheckpointDirectory(
        _ directoryURL: URL,
        allowIndexOnlyWithoutShard: Bool
    ) -> CheckpointValidation? {
        guard let entries = try? FileManager.default.contentsOfDirectory(
            at: directoryURL,
            includingPropertiesForKeys: nil,
            options: []
        ) else {
            return nil
        }

        var hasConfigJSON = false
        var hasSafetensorsFile = false
        var hasSafetensorsIndex = false

        for entry in entries {
            let name = entry.lastPathComponent
            if name == "config.json" {
                if isResolvableRegularFile(atPath: entry.path) {
                    hasConfigJSON = true
                }
            } else if name.hasSuffix(".safetensors") {
                if isResolvableRegularFile(atPath: entry.path) {
                    hasSafetensorsFile = true
                }
            } else if allowIndexOnlyWithoutShard && name.hasSuffix(".safetensors.index.json") {
                if isResolvableRegularFile(atPath: entry.path) {
                    hasSafetensorsIndex = true
                }
            }
        }

        return CheckpointValidation(
            hasConfigJSON: hasConfigJSON,
            hasSafetensorsFile: hasSafetensorsFile,
            hasSafetensorsIndex: hasSafetensorsIndex
        )
    }

    private func computeDeduplicatedDirectoryBytes(_ rootURL: URL) -> Int64 {
        var visitedDirectories: Set<FileIdentity> = []
        var countedFiles: Set<FileIdentity> = []
        var totalBytes: Int64 = 0

        if let rootStat = statEntry(atPath: rootURL.path) {
            visitedDirectories.insert(FileIdentity(device: rootStat.st_dev, inode: rootStat.st_ino))
        }

        accumulateBytes(
            in: rootURL,
            visitedDirectories: &visitedDirectories,
            countedFiles: &countedFiles,
            totalBytes: &totalBytes
        )
        return totalBytes
    }

    private func accumulateBytes(
        in directoryURL: URL,
        visitedDirectories: inout Set<FileIdentity>,
        countedFiles: inout Set<FileIdentity>,
        totalBytes: inout Int64
    ) {
        guard let entries = try? FileManager.default.contentsOfDirectory(
            at: directoryURL,
            includingPropertiesForKeys: nil,
            options: []
        ) else {
            return
        }

        for entry in entries {
            if entry.lastPathComponent == ".DS_Store" {
                continue
            }

            // `stat` follows symlinks (including HF `snapshots/<rev>/* -> ../../blobs/*`),
            // fails cleanly on broken symlinks or symlink loops (`ELOOP`), and yields exact
            // target inode + byte size so duplicate symlinks/hardlinks are counted once.
            guard let st = statEntry(atPath: entry.path) else {
                continue
            }

            let fileType = st.st_mode & S_IFMT
            let identity = FileIdentity(device: st.st_dev, inode: st.st_ino)

            if fileType == S_IFREG {
                if countedFiles.insert(identity).inserted {
                    totalBytes += max(Int64(0), Int64(st.st_size))
                }
            } else if fileType == S_IFDIR {
                if visitedDirectories.insert(identity).inserted {
                    accumulateBytes(
                        in: entry,
                        visitedDirectories: &visitedDirectories,
                        countedFiles: &countedFiles,
                        totalBytes: &totalBytes
                    )
                }
            }
        }
    }

    private func readSafeRefCommitHash(repoDir: URL, refName: String) -> String? {
        guard !refName.isEmpty,
              !refName.contains(".."),
              !refName.contains("\\"),
              !refName.hasPrefix("/")
        else {
            return nil
        }

        let refFile = repoDir
            .appendingPathComponent("refs", isDirectory: true)
            .appendingPathComponent(refName, isDirectory: false)
        guard let raw = try? String(contentsOf: refFile, encoding: .utf8) else {
            return nil
        }
        let commitHash = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !commitHash.isEmpty,
              !commitHash.contains("/"),
              !commitHash.contains("\\"),
              commitHash != ".",
              commitHash != ".."
        else {
            return nil
        }
        return commitHash
    }

    private func statEntry(atPath path: String) -> Darwin.stat? {
        var st = Darwin.stat()
        let result: Int32 = path.withCString { cPath in
            stat(cPath, &st)
        }
        guard result == 0 else {
            return nil
        }
        return st
    }

    private func isResolvableRegularFile(atPath path: String) -> Bool {
        guard let st = statEntry(atPath: path) else { return false }
        return (st.st_mode & S_IFMT) == S_IFREG
    }

    private func isExistingDirectory(_ url: URL) -> Bool {
        guard let st = statEntry(atPath: url.path) else { return false }
        return (st.st_mode & S_IFMT) == S_IFDIR
    }

    private static func isSafeRepoIdentifier(_ repoID: String) -> Bool {
        let trimmed = repoID.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty,
              !trimmed.contains("\\"),
              !trimmed.contains("\0")
        else {
            return false
        }
        let parts = trimmed.split(separator: "/", omittingEmptySubsequences: false)
        guard !parts.isEmpty else { return false }
        for part in parts {
            if part.isEmpty || part == "." || part == ".." {
                return false
            }
        }
        return true
    }
}

/// Pure-Swift protocol decoupling model downloads from `mlx-swift-lm` and network access
/// so UI and workspace tests remain deterministic and offline.
public protocol ModelDownloadService: Sendable {
    func downloadModel(
        _ modelReference: String,
        onProgress: @escaping @Sendable (Double) -> Void
    ) async throws -> URL
}

/// Default `mlx-swift-lm` model download service respecting `HardwareProfile.mlxCacheLimitBytes`
/// and immediately releasing resident Metal weights and allocator buffers once weights are cached.
public struct MLXModelDownloadService: ModelDownloadService {
    public let hardwareProfile: HardwareProfile
    public let cacheInspector: ModelCacheInspector

    public init(
        hardwareProfile: HardwareProfile = .detect(),
        cacheInspector: ModelCacheInspector = ModelCacheInspector()
    ) {
        self.hardwareProfile = hardwareProfile
        self.cacheInspector = cacheInspector
    }

    public func downloadModel(
        _ modelReference: String,
        onProgress: @escaping @Sendable (Double) -> Void
    ) async throws -> URL {
        try Task.checkCancellation()

        let configuration = try ModelConfigurationResolver.resolve(modelReference)
        if case .directory = configuration.id {
            switch cacheInspector.status(for: modelReference) {
            case .cached(let directory, _):
                onProgress(1.0)
                return directory
            case .invalidLocalPath(let reason):
                throw ModelDownloadError.invalidLocalModel(reason)
            case .notCached:
                throw ModelDownloadError.invalidLocalModel(
                    "Local checkpoint directory '\(modelReference)' is not a valid MLX model."
                )
            }
        }

        // Apply hardware-aware Metal cache cap before loading weights.
        Memory.cacheLimit = hardwareProfile.mlxCacheLimitBytes
        Memory.peakMemory = 0

        let progressHandlers = LoadProgressHandlers(
            download: { progress in
                let clamped = min(1.0, max(0.0, progress.fractionCompleted))
                onProgress(clamped)
            }
        )

        defer {
            Memory.clearCache()
        }

        // Scope `ModelContainer` tightly so its weight buffers are released BEFORE `Memory.clearCache()`.
        do {
            let container: ModelContainer
            do {
                container = try await LLMModelFactory.shared.loadContainer(
                    from: #hubDownloader(),
                    using: #huggingFaceTokenizerLoader(),
                    configuration: configuration,
                    progress: progressHandlers
                )
            } catch ModelFactoryError.unsupportedModelType, ModelFactoryError.unsupportedProcessorType {
                container = try await loadModelContainer(
                    from: #hubDownloader(),
                    using: #huggingFaceTokenizerLoader(),
                    configuration: configuration,
                    progress: progressHandlers
                )
            }
            _ = container
        }

        Memory.clearCache()

        try Task.checkCancellation()
        onProgress(1.0)

        if case .cached(let cachedDirectory, _) = cacheInspector.status(for: modelReference) {
            return cachedDirectory
        }
        return cacheInspector.repositoryDirectory(for: modelReference) ?? cacheInspector.hubCacheDirectory
    }
}
