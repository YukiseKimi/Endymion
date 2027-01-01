import Darwin
import Foundation
import HuggingFace
import MLXHuggingFace
import MLXLMCommon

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
/// checkpoint directory is already cached with valid `config.json` and complete `.safetensors` weights.
///
/// Never performs network requests. Safely resolves Hugging Face `snapshots/<rev>/* -> ../../blobs/*`
/// symlinks with inode deduplication, cycle protection, and sharded-weight completeness checks.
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
    /// when `repoID` is a valid Hub repository identifier.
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

    private enum CheckpointValidationResult {
        case valid
        case invalid(String)
    }

    private func inspectLocalDirectory(_ directoryURL: URL) -> ModelCacheStatus {
        let standardized = directoryURL.standardizedFileURL
        switch validateCheckpointDirectory(
            standardized,
            allowedResolvedRoot: standardized.resolvingSymlinksInPath().standardizedFileURL
        ) {
        case .valid:
            let sizeBytes = computeDeduplicatedDirectoryBytes(standardized)
            return .cached(directory: standardized, sizeBytes: sizeBytes)
        case .invalid(let reason):
            return .invalidLocalPath(reason)
        }
    }

    private func inspectHuggingFaceRepository(
        repoID: String,
        preferredRevision: String
    ) -> ModelCacheStatus {
        guard let repoDir = repositoryDirectory(for: repoID) else {
            return .notCached
        }

        let fileManager = FileManager.default
        let snapshotsDir = repoDir.appendingPathComponent("snapshots", isDirectory: true).standardizedFileURL
        let resolvedSnapshotsDir = snapshotsDir.resolvingSymlinksInPath().standardizedFileURL
        let resolvedRepoDir = repoDir.resolvingSymlinksInPath().standardizedFileURL

        var isDir: ObjCBool = false
        guard fileManager.fileExists(atPath: snapshotsDir.path, isDirectory: &isDir),
              isDir.boolValue
        else {
            return .notCached
        }

        var candidateSnapshots: [URL] = []
        var seenSnapshotPaths: Set<String> = []

        // 1. Prefer refs/<preferredRevision> (or refs/main) commit hash if present and safe.
        let refNames = preferredRevision == "main" ? ["main"] : [preferredRevision, "main"]
        for refName in refNames {
            if let commitHash = readSafeRefCommitHash(repoDir: repoDir, refName: refName) {
                let refSnapshot = snapshotsDir
                    .appendingPathComponent(commitHash, isDirectory: true)
                    .standardizedFileURL
                let resolvedRefSnapshot = refSnapshot.resolvingSymlinksInPath().standardizedFileURL
                if Self.isPath(refSnapshot.path, strictlyInsideDirectory: snapshotsDir.path),
                   Self.isPath(resolvedRefSnapshot.path, strictlyInsideDirectory: resolvedSnapshotsDir.path),
                   isExistingDirectory(refSnapshot),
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
                .filter { entry in
                    let resolvedEntry = entry.resolvingSymlinksInPath().standardizedFileURL
                    return Self.isPath(entry.path, strictlyInsideDirectory: snapshotsDir.path)
                        && Self.isPath(resolvedEntry.path, strictlyInsideDirectory: resolvedSnapshotsDir.path)
                        && isExistingDirectory(entry)
                }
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
            if case .valid = validateCheckpointDirectory(
                snapshotDir,
                allowedResolvedRoot: resolvedRepoDir
            ) {
                let sizeBytes = computeDeduplicatedDirectoryBytes(snapshotDir)
                return .cached(directory: snapshotDir, sizeBytes: sizeBytes)
            }
        }

        return .notCached
    }

    private func validateCheckpointDirectory(
        _ directoryURL: URL,
        allowedResolvedRoot: URL
    ) -> CheckpointValidationResult {
        let dirName = directoryURL.lastPathComponent
        guard let entries = try? FileManager.default.contentsOfDirectory(
            at: directoryURL,
            includingPropertiesForKeys: nil,
            options: []
        ) else {
            return .invalid("Local directory '\(dirName)' could not be read.")
        }

        var hasConfigJSON = false
        var safetensorsNames: Set<String> = []
        var indexFiles: [URL] = []

        for entry in entries {
            let name = entry.lastPathComponent
            if name == "config.json" {
                if isResolvableRegularFile(atPath: entry.path) {
                    hasConfigJSON = true
                }
            } else if name.hasSuffix(".safetensors") {
                if isResolvableRegularFile(atPath: entry.path) {
                    safetensorsNames.insert(name)
                }
            } else if name.hasSuffix(".safetensors.index.json") {
                indexFiles.append(entry)
            }
        }

        guard hasConfigJSON else {
            return .invalid("Local checkpoint '\(dirName)' is missing config.json.")
        }

        // Always require at least one resolvable `.safetensors` file (reject weightless index-only dirs).
        guard !safetensorsNames.isEmpty else {
            return .invalid("Local checkpoint '\(dirName)' is missing .safetensors weight files.")
        }

        // If any `*.safetensors.index.json` exists, verify EVERY unique shard referenced in `weight_map`.
        for indexFile in indexFiles {
            guard isResolvableRegularFile(atPath: indexFile.path) else {
                return .invalid(
                    "Local checkpoint '\(dirName)' has an unreadable index file '\(indexFile.lastPathComponent)'."
                )
            }
            if let indexError = validateSafetensorsIndex(
                indexFile: indexFile,
                checkpointDir: directoryURL,
                allowedResolvedRoot: allowedResolvedRoot
            ) {
                return .invalid(indexError)
            }
        }

        // When sharded `*-XXXXX-of-YYYYY.safetensors` filenames exist (with or without an index),
        // verify every shard `1...YYYYY` is present and resolvable.
        if let shardError = validateShardSequenceCompleteness(
            safetensorsNames: safetensorsNames,
            checkpointDir: directoryURL
        ) {
            return .invalid(shardError)
        }

        return .valid
    }

    private func validateSafetensorsIndex(
        indexFile: URL,
        checkpointDir: URL,
        allowedResolvedRoot: URL
    ) -> String? {
        let dirName = checkpointDir.lastPathComponent
        guard let data = try? Data(contentsOf: indexFile),
              let rawJSON = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let rawWeightMap = rawJSON["weight_map"] as? [String: Any],
              !rawWeightMap.isEmpty
        else {
            return "Local checkpoint '\(dirName)' has a malformed or empty safetensors index '\(indexFile.lastPathComponent)'."
        }

        var uniqueShards: Set<String> = []
        for value in rawWeightMap.values {
            guard let shardPath = value as? String else {
                return "Local checkpoint '\(dirName)' has a non-string shard entry in '\(indexFile.lastPathComponent)'."
            }
            uniqueShards.insert(shardPath)
        }

        let normalizedCheckpointDir = checkpointDir.standardizedFileURL.path
        let normalizedAllowedRoot = allowedResolvedRoot.standardizedFileURL.path

        for shardRelativePath in uniqueShards.sorted() {
            guard Self.isSafeRelativeShardPath(shardRelativePath) else {
                return "Local checkpoint '\(dirName)' contains an unsafe shard path '\(shardRelativePath)' in '\(indexFile.lastPathComponent)'."
            }

            let shardURL = checkpointDir
                .appendingPathComponent(shardRelativePath, isDirectory: false)
                .standardizedFileURL
            guard Self.isPath(shardURL.path, strictlyInsideDirectory: normalizedCheckpointDir) else {
                return "Local checkpoint '\(dirName)' shard '\(shardRelativePath)' escapes checkpoint directory."
            }

            let resolvedShardURL = shardURL.resolvingSymlinksInPath().standardizedFileURL
            guard Self.isPath(resolvedShardURL.path, strictlyInsideDirectory: normalizedAllowedRoot) else {
                return "Local checkpoint '\(dirName)' shard '\(shardRelativePath)' resolves outside allowed root."
            }

            guard isResolvableRegularFile(atPath: shardURL.path) else {
                return "Local checkpoint '\(dirName)' is incomplete: missing shard '\(shardRelativePath)'."
            }
        }

        return nil
    }

    private struct ShardGroupKey: Hashable {
        let prefix: String
        let total: Int
        let digitWidth: Int
    }

    private func validateShardSequenceCompleteness(
        safetensorsNames: Set<String>,
        checkpointDir: URL
    ) -> String? {
        var groups: [ShardGroupKey: Set<Int>] = [:]

        for filename in safetensorsNames {
            guard let parsed = Self.parseShardFilename(filename) else { continue }
            let key = ShardGroupKey(
                prefix: parsed.prefix,
                total: parsed.total,
                digitWidth: parsed.digitWidth
            )
            groups[key, default: []].insert(parsed.index)
        }

        for (group, presentIndices) in groups {
            if presentIndices.count < group.total {
                for expectedIndex in 1...group.total where !presentIndices.contains(expectedIndex) {
                    let expectedName = String(
                        format: "%@-%0*d-of-%0*d.safetensors",
                        group.prefix,
                        group.digitWidth,
                        expectedIndex,
                        group.digitWidth,
                        group.total
                    )
                    return "Local checkpoint '\(checkpointDir.lastPathComponent)' is incomplete: missing shard '\(expectedName)'."
                }
            }
        }

        return nil
    }

    private struct ParsedShardFilename {
        let prefix: String
        let index: Int
        let total: Int
        let digitWidth: Int
    }

    /// Parses Hugging Face sharded weight filenames such as `model-00001-of-00004.safetensors`.
    private static func parseShardFilename(_ filename: String) -> ParsedShardFilename? {
        guard filename.hasSuffix(".safetensors") else { return nil }
        let stem = filename.dropLast(".safetensors".count)
        guard let ofRange = stem.range(of: "-of-", options: .backwards) else {
            return nil
        }

        let totalPart = stem[ofRange.upperBound...]
        guard !totalPart.isEmpty, totalPart.allSatisfy(\.isASCII), totalPart.allSatisfy(\.isNumber),
              let total = Int(totalPart), total >= 1
        else {
            return nil
        }

        let beforeOf = stem[..<ofRange.lowerBound]
        guard let dashIndex = beforeOf.lastIndex(of: "-") else {
            return nil
        }
        let prefix = String(beforeOf[..<dashIndex])
        let indexPart = beforeOf[beforeOf.index(after: dashIndex)...]
        guard !prefix.isEmpty,
              !indexPart.isEmpty,
              indexPart.count == totalPart.count,
              indexPart.allSatisfy(\.isASCII),
              indexPart.allSatisfy(\.isNumber),
              let shardIndex = Int(indexPart),
              shardIndex >= 1,
              shardIndex <= total
        else {
            return nil
        }

        return ParsedShardFilename(
            prefix: prefix,
            index: shardIndex,
            total: total,
            digitWidth: totalPart.count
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
              !refName.contains("\0"),
              !refName.contains(".."),
              !refName.contains("\\"),
              !refName.hasPrefix("/")
        else {
            return nil
        }

        let refsDir = repoDir.appendingPathComponent("refs", isDirectory: true).standardizedFileURL
        let refFile = refsDir.appendingPathComponent(refName, isDirectory: false).standardizedFileURL
        guard Self.isPath(refFile.path, strictlyInsideDirectory: refsDir.path) else {
            return nil
        }

        // Verify via `lstat` that refs/<name> is an ordinary regular file (not a symlink) <= 256 bytes.
        guard let st = lstatEntry(atPath: refFile.path),
              (st.st_mode & S_IFMT) == S_IFREG,
              st.st_size > 0,
              st.st_size <= 256
        else {
            return nil
        }

        guard let raw = try? String(contentsOf: refFile, encoding: .utf8) else {
            return nil
        }
        let commitHash = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !commitHash.isEmpty,
              !commitHash.contains("\0"),
              !commitHash.contains("/"),
              !commitHash.contains("\\"),
              !commitHash.contains(where: \.isWhitespace),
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

    private func lstatEntry(atPath path: String) -> Darwin.stat? {
        var st = Darwin.stat()
        let result: Int32 = path.withCString { cPath in
            lstat(cPath, &st)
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

    private static func isSafeRelativeShardPath(_ relativePath: String) -> Bool {
        guard !relativePath.isEmpty,
              !relativePath.hasPrefix("/"),
              !relativePath.contains("\\"),
              !relativePath.contains("\0")
        else {
            return false
        }
        let components = relativePath.split(separator: "/", omittingEmptySubsequences: false)
        guard !components.isEmpty else { return false }
        for component in components {
            if component.isEmpty || component == "." || component == ".." {
                return false
            }
        }
        return true
    }

    private static func isPath(_ path: String, strictlyInsideDirectory dirPath: String) -> Bool {
        let normalizedDir = dirPath.hasSuffix("/") ? dirPath : dirPath + "/"
        return path.hasPrefix(normalizedDir) && path.count > normalizedDir.count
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

/// Default `mlx-swift-lm` file download service using `MLXLMCommon.resolve(...)` backed by
/// `HubClient(cache: HubCache(cacheDirectory:))`. Downloads model and tokenizer files straight
/// to disk with zero Metal GPU allocation and zero mutation of global `MLX.Memory` state.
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

        let hubClient = HubClient(cache: HubCache(cacheDirectory: cacheInspector.hubCacheDirectory))
        let downloader = #hubDownloader(hubClient)
        let resolved = try await MLXLMCommon.resolve(
            configuration: configuration,
            from: downloader,
            useLatest: false,
            progressHandler: { progress in
                let clamped = min(1.0, max(0.0, progress.fractionCompleted))
                onProgress(clamped)
            }
        )

        try Task.checkCancellation()
        onProgress(1.0)

        if case .cached(let cachedDirectory, _) = cacheInspector.status(for: modelReference) {
            return cachedDirectory
        }
        return resolved.modelDirectory.standardizedFileURL
    }
}
