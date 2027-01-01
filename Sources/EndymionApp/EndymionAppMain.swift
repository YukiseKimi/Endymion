import AppKit
import EndymionCore
import EndymionInference
import EndymionMemory
import EndymionRAG
import EndymionTools
import EndymionUI
import Foundation
import SwiftUI

/// AppKit lifecycle delegate ensuring pending SQLite bookkeeping, watchdog observation,
/// and MLX caches are flushed/unloaded cleanly before `EndymionApp` terminates.
@MainActor
final class EndymionAppDelegate: NSObject, NSApplicationDelegate {
    var workspaceModel: TutorWorkspaceModel?
    private var isShuttingDown = false

    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        if isShuttingDown {
            return .terminateLater
        }
        guard let model = workspaceModel else {
            return .terminateNow
        }
        isShuttingDown = true
        Task { @MainActor in
            await model.shutdown()
            sender.reply(toApplicationShouldTerminate: true)
        }
        return .terminateLater
    }
}

/// Thin native macOS SwiftUI entry point wiring local SQLite persistence,
/// `RAGPipeline`, `MemoryPressureWatchdog`, and hardware-tuned `Qwen35Engine` presets.
@main
struct EndymionApp: App {
    @NSApplicationDelegateAdaptor(EndymionAppDelegate.self) private var appDelegate
    @State private var workspaceModel: TutorWorkspaceModel

    init() {
        let model = Self.makeWorkspaceModel()
        self._workspaceModel = State(initialValue: model)
    }

    var body: some Scene {
        WindowGroup("Endymion") {
            EndymionRootView(model: workspaceModel)
                .frame(minWidth: 1_040, minHeight: 680)
                .onAppear {
                    appDelegate.workspaceModel = workspaceModel
                }
        }

        Settings {
            LearnerSettingsView(model: workspaceModel)
        }
    }

    @MainActor
    private static func makeWorkspaceModel() -> TutorWorkspaceModel {
        let hardwareProfile = HardwareProfile.detect()
        let (database, persistenceWarning) = openPersistentOrFallbackDatabase()
        let memoryStore = MemoryStore(database: database)
        let watchdog = MemoryPressureWatchdog(
            cacheClearer: MemoryPressureWatchdog.mlxCacheClearer
        )
        watchdog.start()

        let embedder: any TextEmbeddingProvider = DeterministicHashEmbedder()
        let ragPipeline = RAGPipeline(
            store: memoryStore,
            embedder: embedder,
            autoUnloadEmbedder: true
        )

        let cachePolicy = HybridCachePolicy.forProfile(hardwareProfile)
        let snapshotStore = PrefixSnapshotStore()
        let cacheInspector = ModelCacheInspector()
        let downloadService = MLXModelDownloadService(
            hardwareProfile: hardwareProfile,
            cacheInspector: cacheInspector
        )

        let makeEngine: TutorWorkspaceModel.ModelReferenceEngineFactory = { modelReference, profile in
            let engine = Qwen35Engine(
                modelID: modelReference,
                hardwareProfile: profile,
                cachePolicy: cachePolicy,
                snapshotStore: snapshotStore,
                watchdog: watchdog
            )
            Task {
                await engine.attachMemoryPressureWatchdog()
            }
            return engine
        }

        let engineFactory: TutorWorkspaceModel.EngineFactory = { preset, profile in
            makeEngine(preset.modelID, profile)
        }

        return TutorWorkspaceModel(
            memoryStore: memoryStore,
            ragPipeline: ragPipeline,
            engineFactory: engineFactory,
            customModelEngineFactory: makeEngine,
            codeVerifier: CodeSnippetVerifier(),
            hardwareProfile: hardwareProfile,
            watchdog: watchdog,
            persistenceWarning: persistenceWarning,
            modelCacheInspector: cacheInspector,
            modelDownloadService: downloadService
        )
    }

    private static func openPersistentOrFallbackDatabase() -> (EndymionDatabase, String?) {
        let appSupport = FileManager.default.urls(
            for: .applicationSupportDirectory,
            in: .userDomainMask
        ).first ?? FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/Application Support", isDirectory: true)

        let endymionDir = appSupport.appendingPathComponent("Endymion", isDirectory: true)
        let dbURL = endymionDir.appendingPathComponent("endymion.sqlite")

        do {
            try FileManager.default.createDirectory(at: endymionDir, withIntermediateDirectories: true)
            let db = try EndymionDatabase.open(atPath: dbURL.path)
            return (db, nil)
        } catch {
            // Fall back cleanly to an in-memory store and surface a visible warning banner so
            // the learner knows progress in this session will not be saved to disk.
            let warning = "Temporary in-memory mode: could not open \(dbURL.lastPathComponent) (\(error.localizedDescription)). Changes will not persist after quitting."
            return (try! EndymionDatabase.inMemory(), warning)
        }
    }
}
