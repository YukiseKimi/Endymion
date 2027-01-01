import EndymionCore
import EndymionInference
import EndymionMemory
import EndymionRAG
import EndymionTools
import EndymionUI
import Foundation
import SwiftUI

/// Thin native macOS SwiftUI entry point wiring local SQLite persistence,
/// `RAGPipeline`, `MemoryPressureWatchdog`, and hardware-tuned `Qwen35Engine` presets.
@main
struct EndymionApp: App {
    @State private var workspaceModel: TutorWorkspaceModel

    init() {
        let model = Self.makeWorkspaceModel()
        self._workspaceModel = State(initialValue: model)
    }

    var body: some Scene {
        WindowGroup("Endymion") {
            EndymionRootView(model: workspaceModel)
                .frame(minWidth: 1_040, minHeight: 680)
        }

        Settings {
            LearnerSettingsView(model: workspaceModel)
        }
    }

    @MainActor
    private static func makeWorkspaceModel() -> TutorWorkspaceModel {
        let hardwareProfile = HardwareProfile.detect()
        let database = openPersistentOrFallbackDatabase()
        let memoryStore = MemoryStore(database: database)
        let ragPipeline = RAGPipeline(
            store: memoryStore,
            embedder: DeterministicHashEmbedder()
        )

        let watchdog = MemoryPressureWatchdog(
            cacheClearer: MemoryPressureWatchdog.mlxCacheClearer
        )
        watchdog.start()

        let cachePolicy = HybridCachePolicy.forProfile(hardwareProfile)
        let snapshotStore = PrefixSnapshotStore()

        let engineFactory: TutorWorkspaceModel.EngineFactory = { preset, profile in
            let engine = Qwen35Engine(
                modelID: preset.modelID,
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

        return TutorWorkspaceModel(
            memoryStore: memoryStore,
            ragPipeline: ragPipeline,
            engineFactory: engineFactory,
            codeVerifier: CodeSnippetVerifier(),
            hardwareProfile: hardwareProfile,
            watchdog: watchdog
        )
    }

    private static func openPersistentOrFallbackDatabase() -> EndymionDatabase {
        let appSupport = FileManager.default.urls(
            for: .applicationSupportDirectory,
            in: .userDomainMask
        ).first ?? FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/Application Support", isDirectory: true)

        let endymionDir = appSupport.appendingPathComponent("Endymion", isDirectory: true)
        let dbURL = endymionDir.appendingPathComponent("endymion.sqlite")

        do {
            try FileManager.default.createDirectory(at: endymionDir, withIntermediateDirectories: true)
            return try EndymionDatabase.open(atPath: dbURL.path)
        } catch {
            // Fall back cleanly to an in-memory store rather than trapping on startup.
            return try! EndymionDatabase.inMemory()
        }
    }
}
