import Foundation
import HuggingFace
import MLX
import MLXHuggingFace
import MLXLLM
import MLXLMCommon
import MLXVLM
import Tokenizers

/// Input configuration for a single-turn Milestone 0 hardware & inference smoke test.
public struct SmokeRunRequest: Sendable, Equatable {
    public var modelID: String
    public var instructions: String
    public var prompt: String
    public var maxTokens: Int
    public var temperature: Float
    public var disableThinking: Bool

    public init(
        modelID: String = HardwareProfile.smokeModelID,
        instructions: String = "You are Endymion, a concise cognitive tutor. Explain concepts clearly in plain words first, then name the technical term.",
        prompt: String = "In 2 short sentences, explain what CPU cache false sharing is and why it does not corrupt data.",
        maxTokens: Int = 160,
        temperature: Float = 0.2,
        disableThinking: Bool = true
    ) {
        self.modelID = modelID
        self.instructions = instructions
        self.prompt = prompt
        self.maxTokens = max(1, maxTokens)
        self.temperature = temperature
        self.disableThinking = disableThinking
    }
}

/// Telemetry and generated output captured from a smoke run.
public struct SmokeRunReport: Sendable, Equatable {
    public let modelID: String
    public let hardwareProfile: HardwareProfile
    public let answerText: String
    public let reasoningText: String
    public let promptTokens: Int
    public let generatedTokens: Int
    public let promptTokensPerSecond: Double
    public let generationTokensPerSecond: Double
    public let loadDurationSeconds: Double
    public let generateDurationSeconds: Double
    public let modelWeightBytes: Int
    public let activeMemoryBytes: Int
    public let cacheMemoryBytes: Int
    public let peakMemoryBytes: Int

    public var modelWeightMiB: Double { Double(modelWeightBytes) / Double(1 << 20) }
    public var activeMemoryMiB: Double { Double(activeMemoryBytes) / Double(1 << 20) }
    public var cacheMemoryMiB: Double { Double(cacheMemoryBytes) / Double(1 << 20) }
    public var peakMemoryMiB: Double { Double(peakMemoryBytes) / Double(1 << 20) }
}

/// Errors raised when resolving a model reference to either a local checkpoint directory
/// or a Hugging Face Hub repository identifier.
public enum ModelConfigurationError: LocalizedError, Equatable, Sendable {
    case emptyModelReference
    case localModelDirectoryNotFound(String)

    public var errorDescription: String? {
        switch self {
        case .emptyModelReference:
            return "Model reference must not be empty."
        case .localModelDirectoryNotFound(let path):
            return "Local model directory does not exist: '\(path)'."
        }
    }
}

/// Resolves a model reference string to `ModelConfiguration(directory:)` for local checkpoints
/// or `ModelConfiguration(id:)` for Hugging Face Hub repository identifiers.
public enum ModelConfigurationResolver {
    public static func resolve(
        _ reference: String,
        fileManager: FileManager = .default
    ) throws -> ModelConfiguration {
        let trimmed = reference.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            throw ModelConfigurationError.emptyModelReference
        }

        let candidatePath: String
        let looksLikeLocalPath: Bool

        if let parsedURL = URL(string: trimmed), parsedURL.isFileURL {
            candidatePath = parsedURL.standardizedFileURL.path
            looksLikeLocalPath = true
        } else if trimmed.hasPrefix("/")
            || trimmed.hasPrefix("./")
            || trimmed.hasPrefix("../")
            || trimmed.hasPrefix("~")
        {
            candidatePath = NSString(string: trimmed).expandingTildeInPath
            looksLikeLocalPath = true
        } else {
            candidatePath = trimmed
            looksLikeLocalPath = false
        }

        var isDirectory: ObjCBool = false
        if fileManager.fileExists(atPath: candidatePath, isDirectory: &isDirectory) {
            if isDirectory.boolValue {
                let resolvedURL = URL(fileURLWithPath: candidatePath, isDirectory: true).standardizedFileURL
                return ModelConfiguration(directory: resolvedURL)
            }
            if looksLikeLocalPath {
                throw ModelConfigurationError.localModelDirectoryNotFound(trimmed)
            }
        } else if looksLikeLocalPath {
            throw ModelConfigurationError.localModelDirectoryNotFound(trimmed)
        }

        return ModelConfiguration(id: trimmed)
    }
}

/// Runs a minimal MLX load + generation smoke test with explicit memory cap and telemetry.
public enum SmokeGenerator {
    public static func run(
        request: SmokeRunRequest = .init(),
        hardwareProfile: HardwareProfile = .detect(),
        onDownloadProgress: (@Sendable (Double) -> Void)? = nil,
        onChunk: (@Sendable (String) -> Void)? = nil
    ) async throws -> SmokeRunReport {
        // Apply hardware-aware Metal cache cap before loading weights.
        Memory.cacheLimit = hardwareProfile.mlxCacheLimitBytes
        Memory.peakMemory = 0

        let loadStart = ContinuousClock.now
        let configuration = try ModelConfigurationResolver.resolve(request.modelID)

        let progressHandlers = LoadProgressHandlers(
            download: { progress in
                onDownloadProgress?(progress.fractionCompleted)
            }
        )

        // Prefer LLMModelFactory so text-only tutoring skips vision encoder weights when supported.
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
        let loadElapsed = loadStart.duration(to: .now)
        let modelMemory = try await container.memory()

        let parameters = GenerateParameters(
            maxTokens: request.maxTokens,
            temperature: request.temperature
        )
        let additionalContext: [String: any Sendable]? = request.disableThinking
            ? ["enable_thinking": false]
            : nil

        let session = ChatSession(
            container,
            instructions: request.instructions,
            generateParameters: parameters,
            additionalContext: additionalContext
        )

        var answer = ""
        var reasoning = ""
        var completionInfo: GenerateCompletionInfo?

        let generateStart = ContinuousClock.now
        for try await event in session.streamDetails(to: request.prompt) {
            switch event {
            case .chunk(let text):
                answer += text
                onChunk?(text)
            case .reasoning(let text):
                reasoning += text
            case .info(let info):
                completionInfo = info
            case .toolCall, .rejectedToolCall, .steering:
                break
            }
        }
        let generateElapsed = generateStart.duration(to: .now)
        let memorySnapshot = Memory.snapshot()

        return SmokeRunReport(
            modelID: request.modelID,
            hardwareProfile: hardwareProfile,
            answerText: answer,
            reasoningText: reasoning,
            promptTokens: completionInfo?.promptTokenCount ?? 0,
            generatedTokens: completionInfo?.generationTokenCount ?? 0,
            promptTokensPerSecond: completionInfo?.promptTokensPerSecond ?? 0,
            generationTokensPerSecond: completionInfo?.tokensPerSecond ?? 0,
            loadDurationSeconds: durationSeconds(loadElapsed),
            generateDurationSeconds: durationSeconds(generateElapsed),
            modelWeightBytes: modelMemory.total,
            activeMemoryBytes: memorySnapshot.activeMemory,
            cacheMemoryBytes: memorySnapshot.cacheMemory,
            peakMemoryBytes: memorySnapshot.peakMemory
        )
    }

    private static func durationSeconds(_ duration: Duration) -> Double {
        let components = duration.components
        return Double(components.seconds) + Double(components.attoseconds) / 1e18
    }
}
