import Foundation
import HuggingFace
import MLX
import MLXHuggingFace
import MLXLLM
import MLXLMCommon
import MLXVLM
import Tokenizers

/// Immutable, evaluated prefix cache snapshot safe to copy across turns without
/// ever mutating the snapshotted Gated DeltaNet recurrent states or KV tensors.
private final class EvaluatedPrefixSnapshot: @unchecked Sendable {
    let effectiveFingerprint: String
    let prefixTokens: [Int]
    let metadata: PrefixSnapshotMetadata
    private let snapshot: PromptCacheSnapshot

    init(
        effectiveFingerprint: String,
        prefixTokens: [Int],
        metadata: PrefixSnapshotMetadata,
        snapshot: PromptCacheSnapshot
    ) {
        eval(snapshot.cache)
        self.effectiveFingerprint = effectiveFingerprint
        self.prefixTokens = prefixTokens
        self.metadata = metadata
        self.snapshot = snapshot
    }

    /// Produces an isolated deep copy of all KVCache / MambaCache layers for one turn
    /// so generation mutations never alter the stored prefix snapshot.
    func makeWorkingCopy() -> (cache: [any KVCache], state: LMOutput.State?) {
        let copied = snapshot.cache.map { $0.copy() }
        return (copied, snapshot.state)
    }
}

private struct PreparedGenerationDispatch: Sendable {
    let stream: AsyncStream<Generation>
    let cachedPromptTokens: Int
    let prefixSnapshotReused: Bool
    let updatedInMemoryPrefix: EvaluatedPrefixSnapshot?
}

/// Errors raised by ``Qwen35Engine``.
public enum Qwen35EngineError: Error, LocalizedError, Sendable, Equatable {
    case emptyPrompt

    public var errorDescription: String? {
        switch self {
        case .emptyPrompt:
            return "Prepared prompt produced zero tokens for Qwen 3.5 inference."
        }
    }
}

/// MLX actor implementing ``InferenceEngine`` for the Qwen 3.5 model family.
///
/// Enforces:
/// - Hardware-aware `MLX.Memory.cacheLimit` before loading weights (512 MiB cap on 16 GB Macs).
/// - Asymmetric hybrid cache quantization via ``HybridCachePolicy`` (4-bit/8-bit full-attention
///   KV only; Gated DeltaNet `MambaCache` recurrent states kept in FP16/BF16).
/// - Immutable `.safetensors` static prefix snapshots persisted via ``PrefixSnapshotStore`` so
///   Turn 1+ and fresh sessions warm-start without mutating cached prefix tokens.
/// - Strict Qwen 3.5 tool-call validation (`ToolCallPolicy(recovery: .conservative, validation: .strict)`).
/// - Phase-gated `enable_thinking` and native `ThinkingBudgetProcessor` token ceilings.
/// - Memory-pressure cache clearing via ``MemoryPressureWatchdog``.
public actor Qwen35Engine: InferenceEngine {
    public let modelID: String
    public let hardwareProfile: HardwareProfile
    public let cachePolicy: HybridCachePolicy
    public let snapshotStore: PrefixSnapshotStore
    public let watchdog: MemoryPressureWatchdog

    private let onDownloadProgress: (@Sendable (Double) -> Void)?
    private let watchdogObserverID: UUID

    private var container: ModelContainer?
    private var inMemoryPrefix: EvaluatedPrefixSnapshot?

    public init(
        modelID: String? = nil,
        hardwareProfile: HardwareProfile = .detect(),
        cachePolicy: HybridCachePolicy? = nil,
        snapshotStore: PrefixSnapshotStore = PrefixSnapshotStore(),
        watchdog: MemoryPressureWatchdog? = nil,
        onDownloadProgress: (@Sendable (Double) -> Void)? = nil
    ) {
        self.modelID = modelID ?? hardwareProfile.defaultInteractiveModelID
        self.hardwareProfile = hardwareProfile
        self.cachePolicy = cachePolicy ?? HybridCachePolicy.forProfile(hardwareProfile)
        self.snapshotStore = snapshotStore
        self.watchdog = watchdog ?? MemoryPressureWatchdog(
            cacheClearer: MemoryPressureWatchdog.mlxCacheClearer
        )
        self.onDownloadProgress = onDownloadProgress
        self.watchdogObserverID = UUID()
    }

    deinit {
        watchdog.removeObserver(watchdogObserverID)
    }

    /// Computes the deterministic prefix snapshot key combining the immutable static prefix
    /// fingerprint and the declared tool schema fingerprint.
    public static func effectivePrefixFingerprint(
        staticPrefix: InferenceStaticPrefix,
        toolSpecs: [[String: any Sendable]],
        toolsFingerprintHex: String? = nil
    ) -> String {
        guard !toolSpecs.isEmpty else {
            return staticPrefix.fingerprintHex
        }
        let toolsHash = toolsFingerprintHex ?? InferenceTurnRequest(
            staticPrefix: staticPrefix,
            userTurnMessage: "",
            toolSpecs: toolSpecs
        ).toolsFingerprintHex
        return InferenceStaticPrefix.sha256Hex(of: "\(staticPrefix.fingerprintHex)|\(toolsHash)")
    }

    /// Starts observing the attached ``MemoryPressureWatchdog`` so OS pressure events
    /// automatically release in-memory prefix caches and Metal allocator buffers.
    public func attachMemoryPressureWatchdog() {
        watchdog.addObserver(id: watchdogObserverID) { [weak self] level in
            Task { [weak self] in
                await self?.handleMemoryPressure(level)
            }
        }
        watchdog.start()
    }

    /// Preloads model weights into unified memory under `hardwareProfile.mlxCacheLimitBytes`.
    public func preload() async throws {
        _ = try await ensureContainerLoaded()
    }

    /// Drops the in-RAM prefix snapshot cache while leaving `.safetensors` snapshots on disk.
    public func clearInMemoryPrefixCache() {
        inMemoryPrefix = nil
    }

    public func handleMemoryPressure(_ level: MemoryPressureLevel) async {
        guard level == .warning || level == .critical else { return }
        inMemoryPrefix = nil
        if container != nil {
            Memory.clearCache()
        }
    }

    public func generateTurn(
        _ request: InferenceTurnRequest,
        onChunk: (@Sendable (String) -> Void)?,
        onReasoning: (@Sendable (String) -> Void)?
    ) async throws -> InferenceTurnResponse {
        let loadedContainer = try await ensureContainerLoaded()
        let effectiveFingerprint = Self.effectivePrefixFingerprint(
            staticPrefix: request.staticPrefix,
            toolSpecs: request.toolSpecs,
            toolsFingerprintHex: request.toolsFingerprintHex
        )

        let modelID = self.modelID
        let hardwareProfile = self.hardwareProfile
        let cachePolicy = self.cachePolicy
        let snapshotStore = self.snapshotStore
        let existingInMemoryPrefix = self.inMemoryPrefix

        let dispatch = try await loadedContainer.perform { context -> PreparedGenerationDispatch in
            let toolsArg: [[String: any Sendable]]? = request.toolSpecs.isEmpty ? nil : request.toolSpecs
            let chatMessages = Self.buildMLXChatMessages(from: request)
            let additionalContext: [String: any Sendable] = [
                "enable_thinking": request.thinkingDirective.enabled
            ]

            let fullUserInput = UserInput(
                chat: chatMessages,
                tools: toolsArg,
                additionalContext: additionalContext
            )
            let preparedFull = try await context.processor.prepare(input: fullUserInput)
            let fullTokens = preparedFull.text.tokens.flattened().asArray(Int.self)
            guard !fullTokens.isEmpty else {
                throw Qwen35EngineError.emptyPrompt
            }

            let strictToolPolicy = ToolCallPolicy(recovery: .conservative, validation: .strict)
            let (effectiveMaxTokens, components) = Self.buildGenerationConfig(
                request: request,
                hardwareProfile: hardwareProfile,
                context: context
            )
            let generateParameters = try cachePolicy.makeGenerateParameters(
                maxTokens: effectiveMaxTokens,
                temperature: request.temperature,
                toolCallPolicy: strictToolPolicy
            )

            // Resolve or build the immutable static prefix snapshot without ever mutating prefix tokens.
            let prefixResolution = try await Self.resolveOrBuildPrefixCache(
                context: context,
                request: request,
                toolsArg: toolsArg,
                fullTokens: fullTokens,
                effectiveFingerprint: effectiveFingerprint,
                modelID: modelID,
                cachePolicy: cachePolicy,
                snapshotStore: snapshotStore,
                existingInMemoryPrefix: existingInMemoryPrefix,
                generateParameters: generateParameters
            )

            let generationInput: LMInput
            if prefixResolution.cachedTokenCount > 0,
               fullTokens.count > prefixResolution.cachedTokenCount
            {
                let suffixTokens = Array(fullTokens.dropFirst(prefixResolution.cachedTokenCount))
                generationInput = LMInput(tokens: MLXArray(suffixTokens))
            } else {
                generationInput = preparedFull
            }

            let stream = try MLXLMCommon.generate(
                input: generationInput,
                cache: prefixResolution.workingCache,
                state: prefixResolution.workingState,
                parameters: generateParameters,
                context: context,
                components: components,
                tools: toolsArg
            )

            return PreparedGenerationDispatch(
                stream: stream,
                cachedPromptTokens: prefixResolution.cachedTokenCount,
                prefixSnapshotReused: prefixResolution.reusedSnapshot,
                updatedInMemoryPrefix: prefixResolution.inMemoryPrefix
            )
        }

        if let updated = dispatch.updatedInMemoryPrefix {
            self.inMemoryPrefix = updated
        }

        var answerText = ""
        var reasoningText = ""
        var toolCalls: [InferenceToolCall] = []
        var rejectedToolCallErrors: [String] = []
        var completionInfo: GenerateCompletionInfo?

        for await event in dispatch.stream {
            switch event {
            case .chunk(let chunk):
                answerText += chunk
                onChunk?(chunk)
            case .reasoning(let reasoning):
                reasoningText += reasoning
                onReasoning?(reasoning)
            case .toolCall(let call):
                let callID = call.id ?? "call_\(UUID().uuidString.replacingOccurrences(of: "-", with: "").prefix(12))"
                let argumentsJSON = Self.encodeArgumentsJSON(call.function.arguments)
                toolCalls.append(
                    InferenceToolCall(
                        id: callID,
                        name: call.function.name,
                        argumentsJSON: argumentsJSON
                    )
                )
            case .rejectedToolCall(let rejection):
                rejectedToolCallErrors.append(Self.formatRejectedToolCall(rejection))
            case .info(let info):
                completionInfo = info
            case .steering:
                break
            }
        }

        let memorySnapshot = Memory.snapshot()
        let telemetry = InferenceTelemetry(
            promptTokens: completionInfo?.promptTokenCount ?? 0,
            cachedPromptTokens: dispatch.cachedPromptTokens,
            generatedTokens: completionInfo?.generationTokenCount ?? 0,
            promptTokensPerSecond: completionInfo?.promptTokensPerSecond ?? 0,
            generationTokensPerSecond: completionInfo?.tokensPerSecond ?? 0,
            peakMemoryBytes: memorySnapshot.peakMemory,
            prefixSnapshotReused: dispatch.prefixSnapshotReused
        )

        return InferenceTurnResponse(
            answerText: answerText,
            reasoningText: reasoningText,
            toolCalls: toolCalls,
            rejectedToolCallErrors: rejectedToolCallErrors,
            telemetry: telemetry
        )
    }

    // MARK: - Model Loading

    private func ensureContainerLoaded() async throws -> ModelContainer {
        if let container {
            return container
        }

        // Enforce hardware-aware MLX allocator cap before allocating weights.
        Memory.cacheLimit = hardwareProfile.mlxCacheLimitBytes
        Memory.peakMemory = 0

        let configuration = ModelConfiguration(id: modelID)
        let progressCallback = onDownloadProgress
        let progressHandlers = LoadProgressHandlers(
            download: { progress in
                progressCallback?(progress.fractionCompleted)
            }
        )

        // Prefer LLMModelFactory so text-only tutoring avoids loading vision encoders when supported.
        let loaded: ModelContainer
        do {
            loaded = try await LLMModelFactory.shared.loadContainer(
                from: #hubDownloader(),
                using: #huggingFaceTokenizerLoader(),
                configuration: configuration,
                progress: progressHandlers
            )
        } catch ModelFactoryError.unsupportedModelType, ModelFactoryError.unsupportedProcessorType {
            loaded = try await loadModelContainer(
                from: #hubDownloader(),
                using: #huggingFaceTokenizerLoader(),
                configuration: configuration,
                progress: progressHandlers
            )
        }

        self.container = loaded
        return loaded
    }

    // MARK: - Prefix Cache Resolution & Snapshotting

    private struct PrefixResolution {
        let workingCache: [any KVCache]?
        let workingState: LMOutput.State?
        let cachedTokenCount: Int
        let reusedSnapshot: Bool
        let inMemoryPrefix: EvaluatedPrefixSnapshot?
    }

    private static func resolveOrBuildPrefixCache(
        context: ModelContext,
        request: InferenceTurnRequest,
        toolsArg: [[String: any Sendable]]?,
        fullTokens: [Int],
        effectiveFingerprint: String,
        modelID: String,
        cachePolicy: HybridCachePolicy,
        snapshotStore: PrefixSnapshotStore,
        existingInMemoryPrefix: EvaluatedPrefixSnapshot?,
        generateParameters: GenerateParameters
    ) async throws -> PrefixResolution {
        // 1. Fast path: in-memory immutable prefix hit.
        if let cached = existingInMemoryPrefix,
           cached.effectiveFingerprint == effectiveFingerprint,
           !cached.prefixTokens.isEmpty,
           fullTokens.count > cached.prefixTokens.count,
           fullTokens.starts(with: cached.prefixTokens)
        {
            let copy = cached.makeWorkingCopy()
            return PrefixResolution(
                workingCache: copy.cache,
                workingState: copy.state,
                cachedTokenCount: cached.prefixTokens.count,
                reusedSnapshot: true,
                inMemoryPrefix: cached
            )
        }

        // 2. Warm disk path: validate sidecar metadata and restore `.safetensors` prefix snapshot.
        if let loadedFromDisk = try? snapshotStore.loadPromptCache(
            modelID: modelID,
            fingerprintHex: effectiveFingerprint,
            expectedAttentionKVBits: cachePolicy.attentionKVBits
        ) {
            let candidatePrefixTokens: [Int]
            if let savedTokens = loadedFromDisk.metadata.prefixTokenIDs, !savedTokens.isEmpty {
                candidatePrefixTokens = savedTokens
            } else {
                candidatePrefixTokens = try await computeInvariantPrefixTokens(
                    context: context,
                    staticPrefixText: request.staticPrefix.text,
                    toolsArg: toolsArg
                )
            }

            if !candidatePrefixTokens.isEmpty,
               candidatePrefixTokens.count == loadedFromDisk.metadata.tokenCount,
               fullTokens.count > candidatePrefixTokens.count,
               fullTokens.starts(with: candidatePrefixTokens)
            {
                let evaluated = EvaluatedPrefixSnapshot(
                    effectiveFingerprint: effectiveFingerprint,
                    prefixTokens: candidatePrefixTokens,
                    metadata: loadedFromDisk.metadata,
                    snapshot: loadedFromDisk.snapshot
                )
                let copy = evaluated.makeWorkingCopy()
                return PrefixResolution(
                    workingCache: copy.cache,
                    workingState: copy.state,
                    cachedTokenCount: candidatePrefixTokens.count,
                    reusedSnapshot: true,
                    inMemoryPrefix: evaluated
                )
            }
        }

        // 3. Cold build path: compute exact invariant prefix boundary, prefill prefix only,
        //    quantize ONLY full-attention KV layers, persist `.safetensors`, and continue.
        let prefixTokens = try await computeInvariantPrefixTokens(
            context: context,
            staticPrefixText: request.staticPrefix.text,
            toolsArg: toolsArg
        )

        guard !prefixTokens.isEmpty,
              fullTokens.count > prefixTokens.count,
              fullTokens.starts(with: prefixTokens)
        else {
            // Model template did not preserve a shared system prefix; fall back cleanly to cold prefill.
            return PrefixResolution(
                workingCache: nil,
                workingState: nil,
                cachedTokenCount: 0,
                reusedSnapshot: false,
                inMemoryPrefix: existingInMemoryPrefix
            )
        }

        var prefixCache = try context.model.newCache(parameters: generateParameters)
        let prefixLMInput = LMInput(tokens: MLXArray(prefixTokens))
        var prefixState: LMOutput.State? = nil

        switch try context.model.prepare(
            prefixLMInput,
            cache: prefixCache,
            state: nil,
            prefill: generateParameters.prefill
        ) {
        case .tokens(let remaining):
            if remaining.tokens.size > 0 {
                let output = withPreparedCache(prefixCache, lengths: remaining.sequenceLengths) {
                    context.model.nextTokenLogits(
                        remaining[text: .newAxis],
                        cache: prefixCache.isEmpty ? nil : prefixCache,
                        state: prefixState
                    )
                }
                prefixState = output.state
            }
        case .logits(let output):
            prefixState = output.state
        }

        _ = try cachePolicy.applyToAttentionLayersOnly(cache: &prefixCache)
        eval(prefixCache)

        let metadata = PrefixSnapshotMetadata(
            modelID: modelID,
            fingerprintHex: effectiveFingerprint,
            tokenCount: prefixTokens.count,
            createdAt: Date(),
            attentionKVBits: cachePolicy.attentionKVBits,
            prefixTokenIDs: prefixTokens
        )
        let persistedSnapshot = PromptCacheSnapshot(
            cache: prefixCache,
            metadata: [:],
            state: prefixState
        )
        // Best-effort atomic disk persistence; never fail generation if cache dir is read-only.
        _ = try? snapshotStore.save(snapshot: persistedSnapshot, metadata: metadata)

        let evaluated = EvaluatedPrefixSnapshot(
            effectiveFingerprint: effectiveFingerprint,
            prefixTokens: prefixTokens,
            metadata: metadata,
            snapshot: persistedSnapshot
        )
        let workingCopy = evaluated.makeWorkingCopy()

        return PrefixResolution(
            workingCache: workingCopy.cache,
            workingState: workingCopy.state,
            cachedTokenCount: prefixTokens.count,
            reusedSnapshot: false,
            inMemoryPrefix: evaluated
        )
    }

    /// Determines the exact invariant token prefix for `[system + tools]` by intersecting
    /// three disjoint probe renders across distinct user messages (with zero shared leading
    /// characters so BPE never includes probe text) and both `enable_thinking` states.
    private static func computeInvariantPrefixTokens(
        context: ModelContext,
        staticPrefixText: String,
        toolsArg: [[String: any Sendable]]?
    ) async throws -> [Int] {
        let probes: [(userText: String, enableThinking: Bool)] = [
            ("Alpha", false),
            ("99999", true),
            ("!", false)
        ]

        var sequences: [[Int]] = []
        sequences.reserveCapacity(probes.count)
        for probe in probes {
            let tokens = try await context.processor.prepare(
                input: UserInput(
                    chat: [
                        .system(staticPrefixText),
                        .user(probe.userText)
                    ],
                    tools: toolsArg,
                    additionalContext: ["enable_thinking": probe.enableThinking]
                )
            ).text.tokens.flattened().asArray(Int.self)
            sequences.append(tokens)
        }

        return PrefixTokenBoundary.longestCommonPrefix(sequences)
    }

    // MARK: - Thinking Budget & Message Conversion Helpers

    private static func buildGenerationConfig(
        request: InferenceTurnRequest,
        hardwareProfile: HardwareProfile,
        context: ModelContext
    ) -> (maxTokens: Int, components: GenerationComponents) {
        guard request.thinkingDirective.enabled else {
            return (request.maxTokens, GenerationComponents())
        }

        let cappedThinking = min(
            max(1, request.thinkingDirective.maxTokens),
            max(1, hardwareProfile.maxThinkingTokens)
        )
        let answerReserve = min(request.maxTokens, 64)
        let totalMaxTokens = request.maxTokens + cappedThinking + 32

        guard let reasoningConfig = context.configuration.reasoningConfig else {
            return (totalMaxTokens, GenerationComponents())
        }

        do {
            let budgetConfig = try ThinkingBudgetConfiguration(
                maximumTokenCount: cappedThinking,
                minimumAnswerTokenCount: answerReserve
            )
            let components = try GenerationComponents().applyingThinkingBudget(
                budgetConfig,
                reasoning: reasoningConfig,
                tokenizer: context.tokenizer
            )
            return (totalMaxTokens, components)
        } catch {
            // Non-Qwen checkpoints without a validated budget transition fall back cleanly.
            return (totalMaxTokens, GenerationComponents())
        }
    }

    private static func buildMLXChatMessages(from request: InferenceTurnRequest) -> [Chat.Message] {
        var messages: [Chat.Message] = [
            .system(request.staticPrefix.text)
        ]
        messages.reserveCapacity(request.conversationHistory.count + 2)

        for message in request.conversationHistory {
            switch message.role {
            case .system:
                // Never duplicate the immutable system prefix if history already omitted it.
                messages.append(.system(message.content))
            case .user:
                messages.append(.user(message.content))
            case .assistant:
                if message.toolCalls.isEmpty {
                    messages.append(.assistant(message.content))
                } else {
                    let mlxCalls = message.toolCalls.map { call -> ToolCall in
                        let args = decodeArgumentsJSON(call.argumentsJSON)
                        return ToolCall(
                            function: .init(name: call.name, arguments: args),
                            id: call.id
                        )
                    }
                    messages.append(.assistant(message.content, toolCalls: mlxCalls))
                }
            case .tool:
                messages.append(
                    .tool(message.content, id: message.toolCallID, name: message.toolName)
                )
            }
        }

        if !request.userTurnMessage.isEmpty {
            messages.append(.user(request.userTurnMessage))
        }

        return messages
    }

    private static func encodeArgumentsJSON(_ arguments: [String: JSONValue]) -> String {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        if let data = try? encoder.encode(arguments),
           let json = String(data: data, encoding: .utf8)
        {
            return json
        }
        return "{}"
    }

    private static func decodeArgumentsJSON(_ json: String) -> [String: JSONValue] {
        guard let data = json.data(using: .utf8),
              let decoded = try? JSONDecoder().decode([String: JSONValue].self, from: data)
        else {
            return [:]
        }
        return decoded
    }

    private static func formatRejectedToolCall(_ rejection: RejectedToolCall) -> String {
        let namePart = rejection.toolName.map { " '\($0)'" } ?? ""
        let detailPart = rejection.detail.map { ": \($0)" } ?? "."
        return "Rejected tool call\(namePart) (\(rejection.reason.rawValue))\(detailPart)"
    }
}
