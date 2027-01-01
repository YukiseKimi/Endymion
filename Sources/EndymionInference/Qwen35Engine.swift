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
        if let state = snapshot.state {
            let stateArrays = Self.extractStateArrays(from: state)
            if !stateArrays.isEmpty {
                eval(stateArrays)
            }
        }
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

    private static func extractStateArrays(from state: LMOutput.State) -> [MLXArray] {
        var arrays: [MLXArray] = []
        for child in Mirror(reflecting: state).children {
            if let dictionary = child.value as? [String: Any] {
                for value in dictionary.values {
                    if let array = value as? MLXArray {
                        arrays.append(array)
                    }
                }
            }
        }
        return arrays
    }
}

private struct PreparedGenerationDispatch: Sendable {
    let stream: AsyncStream<Generation>
    let generationTask: Task<Void, Never>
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
/// - Coalesced single-flight model loading and FIFO-serialized GPU turn generation.
/// - Deterministic GPU task cancellation + join (`generateTask`) before releasing generation locks.
/// - Asymmetric hybrid cache quantization via ``HybridCachePolicy`` (4-bit/8-bit full-attention
///   KV only; Gated DeltaNet `MambaCache` recurrent states kept in FP16/BF16).
/// - Immutable `.safetensors` static prefix snapshots persisted via ``PrefixSnapshotStore`` with
///   strict layer-count, topology, group-size, and offset validation on reload.
/// - Strict Qwen 3.5 tool-call validation (`ToolCallPolicy(recovery: .conservative, validation: .strict)`).
/// - Phase-gated `enable_thinking` and native `ThinkingBudgetProcessor` token ceilings.
/// - Epoch-guarded memory-pressure cache eviction via ``MemoryPressureWatchdog``.
public actor Qwen35Engine: InferenceEngine {
    public let modelID: String
    public let hardwareProfile: HardwareProfile
    public let cachePolicy: HybridCachePolicy
    public let snapshotStore: PrefixSnapshotStore
    public let watchdog: MemoryPressureWatchdog

    private let onDownloadProgress: (@Sendable (Double) -> Void)?
    private let watchdogObserverID: UUID

    private var container: ModelContainer?
    private var loadingTask: Task<ModelContainer, Error>?
    private var inMemoryPrefix: EvaluatedPrefixSnapshot?
    private var pressureEpoch: UInt64 = 0
    private var unloadEpoch: UInt64 = 0

    // FIFO serialization gate preventing overlapping GPU decodes on the same ModelContext.
    private enum GenerationWaiterContinuation {
        case throwing(CheckedContinuation<Void, Error>)
        case nonThrowing(CheckedContinuation<Void, Never>)

        func resume() {
            switch self {
            case .throwing(let continuation):
                continuation.resume()
            case .nonThrowing(let continuation):
                continuation.resume()
            }
        }

        func cancel() {
            switch self {
            case .throwing(let continuation):
                continuation.resume(throwing: CancellationError())
            case .nonThrowing(let continuation):
                continuation.resume()
            }
        }
    }

    private var isGenerating: Bool = false
    private var generationWaiters: [(id: UUID, continuation: GenerationWaiterContinuation)] = []
    private var pendingGenerationWaiters: Set<UUID> = []
    private var cancelledGenerationWaiters: Set<UUID> = []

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
    /// fingerprint, declared tool schema fingerprint, and hybrid cache quantization tag.
    public static func effectivePrefixFingerprint(
        staticPrefix: InferenceStaticPrefix,
        toolSpecs: [[String: any Sendable]],
        toolsFingerprintHex: String? = nil,
        cachePolicy: HybridCachePolicy? = nil
    ) -> String {
        let quantizationTag = cachePolicy?.quantizationTag ?? "default"
        let toolsHash: String
        if toolSpecs.isEmpty {
            toolsHash = "none"
        } else {
            toolsHash = toolsFingerprintHex ?? InferenceTurnRequest(
                staticPrefix: staticPrefix,
                userTurnMessage: "",
                toolSpecs: toolSpecs
            ).toolsFingerprintHex
        }
        return InferenceStaticPrefix.sha256Hex(
            of: "\(staticPrefix.fingerprintHex)|\(toolsHash)|\(quantizationTag)"
        )
    }

    /// Starts observing the attached ``MemoryPressureWatchdog`` so OS pressure events
    /// automatically release in-memory prefix caches and Metal allocator buffers.
    public func attachMemoryPressureWatchdog() {
        watchdog.addObserver(id: watchdogObserverID) { [weak self] level in
            Task { [weak self] in
                await self?.handlePressureInternal(level, invokedFromWatchdog: true)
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
        pressureEpoch &+= 1
        inMemoryPrefix = nil
    }

    /// Waits for any in-flight generation to complete, cancels any pending model load,
    /// releases loaded weights and in-memory prefix caches, and clears MLX Metal caches.
    public func unload() async {
        unloadEpoch &+= 1
        let earlyPendingLoad = loadingTask
        earlyPendingLoad?.cancel()

        await acquireGenerationSlotForUnload()
        defer { releaseGenerationSlot() }

        pressureEpoch &+= 1
        unloadEpoch &+= 1
        let hadResources = (container != nil) || (inMemoryPrefix != nil) || (earlyPendingLoad != nil) || (loadingTask != nil)
        inMemoryPrefix = nil

        if let pendingLoad = loadingTask {
            pendingLoad.cancel()
            loadingTask = nil
            _ = try? await pendingLoad.value
        } else if let earlyPendingLoad {
            _ = try? await earlyPendingLoad.value
        }

        unloadEpoch &+= 1
        container = nil
        inMemoryPrefix = nil
        if hadResources {
            Memory.clearCache()
        }
    }

    public func handleMemoryPressure(_ level: MemoryPressureLevel) async {
        await handlePressureInternal(level, invokedFromWatchdog: false)
    }

    private func handlePressureInternal(
        _ level: MemoryPressureLevel,
        invokedFromWatchdog: Bool
    ) async {
        guard level == .warning || level == .critical else { return }
        pressureEpoch &+= 1
        inMemoryPrefix = nil

        // Avoid redundant Memory.clearCache() storms when sharing one watchdog that already cleared.
        guard container != nil else { return }
        if invokedFromWatchdog && watchdog.hasCacheClearer {
            return
        }
        if watchdog.didClearCacheRecently() {
            return
        }
        Memory.clearCache()
    }

    public func generateTurn(
        _ request: InferenceTurnRequest,
        onChunk: (@Sendable (String) -> Void)?,
        onReasoning: (@Sendable (String) -> Void)?
    ) async throws -> InferenceTurnResponse {
        try await acquireGenerationSlot()
        defer { releaseGenerationSlot() }
        try Task.checkCancellation()

        let loadedContainer = try await ensureContainerLoaded()
        try Task.checkCancellation()

        let effectiveFingerprint = Self.effectivePrefixFingerprint(
            staticPrefix: request.staticPrefix,
            toolSpecs: request.toolSpecs,
            toolsFingerprintHex: request.toolsFingerprintHex,
            cachePolicy: cachePolicy
        )

        let modelID = self.modelID
        let hardwareProfile = self.hardwareProfile
        let cachePolicy = self.cachePolicy
        let snapshotStore = self.snapshotStore
        let existingInMemoryPrefix = self.inMemoryPrefix
        let prefillPressureEpoch = self.pressureEpoch

        let dispatch = try await loadedContainer.perform { context -> PreparedGenerationDispatch in
            try Task.checkCancellation()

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

            let reasoningPrimedInside: Bool = if let reasoningConfig = context.configuration.reasoningConfig {
                ReasoningEventEmitter.promptEndsInsideReasoning(
                    promptTokens: fullTokens,
                    config: reasoningConfig,
                    tokenizer: context.tokenizer
                )
            } else {
                false
            }

            let stream: AsyncStream<Generation>
            let generationTask: Task<Void, Never>

            if let diffusionModel = context.model as? any BlockDiffusionLanguageModel {
                let iterator = try BlockDiffusionTokenIterator(
                    input: generationInput,
                    model: diffusionModel,
                    cache: prefixResolution.workingCache,
                    parameters: generateParameters,
                    components: components
                )
                (stream, generationTask) = MLXLMCommon.generateTask(
                    promptTokenCount: generationInput.text.tokens.size,
                    modelConfiguration: context.configuration,
                    tokenizer: context.tokenizer,
                    iterator: iterator,
                    tools: toolsArg,
                    toolCallPolicy: generateParameters.toolCallPolicy,
                    reasoningPrimedInside: reasoningPrimedInside
                )
            } else {
                let iterator = try TokenIterator(
                    input: generationInput,
                    model: context.model,
                    cache: prefixResolution.workingCache,
                    state: prefixResolution.workingState,
                    parameters: generateParameters,
                    components: components
                )
                (stream, generationTask) = MLXLMCommon.generateTask(
                    promptTokenCount: generationInput.text.tokens.size,
                    modelConfiguration: context.configuration,
                    tokenizer: context.tokenizer,
                    iterator: iterator,
                    tools: toolsArg,
                    toolCallPolicy: generateParameters.toolCallPolicy,
                    reasoningPrimedInside: reasoningPrimedInside
                )
            }

            return PreparedGenerationDispatch(
                stream: stream,
                generationTask: generationTask,
                cachedPromptTokens: prefixResolution.cachedTokenCount,
                prefixSnapshotReused: prefixResolution.reusedSnapshot,
                updatedInMemoryPrefix: prefixResolution.inMemoryPrefix
            )
        }

        // Only cache the built/loaded prefix if memory pressure did not fire during prefill.
        if let updated = dispatch.updatedInMemoryPrefix,
           self.pressureEpoch == prefillPressureEpoch
        {
            self.inMemoryPrefix = updated
        }

        var answerText = ""
        var reasoningText = ""
        var toolCalls: [InferenceToolCall] = []
        var rejectedToolCallErrors: [String] = []
        var completionInfo: GenerateCompletionInfo?
        var cancelledDuringStream = false

        let gpuTask = dispatch.generationTask
        await withTaskCancellationHandler {
            for await event in dispatch.stream {
                if Task.isCancelled {
                    cancelledDuringStream = true
                    gpuTask.cancel()
                    break
                }
                switch event {
                case .chunk(let chunk):
                    answerText += chunk
                    onChunk?(chunk)
                case .reasoning(let reasoning):
                    reasoningText += reasoning
                    onReasoning?(reasoning)
                case .toolCall(let call):
                    let callID = call.id
                        ?? "call_\(UUID().uuidString.replacingOccurrences(of: "-", with: "").prefix(12))"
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
        } onCancel: {
            gpuTask.cancel()
        }

        // Always wait for the background GPU task to exit cleanly before releasing the generation gate.
        if cancelledDuringStream || Task.isCancelled {
            gpuTask.cancel()
            await gpuTask.value
            throw CancellationError()
        }
        await gpuTask.value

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

    // MARK: - FIFO Generation Gate

    private func acquireGenerationSlot() async throws {
        try Task.checkCancellation()
        if !isGenerating {
            isGenerating = true
            return
        }

        let waiterID = UUID()
        pendingGenerationWaiters.insert(waiterID)
        defer {
            pendingGenerationWaiters.remove(waiterID)
            cancelledGenerationWaiters.remove(waiterID)
        }

        try await withTaskCancellationHandler {
            try await self.waitForGenerationSlot(id: waiterID)
        } onCancel: {
            Task { [weak self] in
                await self?.cancelGenerationWaiter(id: waiterID)
            }
        }
    }

    private func acquireGenerationSlotForUnload() async {
        if !isGenerating {
            isGenerating = true
            return
        }
        let waiterID = UUID()
        await withCheckedContinuation { (continuation: CheckedContinuation<Void, Never>) in
            if !isGenerating {
                isGenerating = true
                continuation.resume()
            } else {
                generationWaiters.append((id: waiterID, continuation: .nonThrowing(continuation)))
            }
        }
    }

    private func waitForGenerationSlot(id waiterID: UUID) async throws {
        try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, Error>) in
            if cancelledGenerationWaiters.remove(waiterID) != nil || Task.isCancelled {
                pendingGenerationWaiters.remove(waiterID)
                continuation.resume(throwing: CancellationError())
                return
            }
            if !isGenerating {
                isGenerating = true
                pendingGenerationWaiters.remove(waiterID)
                continuation.resume()
            } else {
                generationWaiters.append((id: waiterID, continuation: .throwing(continuation)))
            }
        }
    }

    private func cancelGenerationWaiter(id waiterID: UUID) {
        if let index = generationWaiters.firstIndex(where: { $0.id == waiterID }) {
            let waiter = generationWaiters.remove(at: index)
            pendingGenerationWaiters.remove(waiterID)
            waiter.continuation.cancel()
        } else if pendingGenerationWaiters.contains(waiterID) {
            cancelledGenerationWaiters.insert(waiterID)
        }
    }

    private func releaseGenerationSlot() {
        if !generationWaiters.isEmpty {
            let next = generationWaiters.removeFirst()
            pendingGenerationWaiters.remove(next.id)
            next.continuation.resume()
            return
        }
        isGenerating = false
    }

    // MARK: - Coalesced Single-Flight Model Loading

    private func ensureContainerLoaded() async throws -> ModelContainer {
        if let container {
            return container
        }
        if let existingTask = loadingTask {
            let startUnloadEpoch = self.unloadEpoch
            let loaded = try await existingTask.value
            guard self.unloadEpoch == startUnloadEpoch else {
                throw CancellationError()
            }
            return loaded
        }

        let startUnloadEpoch = self.unloadEpoch
        let modelID = self.modelID
        let cacheLimitBytes = self.hardwareProfile.mlxCacheLimitBytes
        let progressCallback = self.onDownloadProgress

        let task = Task<ModelContainer, Error> {
            // Enforce hardware-aware MLX allocator cap before allocating weights.
            Memory.cacheLimit = cacheLimitBytes
            Memory.peakMemory = 0

            let configuration = try ModelConfigurationResolver.resolve(modelID)
            let progressHandlers = LoadProgressHandlers(
                download: { progress in
                    progressCallback?(progress.fractionCompleted)
                }
            )

            // Prefer LLMModelFactory so text-only tutoring avoids loading vision encoders when supported.
            do {
                return try await LLMModelFactory.shared.loadContainer(
                    from: #hubDownloader(),
                    using: #huggingFaceTokenizerLoader(),
                    configuration: configuration,
                    progress: progressHandlers
                )
            } catch ModelFactoryError.unsupportedModelType, ModelFactoryError.unsupportedProcessorType {
                return try await loadModelContainer(
                    from: #hubDownloader(),
                    using: #huggingFaceTokenizerLoader(),
                    configuration: configuration,
                    progress: progressHandlers
                )
            }
        }

        self.loadingTask = task
        do {
            let loaded = try await task.value
            if self.loadingTask == task {
                self.loadingTask = nil
            }
            // Guard against a concurrent `unload()` completing while weights were loading;
            // intentionally does NOT check `pressureEpoch` so a `.warning` during load does not discard weights.
            guard self.unloadEpoch == startUnloadEpoch else {
                Memory.clearCache()
                throw CancellationError()
            }
            self.container = loaded
            return loaded
        } catch {
            if self.loadingTask == task {
                self.loadingTask = nil
            }
            throw error
        }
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
        let expectedLayerCount = (try? context.model.newCache(parameters: generateParameters).count) ?? 0

        // 1. Fast path: in-memory immutable prefix hit (validated against current model topology).
        if let cached = existingInMemoryPrefix,
           cached.effectiveFingerprint == effectiveFingerprint,
           !cached.prefixTokens.isEmpty,
           fullTokens.count > cached.prefixTokens.count,
           fullTokens.starts(with: cached.prefixTokens)
        {
            let copy = cached.makeWorkingCopy()
            if expectedLayerCount == 0
                || (try? cachePolicy.validateLoadedPrefixCache(
                    copy.cache,
                    expectedLayerCount: expectedLayerCount,
                    expectedTokenCount: cached.prefixTokens.count
                )) != nil
            {
                return PrefixResolution(
                    workingCache: copy.cache,
                    workingState: copy.state,
                    cachedTokenCount: cached.prefixTokens.count,
                    reusedSnapshot: true,
                    inMemoryPrefix: cached
                )
            }
        }

        // 2. Warm disk path: validate sidecar/embedded metadata AND reloaded topology/offsets.
        let bitsExpectation = KVBitsExpectation.exact(cachePolicy.attentionKVBits)
        if let loadedFromDisk = try? snapshotStore.loadPromptCache(
            modelID: modelID,
            fingerprintHex: effectiveFingerprint,
            expectedAttentionKVBits: bitsExpectation,
            expectedKVGroupSize: cachePolicy.kvGroupSize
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

            let tokensValid = !candidatePrefixTokens.isEmpty
                && candidatePrefixTokens.count == loadedFromDisk.metadata.tokenCount
                && fullTokens.count > candidatePrefixTokens.count
                && fullTokens.starts(with: candidatePrefixTokens)

            if tokensValid,
               expectedLayerCount > 0,
               (try? cachePolicy.validateLoadedPrefixCache(
                   loadedFromDisk.snapshot.cache,
                   expectedLayerCount: expectedLayerCount,
                   expectedTokenCount: candidatePrefixTokens.count
               )) != nil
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
            kvGroupSize: cachePolicy.kvGroupSize,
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
