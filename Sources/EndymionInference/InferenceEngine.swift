import CryptoKit
import Foundation

/// Speaker role for messages passed across the pure-Swift ``InferenceEngine`` boundary.
public enum InferenceRole: String, Sendable, Codable, Equatable, Hashable, CaseIterable {
    case system
    case user
    case assistant
    case tool
}

/// Structured tool invocation returned by an ``InferenceEngine`` or replayed in turn history.
public struct InferenceToolCall: Sendable, Codable, Equatable, Hashable {
    public let id: String
    public let name: String
    public let argumentsJSON: String

    public init(id: String, name: String, argumentsJSON: String) {
        self.id = id
        self.name = name
        self.argumentsJSON = argumentsJSON
    }
}

/// Pure-Swift conversation message independent of `mlx-swift-lm` types.
public struct InferenceMessage: Sendable, Codable, Equatable, Hashable {
    public let role: InferenceRole
    public let content: String
    public let toolCalls: [InferenceToolCall]
    public let toolCallID: String?
    public let toolName: String?

    public init(
        role: InferenceRole,
        content: String,
        toolCalls: [InferenceToolCall] = [],
        toolCallID: String? = nil,
        toolName: String? = nil
    ) {
        self.role = role
        self.content = content
        self.toolCalls = toolCalls
        self.toolCallID = toolCallID
        self.toolName = toolName
    }

    public static func system(_ content: String) -> InferenceMessage {
        InferenceMessage(role: .system, content: content)
    }

    public static func user(_ content: String) -> InferenceMessage {
        InferenceMessage(role: .user, content: content)
    }

    public static func assistant(
        _ content: String,
        toolCalls: [InferenceToolCall] = []
    ) -> InferenceMessage {
        InferenceMessage(role: .assistant, content: content, toolCalls: toolCalls)
    }

    public static func tool(
        _ content: String,
        toolCallID: String? = nil,
        toolName: String? = nil
    ) -> InferenceMessage {
        InferenceMessage(
            role: .tool,
            content: content,
            toolCallID: toolCallID,
            toolName: toolName
        )
    }
}

/// Immutable system prompt prefix and its lowercase SHA-256 hex fingerprint.
///
/// Mirrors `EndymionPedagogy.StaticPrefix` without coupling `EndymionInference` to
/// pedagogy types so the inference boundary stays clean and reusable.
public struct InferenceStaticPrefix: Sendable, Codable, Equatable, Hashable {
    public let text: String
    public let fingerprintHex: String

    public init(text: String, fingerprintHex: String) {
        self.text = text
        self.fingerprintHex = fingerprintHex
    }

    public init(text: String) {
        self.text = text
        self.fingerprintHex = Self.sha256Hex(of: text)
    }

    public static func sha256Hex(of string: String) -> String {
        let digest = SHA256.hash(data: Data(string.utf8))
        return digest.map { String(format: "%02x", $0) }.joined()
    }
}

/// Phase-gated internal reasoning directive passed to an ``InferenceEngine``.
public struct InferenceThinkingDirective: Sendable, Codable, Equatable, Hashable {
    public let enabled: Bool
    public let maxTokens: Int
    public let reason: String

    public init(enabled: Bool, maxTokens: Int, reason: String) {
        self.enabled = enabled
        self.maxTokens = enabled ? max(maxTokens, 1) : 0
        self.reason = reason
    }

    public static func disabled(reason: String = "Disabled") -> InferenceThinkingDirective {
        InferenceThinkingDirective(enabled: false, maxTokens: 0, reason: reason)
    }
}

/// Complete request for one model generation step across the ``InferenceEngine`` boundary.
public struct InferenceTurnRequest: Sendable {
    public let staticPrefix: InferenceStaticPrefix
    public let conversationHistory: [InferenceMessage]
    public let userTurnMessage: String
    public let toolSpecs: [[String: any Sendable]]
    public let thinkingDirective: InferenceThinkingDirective
    public let maxTokens: Int
    public let temperature: Float

    public init(
        staticPrefix: InferenceStaticPrefix,
        conversationHistory: [InferenceMessage] = [],
        userTurnMessage: String,
        toolSpecs: [[String: any Sendable]] = [],
        thinkingDirective: InferenceThinkingDirective = .disabled(),
        maxTokens: Int = 768,
        temperature: Float = 0.4
    ) {
        self.staticPrefix = staticPrefix
        self.conversationHistory = conversationHistory
        self.userTurnMessage = userTurnMessage
        self.toolSpecs = toolSpecs
        self.thinkingDirective = thinkingDirective
        self.maxTokens = max(1, maxTokens)
        self.temperature = temperature
    }

    /// Declared function names extracted from `toolSpecs` in order.
    public var toolNames: [String] {
        toolSpecs.compactMap { spec in
            guard let function = spec["function"] as? [String: any Sendable] else {
                return nil
            }
            return function["name"] as? String
        }
    }

    /// Deterministic lowercase SHA-256 fingerprint of `toolSpecs` for prefix-cache keying.
    public var toolsFingerprintHex: String {
        guard !toolSpecs.isEmpty else {
            return InferenceStaticPrefix.sha256Hex(of: "[]")
        }
        let bridged: [[String: Any]] = toolSpecs.map { dict in
            dict.mapValues { $0 as Any }
        }
        if JSONSerialization.isValidJSONObject(bridged),
           let data = try? JSONSerialization.data(
               withJSONObject: bridged,
               options: [.sortedKeys, .withoutEscapingSlashes]
           ),
           let json = String(data: data, encoding: .utf8)
        {
            return InferenceStaticPrefix.sha256Hex(of: json)
        }
        return InferenceStaticPrefix.sha256Hex(of: toolNames.sorted().joined(separator: ","))
    }
}

/// Performance, cache-reuse, and memory telemetry recorded for one model generation step.
public struct InferenceTelemetry: Sendable, Codable, Equatable {
    public let promptTokens: Int
    public let cachedPromptTokens: Int
    public let generatedTokens: Int
    public let promptTokensPerSecond: Double
    public let generationTokensPerSecond: Double
    public let peakMemoryBytes: Int
    public let prefixSnapshotReused: Bool

    public static let zero = InferenceTelemetry(
        promptTokens: 0,
        cachedPromptTokens: 0,
        generatedTokens: 0,
        promptTokensPerSecond: 0,
        generationTokensPerSecond: 0,
        peakMemoryBytes: 0,
        prefixSnapshotReused: false
    )

    public init(
        promptTokens: Int,
        cachedPromptTokens: Int,
        generatedTokens: Int,
        promptTokensPerSecond: Double,
        generationTokensPerSecond: Double,
        peakMemoryBytes: Int,
        prefixSnapshotReused: Bool
    ) {
        self.promptTokens = max(0, promptTokens)
        self.cachedPromptTokens = max(0, cachedPromptTokens)
        self.generatedTokens = max(0, generatedTokens)
        self.promptTokensPerSecond = promptTokensPerSecond.isFinite ? max(0, promptTokensPerSecond) : 0
        self.generationTokensPerSecond = generationTokensPerSecond.isFinite ? max(0, generationTokensPerSecond) : 0
        self.peakMemoryBytes = max(0, peakMemoryBytes)
        self.prefixSnapshotReused = prefixSnapshotReused
    }

    public var peakMemoryMiB: Double {
        Double(peakMemoryBytes) / Double(1 << 20)
    }
}

/// Output of one model generation step, including answer text, separated reasoning,
/// validated tool calls, strict-parser rejections, and telemetry.
public struct InferenceTurnResponse: Sendable, Codable, Equatable {
    public let answerText: String
    public let reasoningText: String
    public let toolCalls: [InferenceToolCall]
    public let rejectedToolCallErrors: [String]
    public let telemetry: InferenceTelemetry

    public init(
        answerText: String,
        reasoningText: String = "",
        toolCalls: [InferenceToolCall] = [],
        rejectedToolCallErrors: [String] = [],
        telemetry: InferenceTelemetry = .zero
    ) {
        self.answerText = answerText
        self.reasoningText = reasoningText
        self.toolCalls = toolCalls
        self.rejectedToolCallErrors = rejectedToolCallErrors
        self.telemetry = telemetry
    }
}

/// Pure-Swift inference boundary decoupling `EndymionCore` orchestration and unit tests
/// from `mlx-swift-lm` weights and Metal shaders.
public protocol InferenceEngine: Sendable {
    func generateTurn(
        _ request: InferenceTurnRequest,
        onChunk: (@Sendable (String) -> Void)?,
        onReasoning: (@Sendable (String) -> Void)?
    ) async throws -> InferenceTurnResponse

    func handleMemoryPressure(_ level: MemoryPressureLevel) async

    /// Releases loaded model weights and in-memory caches when switching models or shutting down.
    func unload() async
}

extension InferenceEngine {
    public func generateTurn(_ request: InferenceTurnRequest) async throws -> InferenceTurnResponse {
        try await generateTurn(request, onChunk: nil, onReasoning: nil)
    }

    public func unload() async {}
}
