import Dispatch
import Foundation
import MLX
import Synchronization

/// Severity level emitted by macOS unified-memory pressure notifications.
public enum MemoryPressureLevel: Int, Sendable, Equatable, Hashable, Codable, Comparable, CaseIterable {
    case normal = 0
    case warning = 1
    case critical = 2

    public static func < (lhs: MemoryPressureLevel, rhs: MemoryPressureLevel) -> Bool {
        lhs.rawValue < rhs.rawValue
    }
}

/// Watches macOS unified-memory pressure (`DispatchSource.makeMemoryPressureSource`) so
/// Endymion releases Metal allocator buffers and compacts turn history before touching SSD swap.
///
/// Inject a custom `cacheClearer` (or leave `nil`) in headless unit tests so Metal GPU code
/// never runs during pure-Swift test execution.
public final class MemoryPressureWatchdog: Sendable {
    /// Production cache clearer that releases unused MLX Metal buffers.
    public static let mlxCacheClearer: @Sendable () -> Void = {
        Memory.clearCache()
    }

    private struct State {
        var source: (any DispatchSourceMemoryPressure)?
        var currentLevel: MemoryPressureLevel = .normal
        var observers: [(id: UUID, notifyOnRecovery: Bool, handler: @Sendable (MemoryPressureLevel) -> Void)] = []
        var lastCacheClearInstant: ContinuousClock.Instant?
    }

    private let queue: DispatchQueue
    private let cacheClearer: (@Sendable () -> Void)?
    private let onPressure: (@Sendable (MemoryPressureLevel) -> Void)?
    private let state = Mutex(State())

    /// Whether this watchdog has a configured buffer-cache clearer (e.g., ``mlxCacheClearer``).
    public var hasCacheClearer: Bool {
        cacheClearer != nil
    }

    /// Returns `true` if this watchdog invoked its `cacheClearer` within `window`, allowing
    /// downstream subscribers (such as ``Qwen35Engine``) to avoid redundant `Memory.clearCache()`
    /// storms when sharing one watchdog across engine and orchestrator.
    public func didClearCacheRecently(within window: Duration = .milliseconds(100)) -> Bool {
        state.withLock { state in
            guard let last = state.lastCacheClearInstant else { return false }
            return last.duration(to: .now) <= window
        }
    }

    /// Creates a memory-pressure watchdog.
    ///
    /// - Parameters:
    ///   - queue: Dispatch queue delivering OS memory-pressure events.
    ///   - cacheClearer: Optional closure invoked on `.warning` or `.critical` to release
    ///     buffer caches (pass ``mlxCacheClearer`` in live MLX runtimes; omit or inject a
    ///     pure-Swift spy in headless unit tests).
    ///   - onPressure: Optional primary callback invoked on `.warning` or `.critical`.
    public init(
        queue: DispatchQueue = DispatchQueue(
            label: "dev.endymion.inference.memory-pressure",
            qos: .utility
        ),
        cacheClearer: (@Sendable () -> Void)? = nil,
        onPressure: (@Sendable (MemoryPressureLevel) -> Void)? = nil
    ) {
        self.queue = queue
        self.cacheClearer = cacheClearer
        self.onPressure = onPressure
    }

    deinit {
        stop()
    }

    /// Most recently observed pressure level.
    public var currentLevel: MemoryPressureLevel {
        state.withLock { $0.currentLevel }
    }

    /// Whether the underlying `DispatchSource` is currently armed.
    public var isRunning: Bool {
        state.withLock { $0.source != nil }
    }

    /// Starts observing OS memory-pressure normal/warning/critical transitions (idempotent).
    public func start() {
        state.withLock { state in
            guard state.source == nil else { return }
            let source = DispatchSource.makeMemoryPressureSource(
                eventMask: [.normal, .warning, .critical],
                queue: queue
            )
            source.setEventHandler { [weak self, weak source] in
                guard let self, let source else { return }
                let flags = source.data
                let level: MemoryPressureLevel
                if flags.contains(.critical) {
                    level = .critical
                } else if flags.contains(.warning) {
                    level = .warning
                } else {
                    level = .normal
                }
                self.dispatchPressure(level)
            }
            // Resume inside the lock before storing so a concurrent `stop()` can never
            // cancel an unresumed DispatchSource (which traps on Darwin).
            source.resume()
            state.source = source
        }
    }

    /// Stops observing OS memory-pressure events and releases the `DispatchSource` (idempotent).
    public func stop() {
        let existing: (any DispatchSourceMemoryPressure)? = state.withLock { state in
            defer { state.source = nil }
            return state.source
        }
        existing?.cancel()
    }

    /// Registers an additional pressure observer and returns its cancellation token.
    ///
    /// - Parameters:
    ///   - id: Optional stable identifier for replacing/removing this observer.
    ///   - notifyOnRecovery: When `true`, also delivers `.normal` transitions so UI status
    ///     indicators clear after pressure subsides (`cacheClearer` and `onPressure` still run
    ///     strictly on `.warning` / `.critical`).
    @discardableResult
    public func addObserver(
        id: UUID = UUID(),
        notifyOnRecovery: Bool = false,
        _ handler: @escaping @Sendable (MemoryPressureLevel) -> Void
    ) -> UUID {
        state.withLock { state in
            state.observers.removeAll { $0.id == id }
            state.observers.append((id: id, notifyOnRecovery: notifyOnRecovery, handler: handler))
        }
        return id
    }

    /// Unregisters a previously added observer by token.
    public func removeObserver(_ id: UUID) {
        state.withLock { state in
            state.observers.removeAll { $0.id == id }
        }
    }

    /// Deterministically triggers a pressure transition for unit tests and diagnostics.
    ///
    /// On `.warning` or `.critical`, invokes `cacheClearer` (when configured) and delivers
    /// the level to `onPressure` and all registered observers. On `.normal`, records recovery
    /// without clearing caches or firing pressure callbacks.
    public func simulatePressure(_ level: MemoryPressureLevel) {
        dispatchPressure(level)
    }

    // MARK: - Private Dispatch

    private func dispatchPressure(_ level: MemoryPressureLevel) {
        let isElevated = (level == .warning || level == .critical)
        let observers: [@Sendable (MemoryPressureLevel) -> Void] = state.withLock { state in
            state.currentLevel = level
            if isElevated {
                return state.observers.map(\.handler)
            }
            return state.observers
                .filter(\.notifyOnRecovery)
                .map(\.handler)
        }

        if isElevated {
            if let cacheClearer {
                cacheClearer()
                state.withLock { $0.lastCacheClearInstant = .now }
            }
            onPressure?(level)
        }

        for observer in observers {
            observer(level)
        }
    }
}
