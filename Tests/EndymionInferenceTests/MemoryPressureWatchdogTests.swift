import Foundation
import Synchronization
import Testing
@testable import EndymionInference

@Suite("MemoryPressureWatchdog", .timeLimit(.minutes(1)))
struct MemoryPressureWatchdogTests {
    @Test("Warning and critical pressure events invoke cacheClearer, onPressure, and registered observers")
    func warningAndCriticalTriggerCallbacksAndCacheClear() {
        let clearCount = Mutex(0)
        let primaryEvents = Mutex<[MemoryPressureLevel]>([])
        let observerEvents = Mutex<[MemoryPressureLevel]>([])

        let watchdog = MemoryPressureWatchdog(
            cacheClearer: {
                clearCount.withLock { $0 += 1 }
            },
            onPressure: { level in
                primaryEvents.withLock { $0.append(level) }
            }
        )
        let observerID = watchdog.addObserver { level in
            observerEvents.withLock { $0.append(level) }
        }
        defer { watchdog.removeObserver(observerID) }

        #expect(watchdog.currentLevel == .normal)

        watchdog.simulatePressure(.warning)
        #expect(watchdog.currentLevel == .warning)
        #expect(clearCount.withLock { $0 } == 1)
        #expect(primaryEvents.withLock { $0 } == [.warning])
        #expect(observerEvents.withLock { $0 } == [.warning])

        watchdog.simulatePressure(.critical)
        #expect(watchdog.currentLevel == .critical)
        #expect(clearCount.withLock { $0 } == 2)
        #expect(primaryEvents.withLock { $0 } == [.warning, .critical])
        #expect(observerEvents.withLock { $0 } == [.warning, .critical])
    }

    @Test("Normal pressure recovery updates currentLevel without clearing caches or firing callbacks")
    func normalRecoveryDoesNotClearCacheOrNotify() {
        let clearCount = Mutex(0)
        let notified = Mutex<[MemoryPressureLevel]>([])

        let watchdog = MemoryPressureWatchdog(
            cacheClearer: {
                clearCount.withLock { $0 += 1 }
            },
            onPressure: { level in
                notified.withLock { $0.append(level) }
            }
        )

        watchdog.simulatePressure(.warning)
        watchdog.simulatePressure(.normal)

        #expect(watchdog.currentLevel == .normal)
        #expect(clearCount.withLock { $0 } == 1)
        #expect(notified.withLock { $0 } == [.warning])
    }

    @Test("Removing an observer unsubscribes it while remaining observers stay active")
    func removeObserverStopsDelivery() {
        let firstReceived = Mutex<[MemoryPressureLevel]>([])
        let secondReceived = Mutex<[MemoryPressureLevel]>([])

        let watchdog = MemoryPressureWatchdog()
        let firstID = watchdog.addObserver { level in
            firstReceived.withLock { $0.append(level) }
        }
        let secondID = watchdog.addObserver { level in
            secondReceived.withLock { $0.append(level) }
        }
        defer { watchdog.removeObserver(secondID) }

        watchdog.simulatePressure(.warning)
        watchdog.removeObserver(firstID)
        watchdog.simulatePressure(.critical)

        #expect(firstReceived.withLock { $0 } == [.warning])
        #expect(secondReceived.withLock { $0 } == [.warning, .critical])
    }

    @Test("DispatchSource start and stop lifecycle is idempotent")
    func startStopLifecycleIsIdempotent() {
        let watchdog = MemoryPressureWatchdog()
        #expect(watchdog.isRunning == false)

        watchdog.start()
        #expect(watchdog.isRunning == true)

        // Repeated start is a safe no-op.
        watchdog.start()
        #expect(watchdog.isRunning == true)

        watchdog.stop()
        #expect(watchdog.isRunning == false)

        // Repeated stop is a safe no-op.
        watchdog.stop()
        #expect(watchdog.isRunning == false)
    }
}
