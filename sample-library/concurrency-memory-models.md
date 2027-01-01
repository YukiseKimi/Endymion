# Concurrency & Memory Models

## Motivation: Why Two Threads Can Disagree on Memory

Modern CPUs do not read and write directly to main RAM on every instruction. Each core keeps private **L1/L2 caches** and a **store buffer** so writes finish in a few cycles instead of waiting ~100–200 cycles for DRAM.

Because of store buffers and compiler reordering, two threads operating on different variables without synchronization can observe writes in an order that never existed in a single global timeline.

## Cache Lines and False Sharing

Hardware cache coherence protocols (such as MESI or MOESI) track ownership at the granularity of a **cache line**—typically **64 bytes** on x86-64 and **128 bytes** on Apple Silicon (`arm64` M-series).

When Core 0 writes to `counters.a` and Core 1 writes to `counters.b`, and both integers sit inside the same 128-byte cache line:

```text
+-----------------------------------------------------------------------+
|  Single 128-byte Apple Silicon Cache Line                             |
|  [ counters.a (Core 0 writes) | counters.b (Core 1 writes) | ... ]    |
+-----------------------------------------------------------------------+
        ^                                      ^
        |--- Invalidated back and forth (cache-line ping-pong) ---|
```

Even though the threads touch **independent variables** with **zero data race**, the coherence protocol bounces exclusive ownership of the line between cores on every write. This is **false sharing**, and it can slow a tight loop by 5x–20x.

### Fixing False Sharing

Pad or align hot per-thread counters to separate cache lines:

```c
#include <stdalign.h>
#include <stdint.h>

struct PaddedCounter {
    alignas(128) uint64_t value;
};
```

### Common Misconception

* **False belief:** "False sharing corrupts data like a data race."
* **Correction:** False sharing produces the **correct** final values when fields are independent, but destroys **performance** via coherence traffic. A data race causes undefined behavior and wrong values.

## Happens-Before and Release-Acquire Ordering

A **happens-before** edge guarantees that every memory write performed before a **release** store becomes visible to any thread that observes that store via a matching **acquire** load.

```text
Thread 1 (Producer)                      Thread 2 (Consumer)
-------------------                      -------------------
payload = 42
ready.store(true, .releasing)  =======>  while !ready.load(.acquiring) {}
                                         assert(payload == 42) // Guaranteed
```

### Key Invariants

1. **Relaxed (`relaxed`)** atomics guarantee atomicity and per-variable modification order, *not* visibility of surrounding non-atomic writes.
2. **Acquire-Release (`acquiring` / `releasing`)** establishes pairwise happens-before without requiring a single total order across all unrelated atomic variables.
3. **Sequentially Consistent (`sequentiallyConsistent`)** adds a single global total order across all sequentially consistent operations, at the cost of stronger hardware memory barriers.
