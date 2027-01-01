# Operating Systems: Virtual Memory & Paging

## Motivation: Isolating Processes Without Copying RAM

Every user-space process sees its own private, contiguous address space starting near zero. In reality, physical RAM frames are fragmented and shared across dozens of processes. **Virtual memory** translates each process's virtual addresses into physical frames via hardware-walked **page tables**.

On Apple Silicon (`arm64` macOS), the base page size is **16 KiB** (`16,384` bytes), whereas x86-64 typically uses **4 KiB** pages. Larger pages reduce page-table depth and increase **TLB reach** (the amount of memory covered without a page-table walk).

## Multi-Level Address Translation & the TLB

A flat page table for a 48-bit virtual address space would waste gigabytes per process. Instead, CPUs split the virtual page number into indices into a sparse radix tree:

```text
Virtual Address
+--------+--------+--------+--------+--------------+
|  L0    |  L1    |  L2    |  L3    | Page Offset  |
+--------+--------+--------+--------+--------------+
    |        |        |        |           |
    v        v        v        v           +---> Byte offset inside frame
  [PTE] -> [PTE] -> [PTE] -> [Physical Frame]
```

Walking 3–4 levels of RAM on every load would be painfully slow. The CPU caches recent `(virtual page -> physical frame, permissions)` mappings inside the **Translation Lookaside Buffer (TLB)**.

### TLB Shootdown

When the OS unmaps a shared page or tightens its permissions (for example, marking a writable page read-only during `fork` or memory reclamation), other cores may still hold stale TLB entries. The kernel must send an **Inter-Processor Interrupt (IPI)** telling affected cores to invalidate that TLB entry and wait for acknowledgment—a costly operation known as a **TLB shootdown**.

## Copy-on-Write (CoW)

When a process calls `fork()`, duplicating hundreds of megabytes of RAM upfront is wasteful—especially if the child immediately calls `exec()`. Instead, the kernel:

1. Copies only the parent's page-table mappings to the child.
2. Marks shared writable pages **read-only** in *both* page tables.
3. Lets both processes read the same physical frames at full speed.
4. When either process writes to a shared page, the MMU raises a **protection fault** (page fault).
5. The kernel allocates a fresh physical frame, copies the 16 KiB page, updates the faulting process's PTE to writable, and resumes the instruction.

### Common Misconception

* **False belief:** "A page fault always means reading slowly from disk swap."
* **Correction:** **Minor (soft) page faults**—such as demand-zero allocation, Copy-on-Write splits, or mapping a page already in the OS file cache—are resolved purely in RAM with zero disk I/O. Only **major (hard) page faults** hit storage.
