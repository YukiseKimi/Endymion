# Distributed Systems: Raft Consensus

## Motivation: Replicating a State Machine Across Unreliable Nodes

If a cluster of servers needs to agree on a single sequence of commands (for example, key-value writes or configuration changes) even when nodes crash or the network partitions, all non-faulty nodes must apply the **same commands in the same order**.

Raft achieves consensus by decomposing the problem into three clear subproblems:

1. **Leader Election** — Choose at most one leader per logical epoch (**term**).
2. **Log Replication** — The leader accepts client commands, appends them to its log, and replicates entries via `AppendEntries` RPCs.
3. **Safety** — Guarantee that any committed log entry is present in the logs of all future leaders.

## Terms, Quorums, and Split Brain Prevention

Raft divides time into monotonically increasing **terms** (integers `1, 2, 3, ...`). Every RPC carries the sender's `currentTerm`:

* If a node receives an RPC with a higher term, it immediately updates `currentTerm` and reverts to **Follower**.
* If a node receives an RPC with a stale (lower) term, it rejects the RPC.

```text
Cluster of 5 nodes (quorum = floor(5/2) + 1 = 3)

Partition A: [Node 1 (old leader), Node 2]   -> max 2 acks (< 3) -> CANNOT commit
Partition B: [Node 3, Node 4, Node 5]        -> 3 votes (>= 3)   -> elects new leader in Term T+1
```

Because any two majorities (quorums) of `N` nodes overlap in at least one node, two leaders can **never** be elected in the same term, and a partitioned minority leader can **never** commit new writes.

## Log Matching and the Election Restriction

To prevent a candidate with an outdated log from becoming leader and overwriting committed entries, voters enforce the **up-to-date log rule** during `RequestVote`:

A candidate's log `(lastLogTerm, lastLogIndex)` is at least as up-to-date as the voter's log if:

1. `candidate.lastLogTerm > voter.lastLogTerm`, **or**
2. `candidate.lastLogTerm == voter.lastLogTerm` and `candidate.lastLogIndex >= voter.lastLogIndex`.

## The Figure 8 Commit Rule (Critical Safety Invariant)

A leader **must never** declare a log entry from a **previous term** committed merely by counting replicas on a majority of servers. Instead:

* A leader commits entries from its **current term** by counting replication on a majority.
* Once a current-term entry is committed, all preceding entries (including older-term entries) are **indirectly committed** by the Log Matching Property.

### Common Misconception

* **False belief:** "Once an entry is stored on a majority of Raft nodes, it can never be overwritten."
* **Correction:** An entry from a **previous term** replicated on a majority can still be overwritten if a new leader with a higher-term entry at the same index wins election—unless the current leader commits at least one entry from its **own current term** on top of it (the Raft Figure 8 rule).
