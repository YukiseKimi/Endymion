# Endymion — Local Personalized Cognitive Tutor Plan

**Project Name:** Endymion  
**Repository:** `/Users/yukisekimi/Developer/Endymion` · `https://github.com/YukiseKimi/Endymion.git`  
**Status:** Approved — In Progress (Milestones 0–4 Code & Headless Verification Complete · Milestone 5 App/Server & Milestone 6 Training Toolkit Merged, Awaiting Hands-On Study Sessions, M4 Mini Check & GPU Training)  
**Primary Stack:** Swift 6 + SwiftUI + `mlx-swift-lm` + `Accelerate` (Runtime/App/RAG/Memory/Verifier) · Python `mlx-lm` (Offline LoRA/DoRA Training Only)  
**Base Model Family:** Qwen 3.5 (Apache 2.0: `35B-A3B`, `27B`, `9B`, `4B`) + Custom Pedagogical Adapters  
**Target Hardware:** M1 Max 64 GB (Deep Study, Fast MoE Synthesis & High-Precision Adapter Training) · M4 Mac mini 16 GB (Always-On Companion)  
**Release License Target:** Apache 2.0 (Code + Adapters)

---

## 1. Vision & Core Architectural Thesis

The goal is to build an open-source, fully offline **personalized cognitive tutor** that excels at breaking down complex ideas—both general subjects and deep Computer Science—by adapting to *how a specific human learns* using evidence-based cognitive psychology and neuroscience.

> [!IMPORTANT]
> **Core Engineering Principle: Separate Knowledge, Memory, and Teaching Behavior.**  
> Trying to bake everything into model weights creates a brittle tutor that goes stale and invents subtle errors. Instead, we split the system into three layers—and use **LoRA/DoRA fine-tuning** *only* where changing weights actually outperforms prompting.

| Layer | Responsibility | Implementation | Changes Over Time? |
| :--- | :--- | :--- | :--- |
| **1. Learner Memory** | Knows *your* background, existing mental models, mastery per concept, past misconceptions, and review schedule | Swift + SQLite (`GRDB.swift`) + **FSRS** review scheduler | Yes—updates every turn |
| **2. Source Grounding & Freshness** | Keeps explanations accurate on deep CS and *newest software releases* past Qwen 3.5's cutoff using local PDFs/DocC/Markdown, opt-in cached web docs, and local compiler verification | `PDFKit` + `MLXEmbedders` + `Accelerate` `Int8` search (**RAG**) + opt-in `fetch_latest_docs` + sandboxed `verify_code_snippet` | Yes—grows as you add or fetch docs |
| **3. Teaching Policy** | How the tutor paces explanations, asks check-in questions, uses diagrams, avoids info-dumps, and repairs misconceptions | Pedagogical state machine + **Qwen 3.5 + LoRA/DoRA adapter** trained at high precision on M1 Max, then quantized cleanly | Slow—versioned releases |

### Addressing "Learning Styles" Honestly (Neuroscience Reality)

Popular **"learning styles" matching (the VARK myth**—sorting people into strict "visual" vs. "auditory" learners) has been repeatedly debunked in controlled cognitive psychology studies. Designing around VARK alone produces worse retention.

Instead, this tutor personalizes along the dimensions that cognitive psychology and neuroscience **actually prove** drive retention and deep transfer:

1. **Prior Knowledge & Mental Anchors** (connecting new ideas to *your* existing expertise).
2. **Cognitive Load Capacity** (adapting chunk size and pace to prevent working-memory overload).
3. **Active Retrieval & Prediction Error** (forcing synaptic consolidation through recall and well-timed struggle).
4. **Dual Coding** (combining concise plain wording with structured visual/code models for *everyone*, tuning density to preference).
5. **Spaced Consolidation & Interleaving** (reviewing right before forgetting and mixing confusable concepts).

---

## 2. Cognitive Psychology & Neuroscience Engine

Every teaching rule in the tutor maps directly to a peer-reviewed learning mechanism—and translates into concrete code, tool calls, and LoRA training signals.

### Evidence-Based Mechanism Map

| Theory (Plain Wording + Technical Term) | What Happens in the Brain / Mind | Concrete Tutor Behavior |
| :--- | :--- | :--- |
| **Working-memory budget** (*Cognitive Load Theory*, Sweller) | Working memory holds only ~3–5 new interacting ideas at once; extra noise causes overload. | Hard cap of **1–3 new ideas per turn** (~120–180 words per chunk). Automatically tightens chunks when the learner signals fatigue or confusion; expands chunks for known subtopics (*expertise reversal effect*). |
| **Words + visuals together** (*Dual Coding Theory*, Paivio & Mayer) | Verbal and spatial-visual processing channels reinforce each other, creating two retrieval paths. | Every core concept explanation pairs plain text with **one visual artifact**: ASCII/Mermaid diagram, memory-layout box, state table, or step-by-step code trace. |
| **Bridging to what you already know** (*Schema Theory & Analogical Transfer*, Bartlett / Gentner) | New facts attach far faster to existing neural networks than in isolation. | Reads `LearnerProfile.anchorDomains` (e.g., Swift concurrency, Git, cooking) and explicitly maps new CS structures onto known anchors—*and names where the analogy breaks down* to prevent false mental models. |
| **Testing beats re-reading** (*Retrieval Practice / Testing Effect*, Roediger & Karpicke) | Passive reading creates an *illusion of competence*; active recall strengthens long-term memory traces (*long-term potentiation*). | Never advances through 3 concepts in a row without a micro-check: predict an output, fill in a missing invariant, or spot a bug. |
| **Learning from surprised expectations** (*Prediction Error & Hypercorrection*, Butterfield & Metcalfe) | Unexpected errors trigger stronger neural updating; high-confidence errors produce the biggest correction gains once explained. | Asks the learner to **predict** behavior *before* explaining counterintuitive CS mechanics (e.g., CPU cache false sharing, Raft split brain), logs confidence (1–3), and flags high-confidence misses for extra review. |
| **Explaining it back** (*Self-Explanation / Feynman Effect*, Chi et al.) | Translating a concept into your own words exposes hidden gaps immediately. | After intuition + worked example, asks for a 2-sentence plain-English recap or a fix to a broken snippet, then diagnoses the *exact missing link* instead of re-lecturing everything. |
| **Reviewing right before forgetting** (*Spaced Repetition / FSRS* & *Interleaving*, Ebbinghaus / Rohrer) | Spaced retrieval drives hippocampal-to-neocortical consolidation; mixing related ideas builds discrimination. | Runs **FSRS** per `ConceptNode` to surface 2-minute warm-up reviews at session start, and interleaves confusable pairs (e.g., mutex vs. semaphore vs. lock-free atomic). |
| **Productive struggle at the right difficulty** (*Zone of Proximal Development*, Vygotsky / *Desirable Difficulties*, Bjork) | Learning peaks near ~75–85% success rate—too easy bores, too hard stalls. | Uses a **4-rung Hint Ladder** when stuck: (1) conceptual nudge → (2) analogy → (3) partial trace → (4) worked solution + follow-up transfer check. Never dumps the final answer on the first miss. |
| **Concrete before abstract** (*Concrete-Representational-Abstract*, Bruner) | Brains induce abstract rules far better after seeing concrete cases first. | Follows strict progression: **Motivation / Failure Mode → Plain Intuition → Concrete Worked Trace → Technical Term & Formal Definition → Edge Cases / Transfer**. |

### Pedagogical Turn State Machine

The Swift `EndymionPedagogy` module tracks an explicit teaching phase for each concept so the model doesn't drift back into generic Q&A essays:

```mermaid
stateDiagram-v2
    [*] --> WarmUpReview: "Due FSRS items exist"
    [*] --> DiagnosePrior: "New concept requested"
    WarmUpReview --> DiagnosePrior: "Quick recall logged"
    DiagnosePrior --> IntuitionAndAnchor: "Prior schema identified"
    IntuitionAndAnchor --> ConcreteTrace: "Learner confirms intuition"
    ConcreteTrace --> ActiveCheck: "Worked example shown"
    ActiveCheck --> HintLadder: "Wrong or partial answer"
    HintLadder --> RepairMisconception: "Misconception diagnosed"
    RepairMisconception --> ActiveCheck: "Contrast case tested"
    ActiveCheck --> FormalizeAndName: "Correct recall"
    FormalizeAndName --> TransferChallenge: "Formal terms and invariants locked"
    TransferChallenge --> Consolidate: "Novel edge case solved"
    Consolidate --> [*]: "Update mastery and FSRS schedule"
```

### Real Personalization Levers (Stored in `LearnerProfile`)

Instead of fixed VARK labels, the learner—and the agent automatically over time—tunes five measurable axes:

* **Anchor Domains:** Known frameworks/fields to pull analogies from (e.g., `["Swift/iOS", "Git", "Relational SQL", "Everyday Systems"]`).
* **Abstraction Direction:** *Bottom-up* (code/memory layout first → theory) vs. *Top-down* (big-picture mental model → code).
* **Pacing & Friction:** *Socratic* (frequent checks, strict hint ladder) vs. *Guided* (slightly larger chunks, lighter checks) vs. *Rapid Review* (high-speed recall drill).
* **Cognitive Budget:** *Short/Tired* (micro-chunks, ~100 words, 10-min cap) vs. *Deep Focus* (full derivations, proofs, multi-step traces).
* **Depth Target:** *Practical Intuition* · *Engineering Implementation* · *CS Rigor & Proofs*.

---

## 3. System Architecture & Swift Package Topology

The entire product is built as a modular **Swift 6** workspace with a clean boundary between pure-Swift runtime code and the tiny offline Python LoRA training pipeline.

```mermaid
flowchart TD
    UI["EndymionApp (macOS SwiftUI)"] --> Core["EndymionCore (Agent Loop & Async Bookkeeping)"]
    Daemon["EndymionServer (M4 Mac mini HTTP/Bonjour)"] --> Core
    CLI["EndymionCLI (Headless Testing & Eval)"] --> Core

    Core --> Ped["EndymionPedagogy (State Machine & Phase-Gated Thinking)"]
    Core --> Mem["EndymionMemory (SQLite GRDB + Concept DAG + FSRS)"]
    Core --> RAG["EndymionRAG (PDFKit + MLXEmbedders + Accelerate Int8 Search)"]
    Core --> Tools["EndymionTools (Code Verifier Sandbox + Opt-In Web Docs)"]
    Core --> Inf["EndymionInference (mlx-swift-lm + Hybrid Cache + HW Profiler)"]

    Tools --> RAG
    Inf --> Weights["Qwen 3.5 Weights + Fused/LoRA Adapter (.safetensors)"]
    Mem --> Export["Gold Session Exporter (.jsonl)"]
    Export --> Train["Offline Training (Python mlx-lm BF16/8-bit -> Fuse -> 4-bit)"]
    Train --> Weights
```

### Repository Layout (Open-Source Clean)

```text
Endymion/                                # /Users/yukisekimi/Developer/Endymion (Apache 2.0)
├── Package.swift                        # Swift 6 workspace (macOS 15+)
├── Sources/
│   ├── EndymionCore/                    # Agent orchestrator, async bookkeeping, tool router, session manager
│   ├── EndymionPedagogy/                # Cognitive state machine, hint ladder, phase-gated <think> compiler
│   ├── EndymionMemory/                  # GRDB SQLite schema, LearnerProfile, ConceptDAG, FSRS
│   ├── EndymionRAG/                     # PDFKit/Markdown/DocC chunker, MLXEmbedders, FTS5 + Accelerate Int8 AMX search
│   ├── EndymionTools/                   # Sandboxed verify_code_snippet runner + opt-in fetch_latest_docs cache
│   ├── EndymionInference/               # mlx-swift-lm wrapper, Qwen3.5 hybrid cache/prefix snapshot, HW auto-profiler
│   ├── EndymionEval/                    # Automated rubric + compiler-verified CS probes + latency/RAM benchmarks
│   ├── EndymionCLI/                     # Headless runner for evals, smoke tests, dataset export
│   └── EndymionServer/                  # Lightweight LAN server for M4 Mac mini 16 GB
├── App/
│   └── EndymionApp/                     # Native macOS SwiftUI app (dual-coding canvas, FSRS inbox, gold-turn tagging, Offline/Online docs toggle)
├── Tests/
│   ├── EndymionMemoryTests/             # Swift Testing suites (FSRS math, DAG invariants, migrations)
│   ├── EndymionPedagogyTests/           # State machine transitions, hint ladder, cognitive-load guards
│   ├── EndymionRAGTests/                # Code-safe chunking, Accelerate Int8 cosine parity, hybrid RRF ranking
│   ├── EndymionToolsTests/              # Sandbox timeout/isolation & version-tagged doc cache tests
│   └── EndymionCoreTests/               # Mock-LLM end-to-end tool loop & memory-pressure watchdog tests
├── training/                            # Isolated offline training toolkit (Python uv project)
│   ├── pyproject.toml                   # mlx-lm pinned version
│   ├── configs/
│   │   ├── qwen35_9b_m1max_8bit.yaml    # Primary 9B LoRA/DoRA on 8-bit/BF16 base -> fuse -> 4-bit
│   │   └── qwen35_4b_m1max_bf16.yaml    # Compact 4B LoRA/DoRA on BF16 base -> fuse -> 4-bit
│   ├── generate_synthetic.py            # Apache-2.0 self-play via fast Qwen3.5-35B-A3B, verified by 27B + compiler
│   ├── validate_dataset.py              # Format, leakage, rubric, compiler ground-truth, and length-bucket prep
│   └── fuse_quantize_verify.py          # High-precision fuse -> 4-bit/mixed-bit quantize -> Python/Swift parity check
├── sample-library/                      # Public-domain / CC0 CS starter notes (safe for git)
├── docs/plans/                          # Architecture notes & experiment logs
├── LICENSE                              # Apache 2.0
└── NOTICE                               # Attribution for Qwen 3.5, mlx-swift-lm, embedders
```

### Key Architectural Decisions & Rejected Alternatives

| Decision | Chosen Approach | Main Alternative Rejected | Why Rejected |
| :--- | :--- | :--- | :--- |
| **Base model family** | **Qwen 3.5** (`35B-A3B`, `27B`, `9B`, `4B`) | **Gemma 4** (`31B`, `26B-A4B`, `E4B`) | Gemma 4 is more hesitant to call tools without heavy prompt nagging and lacks Qwen's clean `4B / 9B / 27B / 35B-A3B` ladder across 16 GB and 64 GB Macs. (Our `EndymionInference` protocol still allows swapping in Gemma 4 by model ID later.) |
| **M1 Max role split** | **`Qwen3.5-35B-A3B` (MoE)** for fast study & bulk dialogue drafting + **`Qwen3.5-27B` (6-bit/8-bit)** for strict CS judging & max-rigor proofs | Using dense `27B` for everything | Dense `27B` at 8-bit reads ~29 GB/token (~10–13 tok/s on 400 GB/s), turning synthetic data generation into 35+ hours; `35B-A3B` activates ~3B weights (~60–85 tok/s, 5–7× faster). |
| **Training precision on M1 Max** | Train LoRA/DoRA on **BF16 (`4B`)** or **8-bit/BF16 (`9B`)** → fuse at high precision → re-quantize cleanly to 4-bit for M4 mini | Pure 4-bit QLoRA training on M1 Max | Training on 4-bit wastes 64 GB headroom, adds quantization rounding noise, and risks known Qwen 3.5 4-bit-fuse degradation. |
| **Where training runs** | Offline Python `mlx-lm` CLI on M1 Max, outputting `.safetensors` loaded natively in Swift | Swift-native `LoRATrain` inside `mlx-swift-lm` | `LoRATrain` lacks built-in optimizer-state resume and lags Python `mlx-lm` on prompt masking, `DoRA`, and Gated DeltaNet target-key inspection—while both share `.safetensors`. |
| **Vector & text search** | Single **SQLite** file (`GRDB.swift` + FTS5) + `Int8` contiguous memory-mapped matrix scored via Apple **`Accelerate`** (`vDSP`/`cblas_sgemm` on CPU/AMX) | Naive Swift vector loops, Metal GPU search, or external DB (Chroma/Qdrant) | Naive Swift loops are slow; Metal search steals unified GPU RAM from Qwen 3.5 on 16 GB; external DBs add Docker/Python friction. `Accelerate` searches 50k chunks in <5 ms with zero GPU contention. |
| **Freshness for newest SDKs/tools** | Local versioned docs (`EndymionRAG`) + opt-in cached web-doc tool (`fetch_latest_docs`) + local compiler check (`verify_code_snippet`) | Re-training LoRA adapters on every new tool release | Frozen adapters go stale within months and still hallucinate flags/signatures; RAG + live compiler checks stay current in seconds without retraining. |
| **Training data sourcing** | Local **Qwen 3.5 `35B-A3B` + `27B`** (Apache 2.0) + compiler verification + your real edited sessions | Distilling from closed APIs (Claude / GPT / Gemini) | Closed API terms prohibit training derivative models; keeping 100% Apache 2.0 + original human data ensures clean open-sourcing of both dataset and adapters. |

---

## 4. Hardware Optimization Plan (M1 Max 64 GB vs. M4 Mac mini 16 GB)

The Swift runtime (`EndymionInference.HardwareProfiler`) detects total physical RAM and Apple Silicon tier at launch (`ProcessInfo.processInfo.physicalMemory`) and selects a pre-tuned hardware profile automatically.

### Hardware Profiles & Budgets

| Metric | **M1 Max 64 GB** *(Deep Study, Synthesis & Training)* | **M4 Mac mini 16 GB** *(Always-On Companion)* |
| :--- | :--- | :--- |
| **Usable GPU Memory (default)** | ~48 GB (macOS ~75% wired cap) | ~10–12 GB (hard ceiling to avoid SSD swap) |
| **Memory Bandwidth vs. Compute** | **400 GB/s** (blazing decode) · compute-bound on huge prefill/backprop | **120 GB/s** (bandwidth-bound decode) · fast M4 prefill + SME/AMX |
| **Fast Interactive / Synthesis Model** | `Qwen3.5-35B-A3B` at **6-bit** (~26 GB, **~60–85 tok/s**) | Fused **`Qwen3.5-4B` (4-bit)** (~2.5 GB, **~35–45 tok/s**) *(default)* |
| **Deep CS / Judge Model** | `Qwen3.5-27B` at **6-bit** (~20 GB) or **8-bit** (~29 GB, **~10–15 tok/s**) | Fused **`Qwen3.5-9B` (4-bit)** (~5.5 GB, **~15–20 tok/s**) *(opt-in Deep CS toggle)* |
| **MLX Allocator Cache Limit** | 8–12 GB (`MLX.Memory.cacheLimit`) | **256–512 MB** *(strictly tight to prevent swap!)* |
| **Embedding & Vector Search** | `MLXEmbedders` on demand + `Accelerate` `Int8` AMX search (<5 ms) | Same; embedder unloaded immediately after query/import |
| **Target Context Window** | 16k–32k tokens (hybrid 3:1 Gated DeltaNet scales linearly!) | 4k–8k tokens + **asymmetric hybrid cache** (4-bit/8-bit KV only; FP16 recurrent states) |
| **Thinking Mode (`<think>`) Budget** | Phase-gated: off on warm-ups, 512–1,024 cap on CS derivations/diagnosis | Phase-gated: off by default; 256-token cap strictly on hard misconception/proof turns |
| **Training Role** | Runs **all** `35B-A3B` synthesis, `27B` judging & **BF16/8-bit** adapter training | Run-only; executes fused 4-bit checkpoints built on M1 Max |

### Hardware & Qwen 3.5–Specific Optimizations Built into `EndymionInference`

1. **Hybrid Gated DeltaNet–aware caching (Critical for Qwen 3.5):** Because 3 out of 4 Qwen 3.5 layers are linear recurrent (**Gated DeltaNet**) and 1 out of 4 is full softmax attention, memory grows 4× slower than pure Transformers—*provided* you handle the two cache types differently:
   * Quantize **only** the full-attention KV cache (4-bit/8-bit) and keep Gated DeltaNet recurrent states in **FP16/BF16** so math/CS reasoning doesn't degrade.
   * Because recurrent states cannot be sliced or rewound mid-stream, serialize a clean **prefix snapshot (`.safetensors`)** of `[system prompt + tool schemas + LearnerProfile]` before Turn 1 for instant warm start, and **never mutate tokens inside that prefix**—inject live phase/FSRS updates at the *end* of each user turn.
2. **M4 mini memory-pressure watchdog & tight allocator cap:** Set `MLX.Memory.cacheLimit` to **256–512 MB** on 16 GB Macs (not multi-GB), and attach a macOS `DispatchSource.makeMemoryPressureSource` listener that automatically unloads `MLXEmbedders` and compacts old turns *before* macOS ever touches SSD swap.
3. **Async non-blocking bookkeeping:** Run session summaries, FSRS card phrasing, and misconception extraction asynchronously *after* streaming the tutor's reply (using a fast non-thinking pass or Apple's zero-RAM `FoundationModels` `@Generable` helper), cutting perceived turn latency by 40–60% on the 120 GB/s M4 mini.
4. **CPU/AMX vector search (`Accelerate`) with `Int8` embeddings:** Pack normalized document vectors into a contiguous memory-mapped `Int8` buffer scored via `vDSP`/`cblas_sgemm` on Apple Silicon's matrix unit (AMX)—delivering <5 ms search over 50k chunks with **zero Metal GPU memory contention**.
5. **Cross-Mac Sync (Zero Cloud):** Because all state lives in one SQLite file + a `models/` directory, you can run `EndymionServer` on the M4 Mac mini over local Wi-Fi/Tailscale, or sync the SQLite store + fused models cleanly between both Macs.

---

## 5. Data Model & Tool Interface

### Database Schema (`EndymionMemory`)

```mermaid
erDiagram
    LEARNER_PROFILE ||--o{ TUTOR_SESSION : "shapes"
    CONCEPT_NODE ||--o{ CONCEPT_EDGE : "prerequisite_of"
    CONCEPT_NODE ||--o{ MISCONCEPTION_LOG : "records"
    CONCEPT_NODE ||--o{ REVIEW_CARD : "schedules_fsrs"
    TUTOR_SESSION ||--o{ TUTOR_TURN : "contains"
    TUTOR_TURN }o--o| CONCEPT_NODE : "targets"
    STUDY_DOCUMENT ||--o{ DOCUMENT_CHUNK : "splits_into"

    LEARNER_PROFILE {
        string id PK
        string anchor_domains_json
        string abstraction_direction
        string pacing_mode
        string depth_target
        string cognitive_budget
        string effective_analogies_json
        datetime updated_at
    }
    CONCEPT_NODE {
        string id PK
        string domain
        string title
        double mastery_score
        double calibration_bias
        string current_phase
        string summary_in_own_words
        datetime last_seen_at
    }
    CONCEPT_EDGE {
        string from_concept_id FK
        string to_concept_id FK
        string relation_type
    }
    MISCONCEPTION_LOG {
        string id PK
        string concept_id FK
        string false_belief
        string corrective_contrast
        int confidence_at_error
        bool resolved
        datetime recorded_at
    }
    REVIEW_CARD {
        string id PK
        string concept_id FK
        double fsrs_stability
        double fsrs_difficulty
        int reps
        int lapses
        datetime due_at
    }
    STUDY_DOCUMENT {
        string id PK
        string title
        string file_hash
        string source_url
        string tool_version
        string license_tag
        datetime fetched_at
        datetime indexed_at
    }
    DOCUMENT_CHUNK {
        string id PK
        string document_id FK
        string heading_path
        int page_number
        string content
        blob embedding_int8
        double embedding_scale
    }
    TUTOR_SESSION {
        string id PK
        string profile_id FK
        string topic_goal
        string model_id
        datetime started_at
    }
    TUTOR_TURN {
        string id PK
        string session_id FK
        string concept_id FK
        string role
        string phase
        string content
        string tool_calls_json
        int learner_confidence
        bool is_gold_example
        string edited_gold_content
        datetime created_at
    }
```

### The 8 Typed Swift Tools (Strict `ToolCallFormat.qwen35`)

Every tool uses strict JSON schema validation in `mlx-swift-lm` so malformed arguments are caught and retried before corrupting state:

1. **`read_learner_profile()`** — Fetches the learner's anchor domains, pacing, depth target, and analogies that worked well in past sessions.
2. **`update_learner_preference(field, value, reason)`** — Updates profile traits when the learner explicitly states a preference or shows a consistent pattern (e.g., prefers C/Swift traces over pseudocode).
3. **`get_concept_state(concept_query)`** — Returns current mastery, prerequisite nodes, unresolved misconceptions, and due FSRS cards for a concept and its neighbors.
4. **`record_learning_event(concept_id, phase, outcome, learner_confidence, misconception?, analogy_that_clicked?)`** — Atomically updates mastery, logs hypercorrection/misconception entries, updates FSRS stability/difficulty, and advances the pedagogical state machine.
5. **`search_study_sources(query, domain?, tool_version?, top_k)`** — Runs hybrid BM25 (`FTS5`) + `Accelerate` `Int8` cosine search (**Reciprocal Rank Fusion / RRF**) over indexed PDFs, Markdown/DocC notes, and cached web docs, returning cited passages with version/page headers.
6. **`emit_visual_artifact(kind, title, body)`** — Emits a first-class structured dual-coding block (`mermaid`, `memory_layout`, `trace_table`, `code_diff`, `comparison_table`) that `EndymionApp` renders in a dedicated side canvas instead of cramming everything into a chat bubble.
7. **`verify_code_snippet(language, code, expected_output?)`** — Compiles and runs Swift, C (`clang`), or Python snippets inside a tightly sandboxed temp directory (no network, 3-second timeout) against the Mac's real installed toolchain so Endymion never teaches a buggy code trace or deprecated API.
8. **`fetch_latest_docs(url_or_query, tool_name, tool_version)`** *(Opt-in, disabled in Offline Mode)* — Only active when the user flips "Allow Web Docs" on; fetches official documentation or release notes for tools released after Qwen 3.5's cutoff and caches them straight into `EndymionRAG` (`STUDY_DOCUMENT`) so subsequent sessions run 100% offline.

---

## 6. Qwen 3.5 + LoRA/DoRA Training Plan (M1 Max 64 GB)

### What the Adapter Trains (and What It Leaves Alone)

* **Target behavior for fine-tuning:** Turning **Qwen 3.5 9B** and **4B** into disciplined cognitive tutors *out of the box*, eliminating the biggest flaws of small base models:
  * Resisting the urge to info-dump 600-word lectures.
  * Automatically applying the **Concrete → Intuition → Dual-Coding Artifact → Active Check → Formalization** arc.
  * Sticking to the **4-rung Hint Ladder** when the learner struggles instead of blurting out the answer.
  * Calling `search_study_sources`, `verify_code_snippet`, `get_concept_state`, and `record_learning_event` cleanly without hallucinating outputs.
  * Using concise, phase-gated `<think>` planning blocks only on diagnosis/derivation turns (e.g., *"Learner is confident but confused mutex with semaphore → trigger prediction-error contrast case using Swift actor anchor"*).
* **Explicitly NOT trained into weights:** Personal user history, copyrighted textbook text, or fast-changing SDK/API syntax (handled by `EndymionRAG`, `fetch_latest_docs`, and `verify_code_snippet`).

### Clean Apache 2.0 Dataset Strategy (~1,500 Multi-Turn Conversations)

| Dataset Slice | Volume | How It's Produced | Purpose |
| :--- | :--- | :--- | :--- |
| **1. Deep CS Tutoring Dialogues** | ~800 dialogues (4–8 turns each) | Fast local **`Qwen3.5-35B-A3B` (6-bit, ~60–85 tok/s)** on M1 Max running **Master Tutor ↔ Simulated Learner** roleplay across 8 CS pillars (Algorithms, OS/Virtual Memory, Concurrency/Memory Models, Networking, Databases/WAL, Compilers, Distributed Systems, Security), verified by **`Qwen3.5-27B` (8-bit)** + **`verify_code_snippet`** compiler checks. | Core CS explanation rigor, compiler-verified code traces, misconception diagnosis—generated in ~1 evening instead of 3 nights. |
| **2. General Complex Concepts** | ~400 dialogues | Same Apache 2.0 `35B-A3B` draft + `27B` filter pipeline across physics, neuroscience, statistics, economics, biology, and philosophy—using varied anchor domains. | Ensures transferability beyond CS so it stays a general personalized tutor. |
| **3. Human-Edited "Gold" Sessions** | ~150–300 real sessions | Exported directly from your own study sessions in `EndymionApp` via a 1-click **Promote to Gold / Edit Turn** workflow (weighted 2× during training). | Highest-leverage signal: aligns the tutor to real human confusion rather than synthetic learners alone. |
| **4. Tool-Recovery, Freshness & Anti-Forgetting Mix** | ~150 examples | Tool error retries, "docs needed / outside cutoff" abstentions triggering `search_study_sources` / `fetch_latest_docs`, plus general Apache 2.0/MIT STEM examples. | Prevents **catastrophic forgetting** and trains honest abstention on post-cutoff tooling. |

**Automated Quality Gate (`validate_dataset.py`):** Every synthetic dialogue is filtered *before* training—rejecting turns that exceed cognitive-load word limits, skip dual coding on core explanations, spoil answers on rung 1 of the hint ladder, fail `verify_code_snippet` compilation/output checks, or fail the blind `Qwen3.5-27B` technical-accuracy rubric. Surviving examples are **length-bucketed** to minimize padding waste.

### Exact M1 Max 64 GB High-Precision Training → Fuse → Quantize Pipeline (`mlx-lm`)

> [!IMPORTANT]
> **Exploiting 64 GB RAM: Train High-Precision → Fuse → Then Quantize to 4-bit.**  
> Instead of training on a crushed 4-bit base on your 64 GB M1 Max, we train adapters against **BF16 (`4B`)** and **8-bit/BF16 (`9B`)**, fuse the adapter cleanly at high precision, and *then* run `mlx_lm.convert -q --q-bits 4` (or mixed 4-bit/6-bit) for the 16 GB M4 Mac mini. This avoids 4-bit quantization-noise drift and eliminates known Qwen 3.5 4-bit-fuse corruption.

> [!WARNING]
> **Known Qwen 3.5 + `mlx-lm` Gotchas:**  
> 1. `mlx_lm.lora` defaults to `scale: 20.0` at rank 8, which can destabilize Qwen 3.5. We use `rank: 16`, `scale: 16.0`, and cosine `lr: 5e-5`.  
> 2. Because 75% of Qwen 3.5 layers are **Gated DeltaNet** blocks (not plain `self_attn`), we inspect actual layer keys first so adapters target *both* Gated DeltaNet and full-attention projections, and run a 200-step **`DoRA` vs. `LoRA`** bake-off before the full training run.

| Parameter | Primary Model (`qwen35_9b_m1max_8bit.yaml`) | Mini Model (`qwen35_4b_m1max_bf16.yaml`) | Why |
| :--- | :--- | :--- | :--- |
| **Training Base on M1 Max** | `Qwen3.5-9B` (**8-bit** ~10 GB or **BF16** ~18 GB) | `Qwen3.5-4B` (**BF16**, ~8 GB) | Eliminates 4-bit training noise; fits cleanly in 48 GB Metal pool |
| **Adapter Type & Bake-Off** | `dora` vs. `lora` (200-step bake-off, pick winner) | Same | `DoRA` often stabilizes mixed recurrent + attention layers |
| **Rank / Scale / Dropout** | `rank: 16`, `scale: 16.0`, `dropout: 0.05` | `rank: 16`, `scale: 16.0`, `dropout: 0.05` | Enough capacity for multi-turn pedagogy without overfitting |
| **Target Modules** | Verified linear projections across **Gated DeltaNet + full-attention + MLP** | Same | Ensures all 4/4 layer types adapt, not just the 1/4 softmax layers |
| **Memory Savers & Batching** | `grad_checkpoint: true`, `batch_size: 1`, `grad_accumulation_steps: 4`, length-bucketed | `grad_checkpoint: true`, `batch_size: 2`, `grad_accumulation_steps: 2`, length-bucketed | Flat peak RAM under ~48 GB cap; minimal padding compute waste |
| **Loss Masking** | `mask_prompt: true` (assistant turns only) | `mask_prompt: true` | Learns tutor replies & tool calls, never memorizes prompts or RAG chunks |
| **Max Sequence Length** | `4096` (stage 1) → `8192` (stage 2 polish) | `4096` | Covers full multi-turn tutor trajectories + cited docs |
| **Learning Rate & Schedule** | `5e-5` cosine decay (5% warmup) | `8e-5` cosine decay (5% warmup) | Preserves base CS reasoning accuracy |
| **Export for M4 Mini 16 GB** | High-precision `mlx_lm.fuse` → 4-bit/mixed-bit quantize (~5.5 GB) | High-precision `mlx_lm.fuse` → 4-bit quantize (~2.5 GB) | Clean weights, zero runtime adapter overhead, fast 120 GB/s decode |
| **Estimated Peak RAM / Time** | ~24–34 GB · ~2–4 hours (800–1,200 steps) | ~14–20 GB · ~1–2 hours | Comfortable single-evening / overnight run under `caffeinate` |

---

## 7. Evaluation & Verification Harness (`EndymionEval`)

We never judge a prompt edit or LoRA run by "vibes." `EndymionEval` runs as a Swift CLI command (`endymion-eval`) and outputs a side-by-side scorecard before and after every change:

1. **Pedagogical Fidelity Suite (30 scenarios):**
   * *Deterministic Swift checks:* Turn word-count ceiling met (≥90%), `emit_visual_artifact` called on core concept turns (≥85%), active check-in question present before advancing (≥90%), valid tool JSON (≥98%).
   * *Judge checks (`Qwen3.5-27B` blind rubric):* Intuition before jargon, accurate analogy bridging to `LearnerProfile`, hint-ladder compliance (doesn't spoil answer on first error), misconception specifically addressed.
2. **Deep CS Accuracy & Code-Verified Suite (40 probes):**
   * Covers concurrency/memory models, virtual memory/paging, B+ trees/WAL, TCP congestion control, consensus (Raft), complexity/amortized analysis, compilers/SSA, and graph/DP algorithms—verified both against ground-truth invariants *and* real compiler execution (`verify_code_snippet`) so buggy code traces fail immediately.
3. **Personalization & Memory Regression Tests:**
   * Verifies that changing `LearnerProfile.anchorDomains` (e.g., `"Swift/iOS"` → `"Music/Audio"`) measurably changes analogies used, and that logging a high-confidence mistake creates a `MisconceptionLog` + shortened FSRS interval.
4. **Anti-Forgetting Gate:**
   * 20 general coding + logic prompts verifying the LoRA-tuned model stays within 3% of the unadapted Qwen 3.5 base score.
5. **Hardware Telemetry Gate:**
   * Logs peak Metal memory and steady-state tokens/sec on both **M1 Max 64 GB** and **M4 Mac mini 16 GB** (must stay <11 GB peak RAM on the 16 GB mini with zero swap).

---

## 8. Phased Build Roadmap

Each milestone is independently buildable, testable, and proves real value before moving on.

### Milestone 0 — Repo Scaffolding, Open-Source Hygiene & Hardware Smoke Test
* **Build:** Create `/Users/yukisekimi/Developer/Endymion` wired to `https://github.com/YukiseKimi/Endymion.git`, `Package.swift` (Swift 6 + `mlx-swift-lm` + `GRDB.swift`), Apache 2.0 `LICENSE` + `NOTICE`, strict `.gitignore` (blocks PDFs, SQLite user DBs, `.safetensors` weights), and `sample-library/` with CC0 CS notes.
* **Done when:** `swift build` succeeds on M1 Max, unit tests pass, and a minimal `EndymionCLI` smoke command loads `mlx-community/Qwen3.5-4B-MLX-4bit` and generates a reply with peak memory logged.

### Milestone 1 — `EndymionMemory` (SQLite, Learner Profile, Concept DAG & FSRS)
* **Build:** Implement `GRDB.swift` migrations, `LearnerProfile`, `ConceptNode`/`ConceptEdge`, `MisconceptionLog`, `TutorSession`/`TutorTurn`, and a pure-Swift **FSRS** spaced-repetition scheduler.
* **Done when:** `swift test --filter EndymionMemoryTests` passes (covering FSRS interval stability/lapse math, DAG cycle prevention, misconception lifecycle, and migration round-trips).

### Milestone 2 — `EndymionInference` (`mlx-swift-lm` + Hybrid Cache + Strict Tools) & `EndymionTools`
* **Build:** Build `HardwareProfiler` (M1 Max 64 GB vs. M4 mini 16 GB presets, tight 512 MB MLX cache cap + `DispatchSource` memory-pressure watchdog on 16 GB), `Qwen35Engine` wrapping `MLXLLM`/`MLXVLM`, hybrid Gated DeltaNet cache handling (4-bit/8-bit KV only, FP16 recurrent states, `.safetensors` static prefix snapshot), strict `ToolCallFormat.qwen35` parsing + retry loop, and sandboxed `verify_code_snippet` (`swift` / `clang` / `python3`).
* **Done when:** `swift test --filter EndymionCoreTests` and `EndymionToolsTests` pass, and `EndymionCLI --tool-smoke` completes a 3-turn tool loop + sandboxed code verification on `Qwen3.5-9B-MLX-4bit` with 100% valid JSON and warm prefix-cache reload.

### Milestone 3 — `EndymionPedagogy` (Cognitive Engine, Async Bookkeeping & Baseline Eval)
* **Build:** Implement the pedagogical state machine, 4-rung hint ladder, cognitive-load turn budgeter, phase-gated `<think>` controller, async post-turn bookkeeping (FSRS/misconception extraction), dynamic prompt compiler (injecting dynamic state at turn-end to preserve prefix cache), and `EndymionEval` baseline runner.
* **Done when:** `swift test --filter EndymionPedagogyTests` passes, and running `endymion-eval --model Qwen3.5-35B-A3B --judge Qwen3.5-27B` saves a verified baseline JSON scorecard.

### Milestone 4 — `EndymionRAG` (`PDFKit` + `MLXEmbedders` + `Accelerate` `Int8` Search) & Opt-In Web Docs
* **Build:** Structure-aware `PDFKit`/Markdown/DocC parser (preserves headings, fenced code blocks, and equations), `MLXEmbedders` with immediate Metal buffer release, `Int8` memory-mapped embedding store scored on CPU/AMX via `Accelerate` (`vDSP`/`cblas_sgemm`), hybrid FTS5 + cosine search (**RRF**), and opt-in `fetch_latest_docs` (disabled by default in Offline Mode; version-tags and caches fetched pages locally).
* **Done when:** `swift test --filter EndymionRAGTests` passes, searching `sample-library/` returns top-3 accurate CS chunks in <5 ms with zero GPU contention, and toggling `fetch_latest_docs` caches a release note into SQLite for offline reuse.

### Milestone 5 — `EndymionApp` (Native macOS SwiftUI Tutor) & `EndymionServer` (M4 Mini Mode)
* **Build:** Native SwiftUI 3-column workspace:
  * **Left:** Concept Mastery Tree + FSRS "Due Today" warm-up queue + Study Library drop zone (PDF/Markdown/DocC) + Offline / Online Docs toggle.
  * **Center:** Focused Tutor Conversation with phase badge, 1–3 confidence picker on check-in questions, cognitive-load toggle (*Short / Deep*), M4 mini model toggle (*Fast 4B / Deep 9B*), and a 1-click **"Mark / Edit Gold Turn"** button for dataset capture.
  * **Right:** **Dual-Coding Canvas** rendering `emit_visual_artifact` blocks (Mermaid diagrams, memory layouts, execution trace tables, verified syntax-highlighted code).
  * **Companion:** `EndymionServer` (lightweight local HTTP/Bonjour service) so the M4 Mac mini 16 GB can host Endymion 24/7 over your home LAN.
* **Done when:** You complete 3 real CS study sessions end-to-end on the M1 Max, drop in a real PDF, trigger a misconception repair + FSRS schedule, and verify <11 GB peak RAM (zero swap) on the M4 Mac mini 16 GB.

### Milestone 6 — Dataset Curation & M1 Max High-Precision Training (`9B` + `4B` → Fuse → 4-bit)
* **Build:** Run `training/generate_synthetic.py` using fast local `Qwen3.5-35B-A3B` verified by `Qwen3.5-27B` + `verify_code_snippet` + exported real Gold Sessions from `EndymionApp`; inspect exact Gated DeltaNet + full-attention target keys; run 200-step `DoRA` vs. `LoRA` bake-off; train `endymion-qwen35-9b` (on 8-bit/BF16 base) and `endymion-qwen35-4b` (on BF16 base) on M1 Max 64 GB; fuse cleanly and quantize to 4-bit/mixed-bit for the M4 mini.
* **Done when:** Validation loss converges cleanly, Python-vs-Swift generation parity check passes, and `EndymionEval` shows ≥15% gain on pedagogical fidelity over unadapted `9B`/`4B` with ≤3% regression on the anti-forgetting suite.

### Milestone 7 — Final Optimization, Packaging & Open-Source Release
* **Build:** Benchmark fused vs. dynamic-adapter speed on both M1 Max 64 GB and M4 Mac mini 16 GB; publish Swift repo to GitHub (Apache 2.0) with setup guide + architecture docs; publish LoRA adapters + Apache 2.0 dataset card to Hugging Face; configure first-launch model/adapter downloader in `EndymionApp`.
* **Done when:** Clean checkout on a fresh folder builds with `swift build`, downloads the base model + adapter cleanly, passes all unit tests, and completes a guided lesson using only `sample-library/`.

---

## 9. Risks, Gotchas & Mitigations

| Risk | Impact | Concrete Mitigation |
| :--- | :--- | :--- |
| **Qwen 3.5 hybrid cache corruption (Gated DeltaNet recurrent states)** | Quantizing recurrent states or slicing cached prefixes breaks math/CS reasoning or crashes rollback. | Quantize only the 1/4 full-attention KV layers; keep recurrent states FP16/BF16; persist static prefix `.safetensors` and never edit tokens inside it. |
| **Qwen 3.5 `<think>` blocks eat context or stall UX** | Long internal reasoning makes the M4 mini feel sluggish and crowds out tool calls. | Phase-gate thinking tokens (off on warm-ups/nudges, capped on diagnosis/derivations), run bookkeeping async, and show a subtle "Thinking…" indicator. |
| **Adapter skips Gated DeltaNet layers or corrupts on 4-bit fuse** | Weak adaptation or garbled outputs after merging. | Inspect actual Qwen 3.5 layer keys to include Gated DeltaNet + attention + MLP, train on BF16/8-bit on M1 Max, fuse at high precision, *then* quantize to 4-bit. |
| **Post-cutoff tooling/SDK syntax hallucination** | Outdated Swift/Xcode/framework flags taught as current. | Index local docs/DocC into `EndymionRAG`, toggle opt-in `fetch_latest_docs` (cached locally), and compile-verify snippets with `verify_code_snippet`. |
| **M4 Mac mini 16 GB hits macOS swap during long sessions** | Speed collapses from ~35 tok/s to <2 tok/s. | Cap `MLX.Memory.cacheLimit` to 256–512 MB, run `Accelerate` `Int8` RAG on CPU/AMX, wire `DispatchSource` memory-pressure auto-compaction, and enforce an 11 GB RAM test gate. |
| **Overnight M1 Max training thermal throttling / sleep** | Interrupted or slow training runs. | Run training under `caffeinate -dimsu`, save checkpoints every 100 steps, and verify loss curve early at step 100 before full runs. |
| **Accidental license contamination in public release** | Blocks clean Apache 2.0 open-sourcing. | Strict rule: zero closed-API outputs in `training/data/`; automated pre-release check confirming `LICENSE`, `NOTICE`, and `.gitignore` exclusions. |

---

## 10. Approved Defaults

1. **Project name, location & remote:** `Endymion` at `/Users/yukisekimi/Developer/Endymion` → `https://github.com/YukiseKimi/Endymion.git`.
2. **CLI-first for Milestones 0–3:** Build and verify headless Swift packages, Qwen 3.5 tool calling, cognitive state machine, and `EndymionEval` before SwiftUI polish in Milestone 5.
3. **M4 Mac mini role:** Both standalone native macOS app *and* 24/7 LAN server (`EndymionServer`).
4. **Starter CS eval topics:** *Concurrency & Memory Models*, *OS / Virtual Memory*, and *Distributed Systems (Raft)*.

---

## Progress Checklist

- [x] **Decisions approved** (name: `Endymion` ✓; repo `/Users/yukisekimi/Developer/Endymion` ✓; v2 hardware/freshness upgrades merged ✓; Milestone 0 go-ahead ✓)
- [x] **Milestone 0:** Repo scaffolding, `Package.swift`, open-source hygiene & MLX smoke test (`Qwen3.5-4B-MLX-4bit` live on M1 Max, 2,496 MiB peak Metal RAM)
- [x] **Milestone 1:** `EndymionMemory` (SQLite GRDB migrations + FTS5, `LearnerProfile`, Concept DAG with cycle check, FSRS-5, Gold JSONL export — 30/30 tests passing)
- [x] **Milestone 2:** `EndymionInference` (hybrid 8-bit/4-bit KV + FP16 Gated DeltaNet cache, 512 MiB mini cap, `MemoryPressureWatchdog`, immutable `.safetensors` prefix snapshots, strict tools) & `EndymionTools` (Seatbelt-sandboxed `verify_code_snippet`) — verified live on `Qwen3.5-9B-MLX-4bit` (`5/5` tools, C verify PASS, `2160`-tok disk cache HIT, `5,961 MiB` peak Metal RAM)
- [x] **Milestone 3:** `EndymionPedagogy` (38/38 tests) + `EndymionEval` & `endymion-eval` CLI (30 pedagogy scenarios, 40 CS probes with 24 live Seatbelt programs, personalization/hypercorrection + 20 anti-forgetting probes, two-phase unload, gate comparator — 19/19 tests; full `35B-A3B`/`27B` live baseline pending disk space)
- [x] **Milestone 4:** `EndymionRAG` (`PDFKit`/DocC code-safe chunker, `MLXEmbedders`, `Accelerate` `Int8` AMX search, hybrid FTS5+RRF) & opt-in SSRF-safe `fetch_latest_docs` (22/22 tests passing + bridged to `EndymionCore`)
- [ ] **Milestone 5:** `EndymionApp` (macOS SwiftUI 3-column workspace + Dual-Coding Canvas + Offline/Online toggle + Gold Turn editor) & `EndymionServer` (Network.framework HTTP/1.1 + Bonjour + SHA-256 bearer auth) — code & 35 tests merged; awaiting 3 hands-on CS study sessions + M4 Mac mini 16 GB live `<11 GB` RAM check
- [ ] **Milestone 6:** Offline Python `training/` toolkit (`inspect_qwen35_keys.py`, `validate_dataset.py`, `generate_synthetic.py`, `fuse_quantize_verify.py`, 4 M1 Max YAML configs, 26/26 tests) merged — awaiting storage space for `35B-A3B`/`27B`/BF16 checkpoints, Gold sessions & GPU training/bake-off runs
- [ ] **Milestone 7:** Cross-Mac optimization, `EndymionEval` verification & open-source release
