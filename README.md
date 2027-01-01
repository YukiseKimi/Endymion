# Endymion

**An open-source (Apache 2.0), fully offline personalized cognitive tutor for Apple Silicon** — built in Swift 6, SwiftUI, and Apple MLX (`mlx-swift-lm`), with an isolated offline Python `mlx-lm` LoRA/DoRA training pipeline.

---

## Why Endymion Exists

Standard chat LLMs are trained to be **one-shot answer engines**: ask a question and they reply with a 600-word textbook essay, ten new technical terms, and the full solution immediately. That feels productive in the moment, but cognitive psychology calls it the **illusion of competence** — passive reading without active retrieval fades within days, and mental code simulation invites confident hallucinations.

Endymion is built—and fine-tuned—around **evidence-based learning science** so an offline 4B–9B model on a 16 GB Mac mini or a 27B–35B model on a 64 GB MacBook Pro teaches like a patient, rigorous private mentor:

| Dimension | Generic Chat LLM | Endymion |
| :--- | :--- | :--- |
| **Pacing & length** | Info-dumps 500–800 words and 6–10 new concepts per reply. | **Cognitive Load Budgeting:** enforces `1–3` new ideas per turn (`~100–180` words, or `80–120` in short/tired mode) so working memory stays focused. |
| **Order of explanation** | Opens with formal notation and textbook definitions. | **Concrete → Representational → Abstract (CRA):** leads with a concrete failure mode or plain intuition, bridges to *your* familiar domains (**Anchor Domains**) **and states where the analogy breaks down**, traces a worked example, and only then names the formal term. |
| **Visual learning** | Walls of prose unless manually prompted. | **Dual Coding (`emit_visual_artifact`):** pairs short prose on core turns with structured Mermaid diagrams, memory/cache-line layouts, and execution trace tables rendered in the **Dual-Coding Canvas**. |
| **When you get stuck** | Immediately hands over the complete answer. | **4-Rung Hint Ladder:** Rung 1 conceptual nudge → Rung 2 anchor analogy + boundary → Rung 3 partial trace with the pivotal step blank (*never spoiling rungs 1–3*) → Rung 4 worked solution *plus* a novel follow-up transfer check. |
| **Memory & mistakes** | Stateless across chats; treats guesses and confident errors identically. | **Hypercorrection + FSRS-5 + Concept DAG:** logs `1–3` learner confidence on checks; high-confidence errors record a `MisconceptionLog` entry and **shorten your FSRS-5 review interval** while tracking prerequisites in a cycle-free Concept DAG. |
| **Code & factual accuracy** | Mentally guesses code output and invents post-cutoff API flags. | **Seatbelt Code Verifier + Local RAG:** compiles and executes C (`clang`), Swift (`swiftc`), and Python (`python3`) inside a macOS Seatbelt sandbox, retrieves version-tagged passages from your local PDFs/Markdown/DocC, and trains explicit **honest abstention** when offline docs don't cover a newer API. |

---

## Core Architectural Thesis: Separate Memory, Knowledge, and Teaching Behavior

Trying to bake facts and user history directly into model weights creates a brittle tutor that goes stale and hallucinates. Instead, Endymion separates the system into **three independent layers** — and uses LoRA/DoRA fine-tuning *only* for teaching habits, tool discipline, and honest abstention:

```mermaid
flowchart TB
    subgraph UI["User Surfaces (macOS Native & Home LAN)"]
        App["EndymionApp (SwiftUI 3-Column Workspace + Dual-Coding Canvas)"]
        Server["EndymionServer (Network.framework HTTP/1.1 + Bonjour)"]
        CLI["endymion-cli / endymion-eval"]
    end

    subgraph Core["Orchestration & Cognitive Engine (Pure Swift 6)"]
        Orch["TutorOrchestrator (Session Lifecycle + Async Bookkeeping)"]
        Ped["EndymionPedagogy (10-Phase State Machine, 4-Rung Hint Ladder, Load Budgeter, PromptCompiler)"]
        Router["ToolRouter (8 Strict Typed JSON Tools)"]
    end

    subgraph State["Externalized Ground Truth (Private & Local)"]
        Mem["EndymionMemory (SQLite GRDB + Concept DAG + MisconceptionLog + FSRS-5)"]
        RAG["EndymionRAG (PDFKit/DocC Chunker + FTS5 + Accelerate Int8 AMX Vector RRF)"]
        Tools["EndymionTools (Seatbelt CodeSnippetVerifier + Opt-In SSRF-Safe WebDocsFetcher)"]
    end

    subgraph Runtime["Local Inference Runtime (Apple Silicon MLX)"]
        Inf["EndymionInference (Qwen35Engine + Hybrid FP16 DeltaNet / Quantized KV Cache + .safetensors Prefix Snapshots)"]
        Watch["MemoryPressureWatchdog (512 MiB Cap on 16 GB Mini)"]
    end

    subgraph Offline["Offline Training & Quality Gates (Isolated Python mlx-lm)"]
        Synth["Teacher-Student Synthesis (Qwen3.5-35B-A3B Draft + Blind Qwen3.5-27B Judge + Seatbelt Code Check)"]
        Gold["Human-Edited Gold Turns (Exported from EndymionApp, 2x Upsampled)"]
        Train["train_qwen35.py (All 32 Layers: 24 DeltaNet + 8 Full-Attn + MLP -> BF16/8-bit Fuse -> Clean 4-bit)"]
        Eval["EndymionEval Gate (30 Pedagogy + 40 CS/24 Live Code + Personalization + 20 Anti-Forgetting)"]
    end

    App --> Orch
    Server --> Orch
    CLI --> Orch
    Orch --> Ped
    Orch --> Router
    Orch --> Inf
    Watch --> Inf
    Router --> Mem
    Router --> RAG
    Router --> Tools
    Mem -. "Gold Sessions JSONL" .-> Gold
    Synth --> Train
    Gold --> Train
    Train --> Eval
    Eval -. "Verified Fused 4-bit / Adapter" .-> Inf
```

### Why Open-Source Users Benefit While Keeping Personalization Private

- **Shared in the Apache 2.0 adapter weights:** Concise working-memory pacing, CRA intuition-first flow, reliable `emit_visual_artifact` & `verify_code_snippet` tool calls, Hint Ladder restraint, honest abstention, and the *general skill* of reading any `## Stable Learner Profile` and bridging analogies to that learner's domains.
- **Kept 100% private on each user's Mac (gitignored):** Your local SQLite file (`endymion.sqlite` — profile, concept mastery, misconceptions, FSRS schedule) and your own indexed PDFs/DocC manuals never touch shared weights or git.

---

## How Endymion Is Made (Engine + Offline Distillation Pipeline)

### 1. Runtime Design (`Sources/`)
- **Prefix-Cache-Safe Prompt Compilation (`EndymionPedagogy`):** Static tutoring policy, tool schemas, and `Stable Learner Profile` stay frozen in `StaticPrefix` and persist to disk as `.safetensors` snapshots. Dynamic turn state (`Pedagogical State`, `Hint Ladder Constraints`, `Turn Budget`, due reviews, retrieved citations) is appended strictly at the **end** of each user turn so KV / recurrent prefix caches achieve ~75–80% reuse across multi-turn sessions.
- **Qwen 3.5 Hybrid Cache Integrity (`EndymionInference`):** Three quarters of Qwen 3.5 layers are **Gated DeltaNet** linear-attention recurrences (`linear_attn`) and one quarter are full softmax attention (`self_attn`). Endymion quantizes *only* full-attention KV caches (8-bit on 64 GB, 4-bit on 16 GB) while keeping Gated DeltaNet recurrent states in **FP16/BF16** so math and CS traces never silently drift.
- **Zero-GPU-Contention Retrieval (`EndymionRAG`):** Embeddings are stored as quantized `Int8` vectors scored on CPU/AMX via Apple `Accelerate` (`vDSP` / `cblas_sgemm`) fused with SQLite FTS5 via Reciprocal Rank Fusion — keeping Metal GPU memory free for LLM decoding.
- **Seatbelt Code Sandbox (`EndymionTools`):** `verify_code_snippet` compiles and runs `swift`, `c`, and `python` inside macOS `/usr/bin/sandbox-exec` denying outbound networking, external filesystem writes, and `$HOME` reads, with strict process-group timeouts and bounded output capture.
- **Async Post-Turn Bookkeeping (`EndymionCore`):** Misconception extraction, confidence-calibration bias updates, and FSRS-5 scheduling run asynchronously after the visible reply finishes streaming so the UI stays responsive.

### 2. Offline Teacher → Student Distillation (`training/`)
Base 4B/9B models understand prompting rules in isolation, but under multi-turn load they drift — rambling past word ceilings, forgetting visual artifacts, or dropping tool schemas. Endymion's isolated offline `training/` pipeline fixes this without closed-API contamination:

1. **100% Open-Weight Apache 2.0 Data:** A stronger local **teacher** (`Qwen3.5-35B-A3B-6bit` draft + independent blind `Qwen3.5-27B-6bit` judge, or even larger open-weight teachers on 128–256 GB Ultra workstations) roleplays multi-turn tutoring across 8 deep CS pillars, general STEM/humanities domains, compiler-recovery loops (`code_verifier_recovery`), Hint Ladder hypercorrection, and post-cutoff abstention — combined with optional human-edited **Gold turns** exported from `EndymionApp` (2× train-only upsampling).
2. **Automated Verification & Zero-Leakage Splits (`validate_dataset.py`):** Every dialogue passes Apache 2.0 provenance checks, Seatbelt `--verify-code` re-execution, word-ceiling & spoiler audits, near-duplicate cluster separation across `train`/`valid`/`test`, and cumulative per-assistant-turn prefix expansion so `mlx-lm`'s `mask_prompt: true` supervises every assistant turn and tool call without memorizing RAG passages.
3. **Full 32-Layer Qwen 3.5 Adaptation (`inspect_qwen35_keys.py` + `train_qwen35.py`):** Zero-GPU `.safetensors` header inspection confirms coverage of all **24/24 Gated DeltaNet**, **8/8 full-attention**, and **3/3 MLP** linear projections (with explicit `scale: 16.0` instead of `mlx-lm`'s unstable default `20.0`). Training runs via `train_qwen35.py` (disabling `mx.compile` to prevent Metal command-buffer OOM over `mlx-lm`'s unrolled FP32 Gated DeltaNet training graph) with a controlled **DoRA vs. LoRA** bake-off.
4. **High-Precision Train & Fuse → Clean 4-Bit Export (`fuse_quantize_verify.py`):** Adapters train and fuse at **BF16 / 8-bit** on M1 Max 64 GB (refusing 4-bit-base fusing by default), re-quantize cleanly to 4-bit for 16 GB Macs, and verify Python (`mlx_lm generate --temp 0.0`) vs. Swift (`endymion-cli smoke --temperature 0.0`) parity.
5. **Objective Release Gates (`endymion-eval --compare`):** Every candidate checkpoint is graded across 30 pedagogical scenarios (deterministic compliance + blind `27B` rubric), 40 deep CS probes (including 24 live-compiled C/Python/Swift programs), anchor-swap & hypercorrection personalization checks, and 20 anti-forgetting probes — requiring `>= +15%` pedagogical gain with `<= 3%` anti-forgetting regression and `< 11 GB` RAM for 16 GB Macs.

---

## Apple Silicon Hardware Profiles

| Machine Tier | Primary Models | Runtime & Cache Policy | Role |
| :--- | :--- | :--- | :--- |
| **M4 Mac mini (16 GB)** *(Companion)* | Fine-tuned `4B-4bit` (~2.5 GB, ~3.55 GB peak RAM, ~77 tok/s) & `9B-4bit` (~5.5 GB, ~5.92 GB peak RAM, ~52 tok/s) | `4-bit` full-attention KV / **FP16** Gated DeltaNet, `512 MiB` MLX cache cap, `MemoryPressureWatchdog`, CPU/AMX `Accelerate` RAG | Always-on native `EndymionApp` & 24/7 LAN `endymion-server` (`< 11 GB` zero-swap budget) |
| **M1 Max (64 GB)** *(Workstation)* | `Qwen3.5-35B-A3B-6bit` (~29 GB), `Qwen3.5-27B-6bit` (~23 GB), or fused `9B-4bit` | `8-bit` full-attention KV / **FP16** Gated DeltaNet, `8 GB` MLX cache cap, two-phase unload for `35B`+`27B` | Deep study, `EndymionEval` judging, and BF16/8-bit LoRA/DoRA training |
| **Apple Silicon Ultra (128–256 GB+)** | Frontier open-weight MLX models (`122B–400B` MoE via `mlx-swift-lm`) | Model-agnostic `InferenceEngine` protocol; full FP16 KV headroom | Flagship home LAN server & high-signal Apache 2.0 teacher synthesis |

---

## Repository Structure

```text
Endymion/
├── Sources/
│   ├── EndymionMemory/      # SQLite (GRDB) schema, Concept DAG, MisconceptionLog, FSRS-5, Gold export
│   ├── EndymionPedagogy/    # 10-phase state machine, 4-rung Hint Ladder, Load Budgeter, PromptCompiler
│   ├── EndymionTools/       # 8 strict tool schemas, Seatbelt CodeSnippetVerifier, SSRF-safe WebDocsFetcher
│   ├── EndymionRAG/         # PDFKit/DocC code-safe chunker, MLXEmbedders, Accelerate Int8 AMX + FTS5 RRF
│   ├── EndymionInference/   # HardwareProfile, HybridCache, PrefixSnapshotStore, Qwen35Engine, BenchmarkRunner
│   ├── EndymionCore/        # TutorOrchestrator, ToolRouter, RAGStudySourceBridge
│   ├── EndymionEval/        # 4-suite evaluation harness (30 pedagogy + 40 CS + personalization + 20 anti-forgetting)
│   ├── EndymionServer/      # Pure Network.framework HTTP/1.1 + Bonjour server with constant-time bearer auth
│   ├── EndymionUI/          # Native macOS SwiftUI 3-column workspace, Dual-Coding Canvas, Model Setup sheet
│   ├── EndymionApp/         # macOS SwiftUI app entry point & clean async shutdown
│   ├── EndymionCLI/         # `endymion-cli` (hardware, smoke, tool-smoke, benchmark)
│   ├── EndymionEvalCLI/     # `endymion-eval` runner & gate comparator
│   └── EndymionServerCLI/   # `endymion-server` daemon CLI
├── Tests/                   # 237 headless Swift Testing unit & integration tests across 31 suites
├── training/                # Isolated uv Python mlx-lm LoRA/DoRA toolkit (26 unit tests, DATASET_CARD.md)
├── sample-library/          # CC0 starter CS study notes (Concurrency, Virtual Memory, Raft)
├── script/                  # Metal-aware xcodebuild runners (`run-*.sh`) & `verify-release.sh`
└── docs/plans/              # Full architecture & milestone tracker (`endymion-plan.md`)
```

---

## Building, Testing & Running

### 1. Headless Swift Build, Unit Tests & Open-Source Release Check

```bash
swift build --build-system native
swift test --build-system native
/usr/bin/python3 -m unittest discover -s training/tests -v

# Runs all 5 release gates (LICENSE/NOTICE, forbidden-file audit, Swift tests, Python tests, mock eval)
./script/verify-release.sh
```

### 2. Running Endymion with Metal Shaders (`xcodebuild`)

Use the `script/run-*.sh` helpers so Xcode's Metal Toolchain compiles `mlx.metallib` alongside each binary (set `ENDYMION_BUILD_CONFIG=Release` for maximum decode throughput):

```bash
# Native macOS SwiftUI Tutor Workspace (includes First-Launch Model & Adapter Setup)
ENDYMION_BUILD_CONFIG=Release ./script/run-app.sh

# Hardware check, local/HF smoke test, live 3-turn tool-calling smoke, or cross-Mac benchmark
./script/run-cli.sh hardware
ENDYMION_BUILD_CONFIG=Release ./script/run-cli.sh smoke --model mlx-community/Qwen3.5-4B-MLX-4bit --temperature 0.0
ENDYMION_BUILD_CONFIG=Release ./script/run-cli.sh tool-smoke --model mlx-community/Qwen3.5-9B-MLX-4bit
ENDYMION_BUILD_CONFIG=Release ./script/run-cli.sh benchmark \
  --model mlx-community/Qwen3.5-9B-MLX-4bit \
  --compare-model /path/to/endymion-qwen35-9b-4bit

# Live 4-suite evaluation & Milestone 6 gate comparison
ENDYMION_BUILD_CONFIG=Release ./script/run-eval.sh \
  --model mlx-community/Qwen3.5-9B-MLX-4bit \
  --judge mlx-community/Qwen3.5-27B-6bit \
  --out training/runs/baselines/qwen35-9b-baseline.json
swift run --build-system native endymion-eval --compare baseline.json candidate.json

# Always-on local or home-LAN server (safe 127.0.0.1:8420 default; --bind-lan requires --token)
ENDYMION_BUILD_CONFIG=Release ./script/run-server.sh --model mlx-community/Qwen3.5-9B-MLX-4bit
```

### 3. Offline LoRA/DoRA Fine-Tuning (`training/`)

See [training/README.md](training/README.md) and [training/DATASET_CARD.md](training/DATASET_CARD.md) for full instructions on `uv sync`, key inspection, synthetic data synthesis, Seatbelt code validation, `train_qwen35.py`, and high-precision fusing to 4-bit.

---

## License

- **Code & Adapters:** Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
- **Starter Study Library:** Files in `sample-library/` are dedicated to the public domain under CC0 1.0 Universal.
- **Open-Source Hygiene:** User SQLite databases, personal PDFs, raw weights, and closed-API outputs are strictly excluded (`.gitignore` + automated checks in `script/verify-release.sh` and `training/validate_dataset.py`).
