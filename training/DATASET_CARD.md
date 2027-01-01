---
license: apache-2.0
language:
  - en
task_categories:
  - text-generation
  - conversational
tags:
  - education
  - cognitive-tutor
  - pedagogy
  - computer-science
  - qwen3.5
  - mlx
  - lora
  - dora
  - apple-silicon
  - synthetic
size_categories:
  - 1K<n<10K
pretty_name: Endymion Cognitive Tutor Dataset & Qwen 3.5 MLX Adapters
---

# Endymion Cognitive Tutor Dataset & Qwen 3.5 MLX Adapters

**License:** Apache License 2.0 (`LICENSE`, `NOTICE`)  
**Repository:** `Endymion` — Local Personalized Cognitive Tutor for Apple Silicon  
**Target Base Models:** Apache 2.0 **Qwen 3.5** (`Qwen3.5-9B`, `Qwen3.5-4B`) via `mlx-lm` / `mlx-swift-lm`

---

## 1. Overview

Endymion separates **learner memory** (local SQLite + FSRS), **source grounding & freshness** (local `EndymionRAG` + opt-in cached docs + live compiler verification), and **teaching behavior** (pedagogical state machine + Qwen 3.5 LoRA/DoRA adapters).

This dataset and adapter family trains small local **Qwen 3.5 9B** and **Qwen 3.5 4B** checkpoints to act as disciplined cognitive tutors out of the box—eliminating verbose info-dumps, enforcing active retrieval checks and dual coding, honoring a strict 4-rung Hint Ladder, and invoking typed Swift tools cleanly under `ToolCallFormat.qwen35`.

> **Explicitly excluded from model weights:** Private learner histories, copyrighted textbook contents, and volatile post-cutoff SDK/API syntax. Those stay in `EndymionMemory`, `EndymionRAG`, and live `verify_code_snippet` execution.

---

## 2. Provenance & Zero Closed-API Guarantee

Every dialogue and evaluation fixture used to train Endymion adapters adheres strictly to **Apache 2.0** provenance hygiene:

1. **Zero Closed-API Outputs:** No prompts, completions, labels, or synthetic conversations from closed-API providers (OpenAI, Anthropic, Google Gemini, Azure OpenAI, AWS Bedrock, etc.) are permitted anywhere in `training/data/`.
   - `training/generate_synthetic.py` hard-blocks cloud closed-API hosts/suffixes (`BLOCKED_CLOSED_API_HOSTS`, `BLOCKED_CLOSED_API_SUFFIX_PATTERNS`), forbids HTTP redirects, and restricts `openai-compat` requests to local loopback/LAN open-weight servers or direct in-process `mlx-lm`.
   - `training/validate_dataset.py --strict-provenance` programmatically rejects records lacking permissive open licenses or containing banned closed-API provenance markers before split generation.
2. **Open-Weight Self-Play Synthesis (`Qwen 3.5`, Apache 2.0):**
   - **Draft Generator:** Local `mlx-community/Qwen3.5-35B-A3B-6bit` running Master Tutor ↔ Simulated Learner multi-turn roleplay (4–8 turns) across 8 Computer Science pillars plus general STEM/complex-concept domains.
   - **Blind Technical & Pedagogical Judge:** Local `mlx-community/Qwen3.5-27B-8bit` scoring conceptual accuracy, analogy fidelity, and hint-ladder discipline with single-model Metal eviction between passes.
3. **Human-Edited Gold Sessions:** Original study sessions exported directly from `EndymionApp` via `MemoryStore.exportGoldSessionsJSONL()`, passed via `--gold-input`, and upsampled 2× strictly inside the training split (`--gold-weight 2`) with zero cross-split leakage.
4. **Public Starter Notes (`sample-library/`):** Original CC0 / Apache 2.0 CS notes included in the repository for reproducible offline RAG testing and guided first-launch lessons.

### Target Dataset Composition (~1,500 Multi-Turn Conversations)

| Slice | Target Volume | Source | Primary Training Signal |
| :--- | :--- | :--- | :--- |
| Deep CS Tutoring Dialogues | ~800 dialogues | Local `Qwen3.5-35B-A3B` draft + `Qwen3.5-27B` judge + compiler check | Rigorous CS traces across 8 pillars, misconception repair, verified snippets |
| General Complex Concepts | ~400 dialogues | Local `Qwen3.5-35B-A3B` draft + `Qwen3.5-27B` judge | Cross-domain analogical transfer (physics, neuroscience, statistics, economics, biology) |
| Human-Edited Gold Sessions | ~150–300 sessions | Original `EndymionApp` learner sessions (2× train-only weight) | Real human confusion alignment & concise phrasing |
| Tool-Recovery, Freshness & Anti-Forgetting | ~150 examples | Open-weight tool retries, post-cutoff abstentions, Apache 2.0/MIT STEM | Prevents catastrophic forgetting; trains honest abstention + `search_study_sources` / `fetch_latest_docs` |

---

## 3. Cognitive Psychology & Neuroscience Pedagogy Design

Rather than debunked "learning styles" (VARK), Endymion's dataset supervises evidence-based learning mechanisms:

- **Cognitive Load Theory (Sweller):** Hard working-memory budget of 1–3 new interacting ideas per turn (~100–180 visible words, excluding `<think>` blocks and fenced code blocks).
- **Dual Coding Theory (Paivio & Mayer):** Core concept explanations pair plain wording with one structured `emit_visual_artifact` block (`mermaid`, `memory_layout`, `trace_table`, `code_diff`, `comparison_table`).
- **Schema Theory & Analogical Transfer (Bartlett / Gentner):** Bridges new concepts to `LearnerProfile.anchorDomains` and explicitly states where each analogy breaks down.
- **Active Retrieval & Testing Effect (Roediger & Karpicke):** Micro-checks before advancing; forbids 3 consecutive lecture turns without learner recall.
- **Prediction Error & Hypercorrection (Butterfield & Metcalfe):** Prompts learners to predict counterintuitive mechanics with 1–3 confidence ratings before revealing explanations, logging high-confidence misses via `record_learning_event`.
- **Self-Explanation / Feynman Effect (Chi et al.):** Requests concise plain-English recaps and diagnoses the exact missing invariant.
- **4-Rung Hint Ladder (ZPD / Desirable Difficulties):** (1) conceptual nudge → (2) analogy → (3) partial trace → (4) worked solution + mandatory transfer check. Rungs 1–3 are programmatically audited against answer spoilers.
- **Concrete-Representational-Abstract (Bruner):** Enforces Motivation / Failure Mode → Plain Intuition → Concrete Trace → Formal Term & Invariants → Transfer.
- **Spaced Consolidation (FSRS-5) & Interleaving:** Schedules review warm-ups and interleaves confusable primitives (e.g., mutex vs. semaphore vs. atomic CAS).

---

## 4. Schema & Typed Tool Calls

Prepared JSONL records follow standard chat format (`messages` with `system`, `user`, `assistant`, `tool` roles) and attach Endymion's 8 canonical `ToolCallFormat.qwen35` tool definitions when tool calls appear:

1. `read_learner_profile`
2. `update_learner_preference`
3. `get_concept_state`
4. `record_learning_event`
5. `search_study_sources`
6. `emit_visual_artifact`
7. `verify_code_snippet`
8. `fetch_latest_docs` *(disabled by default in Offline Mode)*

During `--prepare-splits`, multi-turn conversations are expanded into cumulative per-assistant-turn prefixes within each split (so `mask_prompt: true` supervises every tutor turn and tool call without cross-split leakage), tool arguments are decoded to structured objects matching Qwen 3.5's `chat_template.jinja`, and examples are length-bucketed.

---

## 5. Sandboxed Seatbelt Code Verification (`verify_code_snippet`)

Every executable code snippet in CS tutoring dialogues can be ground-truth verified via `training/validate_dataset.py --verify-code` (mirroring Swift's `EndymionTools.CodeSnippetVerifier`):

- Executes **Swift** (`swiftc`), **C** (`clang`), and **Python** (`/usr/bin/python3`) against the Mac's real toolchain inside an ephemeral temporary directory.
- Runs both compilation and execution inside **macOS Seatbelt (`sandbox-exec`)**:
  - Denies all outbound and inbound networking.
  - Denies filesystem writes outside the isolated temp workspace.
  - Denies reads inside `$HOME` before allowing the ephemeral workspace.
  - Enforces strict wall-clock timeouts (default 3 seconds), caps stdout/stderr, reaps entire process groups on exit/timeout, and fails closed if `sandbox-exec` is unavailable.
- Rejects any synthetic dialogue whose code fails to compile, crashes, times out, or disagrees with `expected_output`.

---

## 6. High-Precision Training, Fusing & Quantization (M1 Max → M4 Mac mini)

All adapters are trained offline on **M1 Max 64 GB** using Python `mlx-lm`, fused at high precision, and cleanly quantized for deployment on **M4 Mac mini 16 GB** and **M1 Max 64 GB** via Swift `mlx-swift-lm`:

- **Layer Coverage Check (`inspect_qwen35_keys.py`):** 3/4 of Qwen 3.5 decoder layers are **Gated DeltaNet (`linear_attn`)** and 1/4 are **full softmax attention (`self_attn`)**. Target keys are verified directly against `.safetensors` headers so Gated DeltaNet, attention, and MLP projections are all adapted.
- **Stable Qwen 3.5 Hyperparameters:** `rank: 16`, `scale: 16.0` (avoiding `mlx-lm`'s unstable `scale: 20.0` default), `dropout: 0.05`, `grad_checkpoint: true`, `mask_prompt: true`.
- **200-Step DoRA vs. LoRA Bake-Off:** Identical seed and cosine schedule comparing `qwen35_9b_m1max_dora_bakeoff.yaml` vs. `qwen35_9b_m1max_lora_bakeoff.yaml` before launching full 1,000-step runs.
- **High-Precision Fuse → Clean 4-Bit Export (`fuse_quantize_verify.py`):** Refuses accidental 4-bit-base fusing by default (preventing known Qwen 3.5 4-bit-fuse degradation); fuses `BF16` (`4B`) or `8-bit`/`BF16` (`9B`) adapters cleanly, re-quantizes via `mlx_lm.convert -q --q-bits 4` (or `mixed_4_6`), and runs greedy (`--temperature 0.0`) Python-vs-Swift parity verification against `endymion-cli smoke`.

---

## 7. Milestone 6 & Release Evaluation Gates (`EndymionEval`)

No adapter checkpoint is promoted to release without passing automated `endymion-eval --compare <baseline.json> <candidate.json>` and `endymion-cli benchmark` checks:

| Gate | Requirement | Enforced By |
| :--- | :--- | :--- |
| **Pedagogical Fidelity Gain** | **≥ +15%** over unadapted Qwen 3.5 base (`9B` / `4B`) across 30 cognitive-pedagogy scenarios | `endymion-eval --compare` (`minPedagogicalGain: 0.15`) |
| **Deterministic Compliance** | Turn word ceiling ≥ 90%, dual coding on core turns ≥ 85%, active check before advancing ≥ 90%, valid tool JSON ≥ 98% | `EndymionEval.PedagogicalFidelitySuite` |
| **Deep CS & Compiler Accuracy** | 40 CS probes including 24 live Seatbelt-verified C/Swift/Python programs | `EndymionEval.CSAccuracySuite` |
| **Personalization & Hypercorrection** | Anchor-domain shift measurably changes analogies; high-confidence errors log misconceptions & shorten FSRS intervals | `EndymionEval.RegressionSuites` |
| **Anti-Forgetting Gate** | **≤ 3%** drop across 20 general coding & logic prompts vs. unadapted base | `endymion-eval --compare` (`maxAntiForgettingDrop: 0.03`) |
| **16 GB Companion RAM Gate** | **< 11,264 MiB (11.0 GiB)** peak Metal RAM with zero SSD swap on M4 Mac mini 16 GB | `endymion-cli benchmark` (`within16GBCompanionBudget`) |

---

## 8. Limitations, Privacy & Licensing

- **Offline-First Scope:** Adapters encode *how to teach*, not up-to-date API facts. Users studying post-cutoff frameworks should index local DocC/Markdown/PDFs into `EndymionRAG` or opt into cached `fetch_latest_docs`.
- **Privacy:** User SQLite databases, study PDFs, and raw personal Gold exports are gitignored and never uploaded unless a contributor explicitly reviews and publishes sanitized examples.
- **License & Attribution:** Code, dataset scripts, starter notes, and released adapters are licensed under the **Apache License 2.0**. See repository root `LICENSE` and `NOTICE` for attributions covering Qwen 3.5 (Apache 2.0), `mlx-swift-lm` / `mlx-lm` (MIT), `swift-huggingface` / `swift-transformers` (Apache 2.0), and `GRDB.swift` (MIT).
