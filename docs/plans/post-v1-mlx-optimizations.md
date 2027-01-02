# Post-v1 Local LLM & MLX Optimizations (Tier 1 & Tier 2 — A/B Gated)

Status: approved (queued strictly after Milestone 6 completion)

> **Execution Gate:** Do **not** start implementing any step below until the active Milestone 6 LoRA vs. DoRA bake-off, `4B`/`9B` fuse + 4-bit export, parity verification, and `endymion-eval --compare` finish cleanly.
>
> **A/B Ship-or-Drop Rule:** Every optimization below is developed in an isolated feature branch (`.worktrees/opt-<step>`), reviewed by `code-reviewer`, and evaluated via a controlled **A (control) vs. B (treatment)** benchmark using identical prompts, seeds, `temperature = 0.0` (where applicable), and the same `Qwen3.5-27B-6bit` blind judge. **A feature merges into `main` ONLY if it clears its objective A/B gate**; if it fails or shows negligible gain, we log the measured numbers here and discard the branch.

## Goal

Measurably improve Endymion's tutoring fidelity, tool-calling reliability, memory efficiency, and resume speed across **M4 Mac mini 16 GB**, **M1 Max 64 GB**, and the upcoming **M5 Ultra 256 GB** using only proven Tier 1 & Tier 2 Apple MLX / Local LLM optimizations (zero new third-party dependencies), keeping strictly those that beat their control in objective A/B testing.

## Approach

Commit exclusively to **Tier 1 (highest ML/system gain, highest credibility)** and **Tier 2 (high-trust product/UX wins)**, backed by first-party primitives already present in `mlx-swift-lm 3.33.0` (`TurboQuantKVCache`, `WiredSumPolicy`, `GenerationComponents.appendingLogitProcessor`, `LoRAContainer`) and `mlx-lm 0.32.2` (`dynamic_quant`, `dwq`, LoRA/DoRA tuner):

- **Main alternative rejected:** Shipping all community optimizations blindly (including Tier 3 speculative/MTP decoding on Qwen 3.5's Gated DeltaNet states, `Muon` on small-rank LoRA, or a cross-encoder RAG reranker before library size justifies it) without isolated A/B gates — risks adding complexity, RAM pressure, or subtle regressions on 16 GB Macs without proven upside.

## Hardware Applicability (Committed Scope)

| Step | Tier | M4 Mac mini (16 GB) | M1 Max (64 GB) | M5 Ultra (256 GB) |
| :--- | :---: | :---: | :---: | :---: |
| 1. Learned Quantization (`mixed_4_6` / `dynamic_quant` / `dwq`) | Tier 1 | **Yes (runs — biggest win)** | **Yes (calibrates & runs)** | Optional |
| 2. TurboQuant Hybrid KV Cache + `WiredSumPolicy` | Tier 1 | **Yes (biggest win)** | **Yes** | Optional (FP16 KV) |
| 3. Schema-Constrained `<tool_call>` Decoding | Tier 1 | **Yes (`100%` tool JSON)** | **Yes** | **Yes** |
| 4. Preference Pairs + Reference-Free ORPO Polish | Tier 1 | **Yes (runs polished weights)** | **Yes (trains & runs)** | **Yes (fastest training)** |
| 5. Auto-Verify Fenced Code Safety Net | Tier 2 | **Yes** | **Yes** | **Yes** |
| 6. Runtime LoRA/DoRA Adapter Hot-Swap (`LoRAContainer`) | Tier 2 | **Yes (saves 5+ GB/adapter)** | **Yes** | **Yes** |
| 7. Multi-Session LRU Prompt Cache + `ultra256GB` Tier | Tier 2 | **Yes (`2 GiB` LRU cache)** | **Yes (`8 GiB` LRU cache)** | **Yes (unlocks 122B–400B)** |

---

## Steps (With Objective A/B Ship-or-Drop Gates)

### Step 1 — Calibrated Mixed-Bit & Learned Quantization Sweep (`mixed_4_6`, `dynamic_quant`, `dwq`)
- **Build:** Add `--quant-method {convert,dynamic_quant,dwq}` to [fuse_quantize_verify.py](../../training/fuse_quantize_verify.py) supporting uniform `4-bit`, `--quant-predicate mixed_4_6`, `mlx_lm dynamic_quant --low-bits 4 --high-bits 6`, and cascaded `mlx_lm dwq --bits 4 --group-size 32` calibrated on Endymion's training split (with `mx.disable_compile()` and `--max-seq-length 512` for M1 Max memory safety).
- **Objective A/B Test:**
  - **Control (A):** Uniform `4-bit` (`q_group_size=64`) fused Milestone 6 export (`9B` and `4B`).
  - **Treatments (B1/B2/B3):** `mixed_4_6`, `dynamic_quant`, and `dynamic_quant -> dwq` exported from the **exact same fused checkpoint**, compared via full `endymion-eval` (same `Qwen3.5-27B-6bit` judge) + `endymion-cli benchmark --runs 3 --temperature 0.0`.
- **Ship-or-Drop Gate:** Adopt the winning B variant as default export **only if** `peakMemoryMiB < 11,264.0 MiB` (16 GB budget), decode speed stays `>= 85%` of A, AND (`overallFidelity` or `csAccuracy` improves by `>= +2.0%` with `antiForgetting` drop `<= 0%`).
- **Done when:** `/usr/bin/python3 -m unittest discover -s training/tests -v` passes AND the A/B comparison table (`4-bit` vs. `mixed_4_6` vs. `dynamic_quant`/`dwq`) is recorded with a clear Keep/Drop verdict.

### Step 2 — TurboQuant Hybrid KV Cache & `WiredSumPolicy` Memory Tickets (`EndymionInference`)
- **Build:** Add `.turboQuant(bits:)` to `HybridCachePolicy` ([Qwen35HybridCache.swift](../../Sources/EndymionInference/Qwen35HybridCache.swift)) using `MLXLMCommon`'s `TurboQuantKVCache` on the 1/4 full-attention layers (explicitly keeping 3/4 Gated DeltaNet `.recurrent` caches in FP16 via `KVCacheTree`), and wrap `Qwen35Engine` decode turns in tier-capped `WiredSumPolicy` tickets (`10 GiB` on 16 GB mini, `44 GiB` on 64 GB M1 Max).
- **Objective A/B Test:**
  - **Control (A):** Current affine `4-bit`/`8-bit` full-attention KV cache without wired tickets.
  - **Treatment (B):** TurboQuant `4-bit` (and `3-bit` stress check) full-attention KV + `WiredSumPolicy`, run on identical 4k–8k multi-turn transcripts (`temperature = 0.0`), `endymion-cli benchmark --runs 3`, and `endymion-eval`.
- **Ship-or-Drop Gate:** Merge **only if** peak RAM is `<= A` (or measurably reduces memory pressure on 16 GB tier), decode speed is `>= 95%` of A, prefix-snapshot reload stays 100% valid, AND zero `endymion-eval` accuracy/fidelity regression (`delta >= 0%`).
- **Done when:** `swift test --build-system native --filter EndymionInferenceTests` passes AND the controlled A/B long-context benchmark + `endymion-eval` diff clear the gate.

### Step 3 — Pure-Swift Schema-Constrained `<tool_call>` Decoding (`EndymionInference`)
- **Build:** Implement pure-Swift `ToolCallGrammarState` + `ToolCallGrammarLogitProcessor: LogitProcessor` (precomputed per-tokenizer 248k-vocab token-class table for `< 1 ms`/token masking) wired through `GenerationComponents().appendingLogitProcessor` in `Qwen35Engine` behind `constrainedToolDecoding: Bool = true`, engaging strictly inside `<tool_call>...</tool_call>` spans for all 8 Endymion tools.
- **Objective A/B Test:**
  - **Control (A):** `constrainedToolDecoding = false` on `Qwen3.5-4B-MLX-4bit` and `Qwen3.5-9B-MLX-4bit` (full 30-scenario `endymion-eval --suite pedagogy` + `endymion-cli benchmark`).
  - **Treatment (B):** `constrainedToolDecoding = true` on the exact same models, prompts, and blind judge.
- **Ship-or-Drop Gate:** Merge **only if** `Valid Tool JSON` hits **`100.0%`** (up from `91.7%` on 4B / `97.1%` on 9B), per-token decode speed overhead is **`<= 3%` (`< 1 ms/tok`)**, and `Blind Rubric Avg` / prose compliance show zero regression (`delta >= 0%`).
- **Done when:** `swift test --build-system native --filter EndymionInferenceTests` passes exhaustive grammar state-machine tests AND the 30-scenario A/B run clears all three metrics.

### Step 4 — Preference Pair Harvester & Reference-Free ORPO Polish (`training/`)
- **Build:**
  1. Add `--rejected-out <path>` to [generate_synthetic.py](../../training/generate_synthetic.py) so judge-rejected drafts (with `fatal_flaws`) and deterministic validator rejects (`word_ceiling_exceeded`, `missing_dual_coding_artifact`, `hint_ladder_spoiler`) are preserved cleanly.
  2. Add `training/build_preference_pairs.py` producing zero-leakage Apache 2.0 `(prompt, chosen, rejected)` JSONL pairs (`<= 2048` tokens, strict provenance).
  3. Add `training/train_preference_qwen35.py` (reference-free ORPO with `mx.disable_compile()` and sequential chosen/rejected micro-batch accumulation so peak Metal RAM stays `<= 30 GB` on M1 Max 64 GB) + `training/configs/qwen35_9b_m1max_orpo.yaml`.
- **Objective A/B Test:**
  - **Control (A):** Winning Milestone 6 **SFT-only** fused & quantized checkpoint (`9B` / `4B`).
  - **Treatment (B):** **SFT + ORPO** fused & quantized with the exact same quantization recipe, evaluated head-to-head via `endymion-eval --compare A.json B.json` under the identical `Qwen3.5-27B-6bit` judge.
- **Ship-or-Drop Gate:** Adopt ORPO weights **only if** `overallFidelity` improves by **`>= +3.0%`** (or Word Ceiling / Visual Core / Hint Non-Spoiler improve materially) AND `antiForgetting` drops by **`<= 1.0%`** AND `csAccuracy` does not regress.
- **Done when:** `cd training && uv run python -m unittest discover -s tests -v` passes AND `endymion-eval --compare A.json B.json` produces an objective Keep/Drop decision.

### Step 5 — Opt-In Auto-Verify Fenced Code Safety Net (`EndymionCore` + `EndymionUI`)
- **Build:** Add opt-in `autoVerifyFencedCode: Bool` in `TutorOrchestrator` that extracts runnable fenced `c`/`swift`/`python` blocks when the tutor did not already invoke `verify_code_snippet`, runs them through our Seatbelt `CodeSnippetVerifier`, and displays a live `Verified` / `Compile Error` badge in `DualCodingCanvasView` (leaving zero overhead when toggled off).
- **Objective A/B Test:**
  - **Control (A):** `autoVerifyFencedCode = false` (model-initiated tool calls only).
  - **Treatment (B):** `autoVerifyFencedCode = true` evaluated on a deterministic 20-snippet benchmark (10 valid C/Swift/Python blocks + 10 subtly broken/hallucinated blocks emitted without a tool call) plus latency measurement.
- **Ship-or-Drop Gate:** Merge **only if** B catches **`10/10` broken snippets** with **`0/10` false failures** on valid code, respects Seatbelt isolation & timeout bounds, and adds `0 ms` when disabled.
- **Done when:** `swift test --build-system native --filter "EndymionCoreTests|EndymionUITests"` passes the 20-snippet A/B verification suite.

### Step 6 — Dynamic Runtime LoRA/DoRA Adapter Hot-Swap (`EndymionInference` + `EndymionUI`)
- **Build:** Add optional `adapterDirectory: URL?` support to `Qwen35Engine` via `MLXLMCommon`'s `ModelAdapterFactory` / `LoRAContainer` (clean load/enable/unload + prefix-cache invalidation on switch) and expose an adapter selector in `ModelSetupSheetView`.
- **Objective A/B Test:**
  - **Control (A):** Fused `4-bit` checkpoint (`~5.5 GB` per variant).
  - **Treatment (B):** Base checkpoint + runtime-loaded `LoRAContainer` (`~150 MB` adapter), compared via `endymion-cli benchmark --runs 3 --temperature 0.0` (tok/s, load time, peak RAM) + greedy output parity check (`SequenceMatcher >= 0.95`).
- **Ship-or-Drop Gate:** Merge **only if** greedy output matches fused (`>= 0.95` similarity), peak RAM stays `< 11,264.0 MiB` on 16 GB tier, and adapter switching leaves zero leaked Metal memory. If dynamic decode is slower than fused, keep fused as the recommended daily default and label dynamic mode transparently as *"Multi-Adapter Hot-Swap"* with measured tok/s delta.
- **Done when:** `swift test --build-system native --filter "EndymionInferenceTests|EndymionUITests"` passes AND the fused vs. dynamic A/B benchmark table is recorded.

### Step 7 — Persistent Multi-Session LRU Prompt Cache & `ultra256GB` Model-Agnostic Readiness (`EndymionInference` + `EndymionUI`)
- **Build:**
  1. Extend `PrefixSnapshotStore` with bounded disk-quota LRU turn-boundary `.safetensors` session snapshots (`2 GiB` cap on 16 GB, `8 GiB` cap on 64 GB+, validated by exact `modelID + prefixHash + turnCount + topology`, never mutating snapshotted Gated DeltaNet arrays).
  2. Add `HardwareTier.ultra256GB` (`>= 192 GiB`, full FP16 KV cache, `32k` context, `16 GiB` MLX cap) to [HardwareProfile.swift](../../Sources/EndymionInference/HardwareProfile.swift) and configurable model-family `ToolCallFormat` resolution in `Qwen35Engine` for non-Qwen frontier `mlx-swift-lm` models when the M5 Ultra 256 GB arrives.
- **Objective A/B Test:**
  - **Control (A):** Static system-prefix cache only (re-prefills 6-turn history on session reopen).
  - **Treatment (B):** Turn-boundary session snapshot reload on the exact same 6-turn session (`temperature = 0.0`), measuring time-to-first-token (TTFT), disk usage under LRU cap, and exact greedy token equivalence.
- **Ship-or-Drop Gate:** Merge **only if** resume TTFT drops by **`>= 40%`**, greedy output after reload is **100% identical to A** (proving zero Gated DeltaNet state drift!), and LRU disk quota eviction is verified by unit tests.
- **Done when:** `swift test --build-system native` and `./script/verify-release.sh` pass (`exit 0`) AND the A/B resume TTFT + equivalence proof passes.

---

## Tests

- **Headless Swift (`swift test --build-system native`):** TurboQuant/WiredSumPolicy config & cap tests, exhaustive 8-tool `ToolCallGrammarState` tests, 20-snippet `autoVerifyFencedCode` tests, `LoRAContainer` lifecycle & cache-invalidation tests, session-snapshot LRU quota & corruption-rejection tests, and `HardwareTier.ultra256GB` detection tests.
- **Headless Python (`/usr/bin/python3 -m unittest discover -s training/tests -v`):** `dynamic_quant`/`dwq` command-plan + 4-bit refusal tests, preference-pair provenance & zero-leakage split tests, ORPO finite-gradient tests.
- **Controlled Live Metal A/B Runs (`./script/run-cli.sh` & `./script/run-eval.sh`):** One saved Control (A) vs. Treatment (B) scorecard/benchmark pair per step before any branch is merged into `main`.

## Risks & unknowns

- **TurboQuant prefix snapshot serialization:** Must verify in Step 2 whether `TurboQuantKVCache` serializes cleanly into `.safetensors` or should compress post-reload from FP16/affine static snapshots.
- **Grammar `LogitProcessor` overhead on 248k vocab:** Naive per-token string scanning over 248,320 tokens would stall decode; Step 3 must precompute compact token-class ID arrays once at tokenizer load and enforce the `<= 3%` (`< 1 ms/tok`) A/B latency gate.
- **DWQ & ORPO memory ceiling under `mlx-lm 0.32.x`:** Both must disable `mx.compile`, keep `max_seq_length <= 2048` (`<= 512` for DWQ), and compute chosen/rejected passes sequentially (`batch_size = 1`) to stay safely under 48 GB on M1 Max 64 GB.

## Deferred / Stretch (Tier 3 — Explicitly Out of Scope For Now)

Revisit only after Tier 1 & Tier 2 complete (or once the M5 Ultra 256 GB arrives):
- **Stage-2 Cross-Encoder RAG Reranker (`MLXLMCommon.Reranker`):** Worth revisiting once user PDF libraries grow to dozens of textbooks (hundreds of chunks); hybrid FTS5 + `Accelerate` `Int8` RRF already hits `< 5 ms` top-3 accuracy on current library sizes.
- **`Muon` Optimizer for LoRA (`optimizer: "muon"`):** Optional 20-step side experiment later; low-rank `r=16` SFT evidence vs. `AdamW` is currently mixed.
- **Speculative & Qwen MTP Decoding (`SpeculativeDecodingConfig` / `MTPDrafterContainer`):** High upside on `27B` / `122B+` pure-attention or native-MTP checkpoints on M5 Ultra 256 GB, but Qwen 3.5 Gated DeltaNet recurrent-state rollback support is immature today.

## Progress

- [ ] Step 1: Calibrated mixed-bit (`mixed_4_6`) & learned (`dynamic_quant` / `dwq`) quantization A/B sweep
- [ ] Step 2: TurboQuant hybrid KV cache & `WiredSumPolicy` memory tickets A/B benchmark
- [ ] Step 3: Pure-Swift schema-constrained `<tool_call>` `LogitProcessor` A/B test (`100%` Valid Tool JSON gate)
- [ ] Step 4: Preference pair harvester & reference-free ORPO polish A/B eval (`endymion-eval --compare`)
- [ ] Step 5: Opt-in auto-verify fenced code safety net A/B test (20-snippet catch rate)
- [ ] Step 6: Dynamic runtime LoRA/DoRA adapter hot-swap A/B benchmark (fused vs. dynamic)
- [ ] Step 7: Persistent multi-session LRU prompt cache A/B resume benchmark & `ultra256GB` tier
