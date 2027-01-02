# Endymion — Agent & Project Conventions

## Overview

Endymion is an open-source (Apache 2.0), fully offline personalized cognitive tutor for Apple Silicon written in Swift 6, SwiftUI, and Apple MLX (`mlx-swift-lm`), using Qwen 3.5 models and an isolated offline Python `mlx-lm` LoRA/DoRA training pipeline.

Active plan and progress checklist: [docs/plans/endymion-plan.md](docs/plans/endymion-plan.md).

## Build & Test

- **Headless build:** `swift build --build-system native`
- **Headless unit tests (no Metal GPU required for non-inference targets):** `swift test --build-system native`
- **Targeted unit tests:** `swift test --build-system native --filter EndymionMemoryTests` (etc.)
- **MLX CLI runs (compiles Metal shaders via `xcodebuild`):** `./script/run-cli.sh smoke`

## Architecture Boundaries

- Keep pure logic (memory, pedagogy, RAG indexing/search, sandbox tools, core orchestration) decoupled from `mlx-swift-lm` via protocols so headless `swift test` stays fast and deterministic without loading weights or compiling Metal shaders.
- Never commit PDFs, user SQLite databases, `.safetensors` weights, or closed-API synthetic data (`LICENSE` is Apache 2.0).

## Known Pitfalls

- **Swift 6.4 / Xcode 27.3 `swiftbuild` + Metal Toolchain:** The default `swiftbuild` backend in Swift 6.4 invokes Xcode's `metal` stub without the mounted Metal Toolchain cryptex, failing on `mlx-swift`'s `.metal` files. Use `--build-system native` for headless `swift build` / `swift test`, and use `./script/run-cli.sh` (`xcodebuild -skipMacroValidation`) whenever running MLX executables that need compiled `mlx.metallib`.
- **Qwen 3.5 hybrid cache:** 3/4 layers are Gated DeltaNet recurrent states and 1/4 are full softmax attention. Quantize only full-attention KV caches; keep recurrent states in FP16/BF16 and never mutate tokens inside a snapshotted prefix.
- **M4 Mac mini 16 GB:** Keep `MLX.Memory.cacheLimit` tightly capped (256–512 MB) and run vector search on CPU/AMX (`Accelerate`) rather than Metal GPU.
- **Qwen 3.5 `mlx-lm` training sequence cap & `mx.compile` on M1 Max 64 GB:** During `model.train()`, `mlx-lm 0.32.x`'s `GatedDeltaNet` disables the fused Metal kernel (`use_kernel=not self.training`) and runs an unrolled FP32 Python recurrence loop across all 24 layers (`+5.0 GB` per `+512` tokens: `29.9 GB` peak at `2048` vs Metal OOM `>50 GB` at `4096`). Moreover, `mlx_lm.tuner.trainer`'s default `@mx.compile` over those 24 unrolled recurrence loops triggers `kIOGPUCommandBufferCallbackErrorOutOfMemory` even at `2048` tokens. Always launch Qwen 3.5 training via `uv run python training/train_qwen35.py --config ...` (calls `mx.disable_compile()`, verified `28.01 GB` peak RAM at `2048` tokens), keep `max_seq_length` in the safe `2048–2560` range (`2560` verified `36.63 GB` AdamW / `45.33 GB` full 112-step peak on M1 Max 64 GB, fitting full `PromptCompiler` + 7 offline tools + concise `<think>` + post-tool prose cleanly), set `clear_cache_threshold: 2000000000`, and compact records to `<= max_seq_length` so `mask_prompt: true` never clips supervised assistant turns.
- **Qwen 3.5 `<think>\n` vs `<think>\n\n` BPE pitfall (`enabled: true` turns):** When `### Thinking Budget` has `enabled: true`, EVERY trained assistant turn — **both `tool_calls` turns and final prose turns** — MUST preserve a non-empty closed `<think>...</think>` block (never strip `<think>` to save tokens; leaving `content: ""` on `enabled: true` `tool_calls` turns trains Qwen 3.5 to never emit `<tool_call>` after `<think>\n`). Stripping `<think>` on `enabled: true` turns makes Qwen 3.5's chat template render empty `<think>\n\n</think>\n\n` (`id=271`), training the model to write visible answers directly after inference's prefilled `<think>\n` (`id=198`) without emitting `</think>`, which causes `mlx-swift-lm`'s `ReasoningEventEmitter` (`reasoningPrimedInside == true`) to route the entire visible reply into `reasoningText` and return an empty `answerText`.
- **`mlx-lm` LoRA `scale` multiplier & `lr_schedule` precedence:** `mlx_lm.tuner.lora.LoRALinear.__call__` computes `y + (self.scale * z)` directly without dividing by `rank` (NOT `alpha / rank`). At `scale: 16.0`, empirically calibrated LRs are `1.0e-5` for Qwen 3.5 `9B` (effective `1.6e-4`; converged monotonically `val 0.918 -> 0.775` vs `5.0e-5` overshooting `0.918 -> 0.992`) and `1.5e-5` for `4B`. Additionally, `mlx_lm.lora.train_model` gives `lr_schedule` precedence over CLI `--learning-rate`, so any LR change must update `lr_schedule.arguments` in the YAML config.
