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
