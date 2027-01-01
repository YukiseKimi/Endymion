# Endymion

An open-source, fully offline **personalized cognitive tutor** for Apple Silicon built in Swift 6, SwiftUI, and Apple MLX (`mlx-swift-lm`), powered by Qwen 3.5 and grounded in cognitive psychology and neuroscience.

## Architecture

Endymion separates three concerns so teaching quality improves without stale weights or hallucinations:

1. **Learner Memory (`EndymionMemory`)** — Single-file SQLite (`GRDB.swift`) tracking your `LearnerProfile` (anchor domains, abstraction direction, pacing, cognitive budget, depth), prerequisite concept DAG, `MisconceptionLog`, and a pure-Swift **FSRS** spaced-repetition scheduler.
2. **Source Grounding & Freshness (`EndymionRAG` + `EndymionTools`)** — Structure-aware `PDFKit`/Markdown/DocC chunking, `MLXEmbedders`, SQLite FTS5 + CPU/AMX `Accelerate` `Int8` vector search (Reciprocal Rank Fusion), sandboxed `verify_code_snippet` execution, and opt-in offline-cached web docs.
3. **Teaching Policy (`EndymionPedagogy` + `EndymionInference`)** — Pedagogical turn state machine, 4-rung hint ladder, phase-gated `<think>` budgets, and Qwen 3.5 hybrid Gated DeltaNet cache management across M1 Max 64 GB and M4 Mac mini 16 GB profiles.

See [docs/plans/endymion-plan.md](docs/plans/endymion-plan.md) for the full architecture and milestone roadmap.

## Building & Running

### SwiftPM Build & Headless Unit Tests

```bash
swift build --build-system native
swift test --build-system native
```

### Running the MLX Smoke Test (`endymion-cli`)

Use `script/run-cli.sh` (which builds via `xcodebuild -skipMacroValidation` with the Metal Toolchain so `mlx.metallib` is compiled alongside the binary):

```bash
./script/run-cli.sh smoke
```

Optional flags:

```bash
./script/run-cli.sh smoke --model mlx-community/Qwen3.5-4B-MLX-4bit --prompt "Explain false sharing in 2 plain sentences." --max-tokens 128
```

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
Starter study notes in `sample-library/` are dedicated under CC0 1.0 Universal.
