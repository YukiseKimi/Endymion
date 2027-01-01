# Endymion

An open-source (Apache 2.0), fully offline **personalized cognitive tutor** for Apple Silicon built in Swift 6, SwiftUI, and Apple MLX (`mlx-swift-lm`), powered by Qwen 3.5 and grounded in cognitive psychology and neuroscience.

## Architecture

Endymion separates three concerns so teaching quality improves without stale weights or hallucinations:

1. **Learner Memory (`EndymionMemory`)** — Single-file SQLite (`GRDB.swift`) tracking your `LearnerProfile` (anchor domains, abstraction direction, pacing, cognitive budget, depth), prerequisite concept DAG (with cycle prevention), `MisconceptionLog`, Gold-turn dataset exports, and a pure-Swift **FSRS-5** spaced-repetition scheduler.
2. **Source Grounding & Verification (`EndymionRAG` + `EndymionTools`)** — Structure-aware `PDFKit`/Markdown/DocC chunking, `MLXEmbedders`, SQLite FTS5 + CPU/AMX `Accelerate` `Int8` vector search (Reciprocal Rank Fusion), macOS Seatbelt-sandboxed `verify_code_snippet` (`swift` / `clang` / `python3`), and opt-in SSRF-hardened `fetch_latest_docs`.
3. **Teaching Policy, Runtime & App (`EndymionPedagogy`, `EndymionInference`, `EndymionCore`, `EndymionEval`, `EndymionServer`, `EndymionUI`)** — 10-phase pedagogical state machine, 4-rung hint ladder, phase-gated `<think>` budgets, Qwen 3.5 hybrid Gated DeltaNet cache management across M1 Max 64 GB and M4 Mac mini 16 GB profiles, an automated 4-suite benchmark harness (`endymion-eval`), a local HTTP/Bonjour LAN server (`endymion-server`), a native 3-column macOS SwiftUI workspace (`EndymionApp`), and an isolated offline Python `mlx-lm` LoRA/DoRA training toolkit (`training/`).

See [docs/plans/endymion-plan.md](docs/plans/endymion-plan.md) for the full architecture and milestone roadmap.

## Building & Testing

### Headless Swift Build & Unit Tests

```bash
swift build --build-system native
swift test --build-system native
```

### Offline Python Training Toolkit Tests

```bash
/usr/bin/python3 -m unittest discover -s training/tests -v
```

See [training/README.md](training/README.md) for the complete M1 Max 64 GB `mlx-lm` LoRA/DoRA workflow (`inspect_qwen35_keys.py`, `validate_dataset.py`, `generate_synthetic.py`, `fuse_quantize_verify.py`).

## Running Endymion with Metal Shaders (`xcodebuild`)

Use the `script/run-*.sh` helpers (which build via `xcodebuild -skipMacroValidation` with the macOS Metal Toolchain so `mlx.metallib` is compiled alongside each binary; set `ENDYMION_BUILD_CONFIG=Release` for maximum decode throughput):

### 1. CLI Smoke & Tool-Calling Check (`endymion-cli`)

```bash
./script/run-cli.sh hardware
./script/run-cli.sh smoke --model mlx-community/Qwen3.5-4B-MLX-4bit --temperature 0.0
ENDYMION_BUILD_CONFIG=Release ./script/run-cli.sh tool-smoke --model mlx-community/Qwen3.5-9B-MLX-4bit
```

`--model` accepts either a Hugging Face MLX model ID or a local fused/quantized checkpoint directory.

### 2. Evaluation Harness (`endymion-eval`)

```bash
# Fast headless mock verification across all 4 suites
swift run --build-system native endymion-eval --mode mock

# Live Metal evaluation with two-phase candidate-before-judge unloading
ENDYMION_BUILD_CONFIG=Release ./script/run-eval.sh \
  --model mlx-community/Qwen3.5-9B-MLX-4bit \
  --judge mlx-community/Qwen3.5-9B-MLX-4bit \
  --limit 2 \
  --out /tmp/endymion-eval-baseline.json

# Compare two scorecards against Milestone 6 release gates
swift run --build-system native endymion-eval --compare baseline.json candidate.json
```

### 3. Native macOS Tutor Workspace (`EndymionApp`)

```bash
ENDYMION_BUILD_CONFIG=Release ./script/run-app.sh
```

### 4. Local / Home-LAN Server (`endymion-server`)

```bash
# Safe loopback default (127.0.0.1:8420)
ENDYMION_BUILD_CONFIG=Release ./script/run-server.sh --model mlx-community/Qwen3.5-9B-MLX-4bit

# Home LAN mode (requires explicit --token and publishes Bonjour _endymion._tcp)
ENDYMION_BUILD_CONFIG=Release ./script/run-server.sh \
  --bind-lan \
  --token "$ENDYMION_SERVER_TOKEN" \
  --model mlx-community/Qwen3.5-9B-MLX-4bit
```

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
Starter study notes in `sample-library/` are dedicated under CC0 1.0 Universal.
