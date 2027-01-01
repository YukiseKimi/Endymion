# Endymion Offline Training Toolkit (`mlx-lm` on Apple Silicon)

Isolated Python (`uv`) offline fine-tuning toolkit for Endymion's Milestone 6 **Qwen 3.5 LoRA/DoRA** pipeline. Designed to run on **M1 Max 64 GB** (high-precision BF16/8-bit adapter training → high-precision fuse → clean 4-bit/mixed-bit re-quantization) and deploy cleanly onto **M4 Mac mini 16 GB** via Swift `mlx-swift-lm`.

> **License Hygiene (Apache 2.0):** Every training dialogue MUST come from local open-weight **Qwen 3.5** models (`35B-A3B` draft + `27B` judge), Apache 2.0/MIT/CC0 STEM material, or your own human-edited Endymion Gold Sessions. Never feed closed-API outputs (OpenAI / Anthropic / Gemini) into `training/data/`. Both `training/data/` and `training/runs/` are gitignored and must never be committed.

---

## Setup (`uv`)

```bash
cd training
uv sync
```

All validation, key-inspection (`--model` only requires stdlib; `--config` uses `PyYAML`), and dry-run scripts also run cleanly under macOS's system Python (`/usr/bin/python3`) or `uv run python` without installing `mlx-lm` or touching the GPU.

---

## End-to-End M1 Max 64 GB Pipeline

### 1. Inspect Qwen 3.5 Layer Keys (Zero GPU Memory)

Because **3/4 of Qwen 3.5 decoder layers are Gated DeltaNet (`linear_attn`)** and **1/4 are full softmax attention (`self_attn`)**, always verify your local checkpoint's exact linear projection keys BEFORE launching training so Gated DeltaNet layers are never silently skipped:

```bash
cd training
python3 inspect_qwen35_keys.py \
  --model /path/to/local/Qwen3.5-9B-8bit \
  --config configs/qwen35_9b_m1max_8bit.yaml \
  --config configs/qwen35_9b_m1max_lora_bakeoff.yaml \
  --config configs/qwen35_9b_m1max_dora_bakeoff.yaml

python3 inspect_qwen35_keys.py \
  --model /path/to/local/Qwen3.5-4B \
  --config configs/qwen35_4b_m1max_bf16.yaml
```

The script reads only `model.safetensors.index.json` or `.safetensors` binary headers (0 MiB GPU RAM) and exits non-zero if any Gated DeltaNet, full-attention, or MLP layer family would be skipped, if any configured key is absent, or if unsafe `scale: 20.0` defaults are present.

---

### 2. Generate Apache 2.0 Self-Play Dialogues (`35B-A3B` Draft + `27B` Judge)

First preview the scenario plan and verify all prompt templates and all 8 canonical Endymion tool schemas with zero network/model load:

```bash
cd training
python3 generate_synthetic.py --dry-run --count 1350
```

Then start your local OpenAI-compatible server (`mlx_lm.server` or `oMLX` on `127.0.0.1:8080`) or pass `--backend mlx-lm` and run under `caffeinate`:

```bash
cd training
caffeinate -dimsu uv run python generate_synthetic.py \
  --backend openai-compat \
  --base-url http://127.0.0.1:8080/v1 \
  --generator-model mlx-community/Qwen3.5-35B-A3B-6bit \
  --judge-model mlx-community/Qwen3.5-27B-8bit \
  --count 1350 \
  --output data/raw/synthetic_qwen35.jsonl
```

Export your own human-edited Gold Sessions from `EndymionApp` / `EndymionMemory` (`exportGoldSessionsJSONL()`) to `data/raw/gold_sessions.jsonl`.

---

### 3. Validate Quality Gates, Verify Code & Prepare Length-Bucketed Splits

Run schema/role checks, closed-API provenance guards, cognitive-load prose ceilings (ignoring `<think>` and fenced code blocks), Hint Ladder rung 1–3 anti-spoiler checks, dual-coding checks, sandboxed compiler checks (`--verify-code`), cross-split leakage detection, **2× Gold upsampling (train-only)**, and **length-bucketing**:

```bash
cd training
python3 validate_dataset.py \
  --input data/raw/synthetic_qwen35.jsonl \
  --gold-input data/raw/gold_sessions.jsonl \
  --strict-provenance \
  --strict-tools \
  --verify-code \
  --prepare-splits \
  --drop-invalid \
  --gold-weight 2 \
  --output-dir data/prepared
```

Verify the final prepared splits have zero leakage or schema issues:

```bash
python3 validate_dataset.py --data-dir data/prepared --strict-tools
```

---

### 4. 200-Step `DoRA` vs. `LoRA` Bake-Off (M1 Max 64 GB)

Before committing to a 1,000-step overnight run, compare **DoRA** vs. **LoRA** on identical seed, rank (`16`), scale (`16.0` — never `mlx-lm`'s unstable default `20.0`), and Gated DeltaNet + attention + MLP target keys under `caffeinate -dimsu`:

```bash
cd training

# Candidate A: 200-step DoRA bake-off (uses train_qwen35.py -> mx.disable_compile() for Gated DeltaNet stability)
caffeinate -dimsu uv run python train_qwen35.py \
  --config configs/qwen35_9b_m1max_dora_bakeoff.yaml

# Candidate B: 200-step LoRA bake-off (identical warmup: 10, cosine decay: 190)
caffeinate -dimsu uv run python train_qwen35.py \
  --config configs/qwen35_9b_m1max_lora_bakeoff.yaml
```

Compare validation loss curves and `EndymionEval` pedagogical fidelity scores, then use the winning `fine_tune_type` (`dora` or `lora`) for the full 1,000-step runs below.

---

### 5. Full High-Precision Training on M1 Max 64 GB

Always run under `caffeinate -dimsu` to prevent macOS sleep/throttling; checkpoints save every 100 steps into gitignored `runs/`.

**Primary 9B model** (8-bit ~10 GB base; or swap `model` to BF16 `Qwen/Qwen3.5-9B` ~18 GB base):

```bash
cd training
caffeinate -dimsu uv run python train_qwen35.py \
  --config configs/qwen35_9b_m1max_8bit.yaml
```

**Compact 4B companion model** (full BF16 ~8 GB base on M1 Max → 4-bit ~2.5 GB for M4 Mac mini 16 GB):

```bash
cd training
caffeinate -dimsu uv run python train_qwen35.py \
  --config configs/qwen35_4b_m1max_bf16.yaml
```

---

### 6. High-Precision Fuse → Clean 4-Bit Re-Quantize → Python/Swift Parity Check

`fuse_quantize_verify.py` refuses accidental 4-bit-base fusing by default (preventing known Qwen 3.5 4-bit-fuse degradation). Preview the exact shell pipeline with `--dry-run` first:

```bash
cd training

# Dry-run preview for 9B (8-bit base -> de-quantize fuse -> clean 4-bit quantize -> parity)
python3 fuse_quantize_verify.py \
  --model mlx-community/Qwen3.5-9B-8bit \
  --adapter-path runs/qwen35-9b-8bit-lora \
  --fused-dir output/endymion-qwen35-9b-fused-fp16 \
  --quantized-dir output/endymion-qwen35-9b-4bit \
  --q-bits 4 \
  --dry-run

# Dry-run preview for 4B (BF16 base -> BF16 fuse -> clean 4-bit quantize -> parity)
python3 fuse_quantize_verify.py \
  --model Qwen/Qwen3.5-4B \
  --adapter-path runs/qwen35-4b-bf16-lora \
  --fused-dir output/endymion-qwen35-4b-fused-bf16 \
  --quantized-dir output/endymion-qwen35-4b-4bit \
  --q-bits 4 \
  --dry-run
```

Drop `--dry-run` (and wrap with `caffeinate -dimsu uv run python ...`) to execute all three stages, or pass `--quant-predicate mixed_4_6` for mixed-bit quantization.

---

## Headless Unit Tests (No GPU / No Weights Required)

Run from the repository root using macOS's standard Python 3:

```bash
/usr/bin/python3 -m unittest discover -s training/tests -v
```
