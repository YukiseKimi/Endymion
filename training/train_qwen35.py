#!/usr/bin/env python3
"""Qwen 3.5-safe launcher for `mlx_lm.lora` on Apple Silicon (M1 Max 64 GB+).

Why this wrapper exists:
In `mlx-lm 0.32.x`, `Qwen3.5`'s 24 Gated DeltaNet (`linear_attn`) layers disable
the fused Metal kernel during training (`use_kernel=not self.training`) and fall
back to an unrolled FP32 Python recurrence (`gated_delta_ops`). Under `mlx_lm`'s
default `@mx.compile` step wrapper, fusing all 24 unrolled recurrence graphs
exhausts macOS's wired Metal command-buffer pool (`kIOGPUCommandBufferCallbackErrorOutOfMemory`)
even on 64 GB unified memory.

Calling `mx.disable_compile()` before delegating to `mlx_lm.lora.main()` keeps
peak Metal RAM around ~28 GB at `max_seq_length: 2048` on M1 Max 64 GB with
identical gradients and full 24/24 Gated DeltaNet + 8/8 full-attention + MLP
LoRA/DoRA coverage.
"""

from __future__ import annotations

import sys
from typing import Optional, Sequence


def main(argv: Optional[Sequence[str]] = None) -> int:
    try:
        import mlx.core as mx  # type: ignore
        from mlx_lm import lora as mlx_lora  # type: ignore
    except ImportError as exc:
        print(
            "Error: `train_qwen35.py` requires the `training/` uv environment "
            "(run `cd training && uv sync && uv run python train_qwen35.py --config ...`).",
            file=sys.stderr,
        )
        print(f"Import detail: {exc}", file=sys.stderr)
        return 2

    if hasattr(mx, "disable_compile"):
        mx.disable_compile()
        print(
            "[endymion:train_qwen35] Disabled mx.compile for Qwen 3.5 Gated DeltaNet training stability.",
            file=sys.stderr,
            flush=True,
        )

    cli_args = list(sys.argv[1:] if argv is None else argv)
    old_argv = sys.argv
    try:
        sys.argv = ["mlx_lm.lora", *cli_args]
        mlx_lora.main()
    finally:
        sys.argv = old_argv

    try:
        peak_gb = mx.get_peak_memory() / 1e9
        print(f"[endymion:train_qwen35] Peak Metal Memory: {peak_gb:.2f} GB", flush=True)
    except Exception:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
