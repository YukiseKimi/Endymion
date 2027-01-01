#!/usr/bin/env python3
"""M1 Max high-precision fuse -> 4-bit/mixed-bit quantize -> Python/Swift parity verification.

Automates Milestone 6's export pipeline for deploying Endymion Qwen 3.5 adapters
trained on M1 Max 64 GB onto an M4 Mac mini 16 GB:
  1. High-precision `mlx_lm.fuse` (refuses accidental 4-bit-base fusing by default!).
  2. Clean re-quantization via `mlx_lm.convert -q --q-bits 4` (or mixed-bit predicate).
  3. Python (`mlx_lm.generate --temp 0.0`) vs. Swift (`endymion-cli smoke`)
     generation parity and anti-corruption check.

Supports `--dry-run` to validate precision guards and print exact verified shell
commands without loading weights or spawning subprocesses.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from difflib import SequenceMatcher
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

DEFAULT_PARITY_SYSTEM_PROMPT = (
    "You are Endymion, a concise cognitive tutor. Explain concepts clearly in plain words first, "
    "then name the technical term."
)
DEFAULT_PARITY_PROMPT = (
    "In 2 short sentences, explain what CPU cache false sharing is and why it does not corrupt data."
)

# Regex heuristics to infer quantization bit-width from Hugging Face IDs or local folder names
LOW_BIT_MODEL_RE = re.compile(
    r"(?:^|[-_/\.])(?:"
    r"([234])\s*-?\s*bit"
    r"|q([234])"
    r"|int([234])"
    r"|oq([234])e"
    r"|(?:mx)?fp4"
    r"|nf4"
    r")(?:$|[-_/\.])",
    re.IGNORECASE,
)
EIGHT_BIT_MODEL_RE = re.compile(
    r"(?:^|[-_/\.])(?:8\s*-?\s*bit|q8|int8|oq8e|fp8)(?:$|[-_/\.])",
    re.IGNORECASE,
)
SIX_BIT_MODEL_RE = re.compile(
    r"(?:^|[-_/\.])(?:6\s*-?\s*bit|q6|int6|oq6e)(?:$|[-_/\.])",
    re.IGNORECASE,
)
FLOAT_MODEL_RE = re.compile(r"(?:^|[-_/\.])(bf16|fp16|f16|fp32)(?:$|[-_/\.])", re.IGNORECASE)


@dataclass
class BasePrecisionInfo:
    model_ref: str
    detected_bits: Optional[int]
    is_quantized: bool
    source: str

    @property
    def is_low_bit_4_or_less(self) -> bool:
        return self.detected_bits is not None and self.detected_bits <= 4


@dataclass
class PipelinePlan:
    base_precision: BasePrecisionInfo
    dequantize_on_fuse: bool
    fuse_cmd: List[str]
    quantize_cmd: Optional[List[str]]
    python_parity_cmd: Optional[List[str]]
    swift_parity_cmd: Optional[List[str]]
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "base_precision": {
                "model_ref": self.base_precision.model_ref,
                "detected_bits": self.base_precision.detected_bits,
                "is_quantized": self.base_precision.is_quantized,
                "is_low_bit_4_or_less": self.base_precision.is_low_bit_4_or_less,
                "source": self.base_precision.source,
            },
            "dequantize_on_fuse": self.dequantize_on_fuse,
            "commands": {
                "stage1_fuse": self.fuse_cmd,
                "stage2_quantize": self.quantize_cmd,
                "stage3_python_parity": self.python_parity_cmd,
                "stage3_swift_parity": self.swift_parity_cmd,
            },
            "shell_commands": {
                "stage1_fuse": _shell_join(self.fuse_cmd),
                "stage2_quantize": _shell_join(self.quantize_cmd) if self.quantize_cmd else None,
                "stage3_python_parity": _shell_join(self.python_parity_cmd) if self.python_parity_cmd else None,
                "stage3_swift_parity": _shell_join(self.swift_parity_cmd) if self.swift_parity_cmd else None,
            },
            "warnings": self.warnings,
        }


@dataclass
class ParityReport:
    passed: bool
    exact_match: bool
    sequence_similarity: float
    word_jaccard: float
    common_prefix_ratio: float
    python_degenerate: bool
    swift_degenerate: bool
    python_text: str
    swift_text: str
    reasons: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "passed": self.passed,
            "exact_match": self.exact_match,
            "sequence_similarity": round(self.sequence_similarity, 4),
            "word_jaccard": round(self.word_jaccard, 4),
            "common_prefix_ratio": round(self.common_prefix_ratio, 4),
            "python_degenerate": self.python_degenerate,
            "swift_degenerate": self.swift_degenerate,
            "python_text": self.python_text,
            "swift_text": self.swift_text,
            "reasons": self.reasons,
        }


def _shell_join(cmd: Sequence[str]) -> str:
    return " ".join(shlex.quote(arg) for arg in cmd)


def _extract_bits_from_config(cfg: Dict[str, Any]) -> Optional[int]:
    """Inspect Hugging Face / MLX / BNB / AWQ / GPTQ quantization keys in config.json."""
    containers: List[Dict[str, Any]] = []
    for nested_key in ("quantization", "quantization_config"):
        sub = cfg.get(nested_key)
        if isinstance(sub, dict):
            containers.append(sub)
    containers.append(cfg)

    for container in containers:
        if container.get("load_in_4bit") is True:
            return 4
        if container.get("load_in_8bit") is True:
            return 8
        for bit_key in ("bits", "w_bit", "q_bits"):
            val = container.get(bit_key)
            if isinstance(val, int) and not isinstance(val, bool) and val > 0:
                return int(val)
    return None


def detect_base_model_precision(model_ref: str) -> BasePrecisionInfo:
    """Detect whether `model_ref` is 4-bit (or lower), 6/8-bit quantized, or BF16/FP16."""
    has_local_config = False
    candidate_path = Path(model_ref)
    if candidate_path.is_dir():
        cfg_file = candidate_path / "config.json"
        if cfg_file.is_file():
            try:
                cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
                if isinstance(cfg, dict):
                    has_local_config = True
                    cfg_bits = _extract_bits_from_config(cfg)
                    if cfg_bits is not None:
                        return BasePrecisionInfo(
                            model_ref=model_ref,
                            detected_bits=cfg_bits,
                            is_quantized=True,
                            source="local_config.json",
                        )
            except (OSError, json.JSONDecodeError):
                pass

    # Fall back to model name/path heuristics even if local config.json lacked quantization keys.
    low_match = LOW_BIT_MODEL_RE.search(model_ref)
    if low_match:
        bits_str = next((g for g in low_match.groups() if g is not None), None)
        bits = int(bits_str) if bits_str is not None else 4
        return BasePrecisionInfo(
            model_ref=model_ref,
            detected_bits=bits,
            is_quantized=True,
            source="model_name_heuristic",
        )

    if SIX_BIT_MODEL_RE.search(model_ref):
        return BasePrecisionInfo(
            model_ref=model_ref,
            detected_bits=6,
            is_quantized=True,
            source="model_name_heuristic",
        )

    if EIGHT_BIT_MODEL_RE.search(model_ref):
        return BasePrecisionInfo(
            model_ref=model_ref,
            detected_bits=8,
            is_quantized=True,
            source="model_name_heuristic",
        )

    if FLOAT_MODEL_RE.search(model_ref):
        return BasePrecisionInfo(
            model_ref=model_ref,
            detected_bits=16,
            is_quantized=False,
            source="model_name_heuristic",
        )

    # Unqualified HF repo names like `Qwen/Qwen3.5-4B` or `Qwen/Qwen3.5-9B` are full-precision BF16.
    return BasePrecisionInfo(
        model_ref=model_ref,
        detected_bits=16,
        is_quantized=False,
        source="local_config.json" if has_local_config else "default_bf16",
    )


def build_pipeline_plan(
    *,
    model: str,
    adapter_path: Path,
    fused_dir: Path,
    quantized_dir: Optional[Path],
    python_bin: str = sys.executable,
    allow_4bit_fuse: bool = False,
    dequantize_override: Optional[bool] = None,
    q_bits: int = 4,
    q_group_size: int = 64,
    quant_predicate: Optional[str] = None,
    skip_quantize: bool = False,
    skip_parity: bool = False,
    swift_cli: Optional[Path] = None,
    parity_prompt: str = DEFAULT_PARITY_PROMPT,
    parity_max_tokens: int = 128,
    swift_temperature_flag: Optional[str] = "--temperature",
) -> PipelinePlan:
    """Validate safety guards and assemble exact commands for Fuse -> Quantize -> Parity."""
    precision = detect_base_model_precision(model)
    warnings: List[str] = []

    if precision.is_low_bit_4_or_less:
        if not allow_4bit_fuse:
            raise ValueError(
                f"REFUSING to fuse adapter onto {precision.detected_bits}-bit base model '{model}' "
                f"(detected via {precision.source}). Fusing directly onto a 4-bit Qwen 3.5 base risks "
                "severe quantization-noise drift and garbled outputs. Train and fuse on BF16 "
                "(e.g. Qwen/Qwen3.5-4B) or 8-bit/BF16 (e.g. mlx-community/Qwen3.5-9B-8bit) on M1 Max 64 GB, "
                "then re-quantize cleanly to 4-bit. Pass --allow-4bit-fuse ONLY to explicitly override."
            )
        warnings.append(
            f"OVERRIDE ACTIVE (--allow-4bit-fuse): fusing onto {precision.detected_bits}-bit base '{model}'. "
            "Inspect Python-vs-Swift parity closely for quantization corruption."
        )

    if q_bits not in (2, 3, 4, 6, 8):
        raise ValueError(f"Unsupported --q-bits value {q_bits}; expected one of 2, 3, 4, 6, 8.")
    if q_group_size not in (32, 64, 128):
        raise ValueError(f"Unsupported --q-group-size value {q_group_size}; expected 32, 64, or 128.")

    # When fusing an 8-bit/6-bit quantized base, de-quantize to FP16/BF16 during fuse so
    # Stage 2 performs a single clean re-quantization to 4-bit instead of double-quantizing.
    if dequantize_override is not None:
        dequantize = dequantize_override
    else:
        dequantize = precision.is_quantized and not skip_quantize

    fuse_cmd: List[str] = [
        python_bin,
        "-m",
        "mlx_lm",
        "fuse",
        "--model",
        model,
        "--adapter-path",
        str(adapter_path),
        "--save-path",
        str(fused_dir),
    ]
    if dequantize:
        fuse_cmd.append("--dequantize")

    quantize_cmd: Optional[List[str]] = None
    target_model_for_parity = str(fused_dir)
    if not skip_quantize:
        if quantized_dir is None:
            raise ValueError("quantized_dir is required unless --skip-quantize is specified.")
        quantize_cmd = [
            python_bin,
            "-m",
            "mlx_lm",
            "convert",
            "--hf-path",
            str(fused_dir),
            "--mlx-path",
            str(quantized_dir),
            "-q",
            "--q-bits",
            str(q_bits),
            "--q-group-size",
            str(q_group_size),
        ]
        if quant_predicate:
            quantize_cmd.extend(["--quant-predicate", quant_predicate])
        target_model_for_parity = str(quantized_dir)

    python_parity_cmd: Optional[List[str]] = None
    swift_parity_cmd: Optional[List[str]] = None
    if not skip_parity:
        python_parity_cmd = [
            python_bin,
            "-m",
            "mlx_lm",
            "generate",
            "--model",
            target_model_for_parity,
            "--system-prompt",
            DEFAULT_PARITY_SYSTEM_PROMPT,
            "--prompt",
            parity_prompt,
            "--max-tokens",
            str(parity_max_tokens),
            "--temp",
            "0.0",
            "--seed",
            "42",
            "--chat-template-config",
            json.dumps({"enable_thinking": False}),
        ]
        resolved_swift_cli = str(swift_cli) if swift_cli is not None else str(
            Path(__file__).resolve().parent.parent / "script" / "run-cli.sh"
        )
        resolved_target_model = str(Path(target_model_for_parity).resolve())
        swift_parity_cmd = [
            resolved_swift_cli,
            "smoke",
            "--model",
            resolved_target_model,
            "--prompt",
            parity_prompt,
            "--max-tokens",
            str(parity_max_tokens),
            "--disable-thinking",
        ]
        if swift_temperature_flag:
            swift_parity_cmd.extend([swift_temperature_flag, "0.0"])

    return PipelinePlan(
        base_precision=precision,
        dequantize_on_fuse=dequantize,
        fuse_cmd=fuse_cmd,
        quantize_cmd=quantize_cmd,
        python_parity_cmd=python_parity_cmd,
        swift_parity_cmd=swift_parity_cmd,
        warnings=warnings,
    )


# ---------------------------------------------------------------------------
# Output parsing & Python-vs-Swift generation parity check
# ---------------------------------------------------------------------------

def extract_mlx_lm_generation(raw_stdout: str) -> str:
    """Extract the generated text between `mlx_lm.generate` `==========` banners."""
    lines = raw_stdout.splitlines()
    delimiters = [idx for idx, line in enumerate(lines) if line.strip() == "=========="]
    if len(delimiters) >= 2:
        body = "\n".join(lines[delimiters[0] + 1 : delimiters[1]])
    elif len(delimiters) == 1:
        body = "\n".join(lines[delimiters[0] + 1 :])
    else:
        body = raw_stdout
    # Strip trailing stats lines if banners were absent
    cleaned_lines = [
        line
        for line in body.splitlines()
        if not line.startswith(("Prompt:", "Generation:", "Peak memory:"))
    ]
    return "\n".join(cleaned_lines).strip()


def extract_endymion_cli_generation(raw_stdout: str) -> str:
    """Extract the generated reply printed by `endymion-cli smoke` before telemetry."""
    marker = "=== Endymion Smoke Telemetry ==="
    body = raw_stdout.split(marker, 1)[0]
    cleaned_lines = [
        line
        for line in body.splitlines()
        if not line.startswith("[endymion]")
    ]
    return "\n".join(cleaned_lines).strip()


def _normalize_text(text: str) -> str:
    return " ".join(text.strip().split())


def is_degenerate_output(text: str) -> bool:
    """Detect empty outputs or classic corrupt-fuse repetition loops."""
    norm = _normalize_text(text)
    if len(norm) < 12:
        return True
    words = norm.lower().split()
    if len(words) >= 18:
        # Check if any 3-gram repeats excessively (>5 times and >35% of tokens)
        trigrams: Dict[Tuple[str, str, str], int] = {}
        for i in range(len(words) - 2):
            tri = (words[i], words[i + 1], words[i + 2])
            trigrams[tri] = trigrams.get(tri, 0) + 1
        max_rep = max(trigrams.values()) if trigrams else 0
        if max_rep >= 6 and (max_rep * 3) >= int(len(words) * 0.35):
            return True
    # Check excessive non-printable replacement characters (corrupted tokenizer/weights)
    if norm.count("\ufffd") >= 3:
        return True
    return False


def evaluate_generation_parity(
    python_text: str,
    swift_text: str,
    *,
    min_similarity: float = 0.80,
) -> ParityReport:
    """Compare Python `mlx_lm.generate` and Swift `endymion-cli smoke` outputs."""
    py_norm = _normalize_text(python_text)
    sw_norm = _normalize_text(swift_text)

    py_degen = is_degenerate_output(py_norm)
    sw_degen = is_degenerate_output(sw_norm)
    exact = (py_norm == sw_norm) and bool(py_norm)

    seq_sim = SequenceMatcher(None, py_norm, sw_norm).ratio() if (py_norm or sw_norm) else 0.0

    py_words = set(re.findall(r"[a-z0-9]+", py_norm.lower()))
    sw_words = set(re.findall(r"[a-z0-9]+", sw_norm.lower()))
    word_jacc = (
        len(py_words & sw_words) / float(len(py_words | sw_words))
        if (py_words and sw_words)
        else 0.0
    )

    common_len = 0
    for ch_a, ch_b in zip(py_norm, sw_norm):
        if ch_a == ch_b:
            common_len += 1
        else:
            break
    denom = max(len(py_norm), len(sw_norm), 1)
    prefix_ratio = common_len / float(denom)

    reasons: List[str] = []
    if py_degen:
        reasons.append("Python mlx_lm.generate output is empty or degenerate/repetitive.")
    if sw_degen:
        reasons.append("Swift endymion-cli smoke output is empty or degenerate/repetitive.")
    if not exact and max(seq_sim, word_jacc) < min_similarity:
        reasons.append(
            f"Python vs. Swift similarity below threshold {min_similarity:.2f} "
            f"(sequence={seq_sim:.3f}, word_jaccard={word_jacc:.3f}, prefix={prefix_ratio:.3f})."
        )

    return ParityReport(
        passed=len(reasons) == 0,
        exact_match=exact,
        sequence_similarity=seq_sim,
        word_jaccard=word_jacc,
        common_prefix_ratio=prefix_ratio,
        python_degenerate=py_degen,
        swift_degenerate=sw_degen,
        python_text=py_norm,
        swift_text=sw_norm,
        reasons=reasons,
    )


def _run_checked(cmd: Sequence[str], stage_name: str) -> subprocess.CompletedProcess[str]:
    print(f"[{stage_name}] Running: {_shell_join(cmd)}", file=sys.stderr)
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Stage '{stage_name}' failed with exit code {proc.returncode}.\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="High-precision fuse -> 4-bit/mixed-bit re-quantize -> Python/Swift parity verification."
    )
    parser.add_argument(
        "--model",
        required=True,
        help="Base model HF ID or local path (must be BF16/8-bit unless --allow-4bit-fuse is passed).",
    )
    parser.add_argument(
        "--adapter-path",
        required=True,
        type=Path,
        help="Directory containing trained adapter_config.json and adapters.safetensors.",
    )
    parser.add_argument(
        "--fused-dir",
        required=True,
        type=Path,
        help="Destination directory for high-precision fused checkpoint.",
    )
    parser.add_argument(
        "--quantized-dir",
        type=Path,
        default=None,
        help="Destination directory for clean 4-bit/mixed-bit quantized checkpoint (required unless --skip-quantize).",
    )
    parser.add_argument(
        "--q-bits",
        type=int,
        default=4,
        help="Target quantization bit-width for M4 Mac mini deployment (default: 4).",
    )
    parser.add_argument(
        "--q-group-size",
        type=int,
        default=64,
        help="Quantization group size (default: 64).",
    )
    parser.add_argument(
        "--quant-predicate",
        default=None,
        help="Optional mlx_lm.convert mixed-bit predicate (e.g. mixed_4_6 or mixed_3_6).",
    )
    parser.add_argument(
        "--allow-4bit-fuse",
        action="store_true",
        help="Explicitly override safety refusal when fusing onto a <=4-bit base model (NOT recommended).",
    )
    deq_group = parser.add_mutually_exclusive_group()
    deq_group.add_argument(
        "--de-quantize",
        dest="dequantize_override",
        action="store_const",
        const=True,
        default=None,
        help="Force --de-quantize during mlx_lm.fuse.",
    )
    deq_group.add_argument(
        "--no-de-quantize",
        dest="dequantize_override",
        action="store_const",
        const=False,
        help="Disable --de-quantize during mlx_lm.fuse.",
    )
    parser.add_argument(
        "--skip-quantize",
        action="store_true",
        help="Skip Stage 2 re-quantization and keep only the high-precision fused checkpoint.",
    )
    parser.add_argument(
        "--skip-parity",
        action="store_true",
        help="Skip Stage 3 Python-vs-Swift generation parity verification.",
    )
    parser.add_argument(
        "--python-bin",
        default=sys.executable,
        help="Python executable inside the mlx-lm environment (default: current Python).",
    )
    parser.add_argument(
        "--swift-cli",
        type=Path,
        default=None,
        help="Path to endymion-cli binary or ./script/run-cli.sh wrapper.",
    )
    parser.add_argument(
        "--swift-temperature-flag",
        default="--temperature",
        help="Temperature flag passed to endymion-cli smoke for greedy 0.0 parity (default: --temperature; pass '' to omit).",
    )
    parser.add_argument(
        "--parity-prompt",
        default=DEFAULT_PARITY_PROMPT,
        help="Deterministic prompt used for Python-vs-Swift generation parity check.",
    )
    parser.add_argument(
        "--parity-max-tokens",
        type=int,
        default=128,
        help="Max generated tokens for parity comparison (default: 128).",
    )
    parser.add_argument(
        "--min-parity-similarity",
        type=float,
        default=0.80,
        help="Minimum similarity threshold for Stage 3 parity check (default: 0.80).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate safety guards and print exact verified shell commands without running them.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON output.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        plan = build_pipeline_plan(
            model=args.model,
            adapter_path=args.adapter_path,
            fused_dir=args.fused_dir,
            quantized_dir=args.quantized_dir,
            python_bin=args.python_bin,
            allow_4bit_fuse=args.allow_4bit_fuse,
            dequantize_override=args.dequantize_override,
            q_bits=args.q_bits,
            q_group_size=args.q_group_size,
            quant_predicate=args.quant_predicate,
            skip_quantize=args.skip_quantize,
            skip_parity=args.skip_parity,
            swift_cli=args.swift_cli,
            parity_prompt=args.parity_prompt,
            parity_max_tokens=args.parity_max_tokens,
            swift_temperature_flag=args.swift_temperature_flag,
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    if args.dry_run:
        payload = {"dry_run": True, "plan": plan.to_dict()}
        if args.json:
            print(json.dumps(payload, indent=2, sort_keys=True))
        else:
            print("=== Endymion Fuse -> Quantize -> Parity Pipeline [DRY RUN] ===")
            print(
                f"Base Precision:      {plan.base_precision.detected_bits}-bit "
                f"(quantized={plan.base_precision.is_quantized}, source={plan.base_precision.source})"
            )
            print(f"De-quantize on fuse: {plan.dequantize_on_fuse}")
            for warning in plan.warnings:
                print(f"WARNING: {warning}")
            print("")
            print("Stage 1 (High-Precision Fuse):")
            print(f"  {_shell_join(plan.fuse_cmd)}")
            if plan.quantize_cmd:
                print("Stage 2 (Clean Re-Quantize):")
                print(f"  {_shell_join(plan.quantize_cmd)}")
            if plan.python_parity_cmd and plan.swift_parity_cmd:
                print("Stage 3a (Python Greedy Reference):")
                print(f"  {_shell_join(plan.python_parity_cmd)}")
                print("Stage 3b (Swift EndymionCLI Verification):")
                print(f"  {_shell_join(plan.swift_parity_cmd)}")
        return 0

    try:
        _run_checked(plan.fuse_cmd, "stage1_fuse")
        if plan.quantize_cmd:
            _run_checked(plan.quantize_cmd, "stage2_quantize")

        parity: Optional[ParityReport] = None
        if plan.python_parity_cmd and plan.swift_parity_cmd:
            py_proc = _run_checked(plan.python_parity_cmd, "stage3_python_parity")
            sw_proc = _run_checked(plan.swift_parity_cmd, "stage3_swift_parity")
            py_text = extract_mlx_lm_generation(py_proc.stdout)
            sw_text = extract_endymion_cli_generation(sw_proc.stdout)
            parity = evaluate_generation_parity(
                py_text,
                sw_text,
                min_similarity=args.min_parity_similarity,
            )
    except RuntimeError as exc:
        print(f"Pipeline Execution Error: {exc}", file=sys.stderr)
        return 1

    result_payload: Dict[str, Any] = {
        "dry_run": False,
        "plan": plan.to_dict(),
        "parity": parity.to_dict() if parity else None,
    }
    if args.json:
        print(json.dumps(result_payload, indent=2, sort_keys=True))
    else:
        print("=== Endymion Fuse -> Quantize -> Parity Complete ===")
        if parity is not None:
            status = "PASS" if parity.passed else "FAIL"
            print(
                f"Parity Check [{status}]: exact={parity.exact_match}, "
                f"seq_sim={parity.sequence_similarity:.3f}, word_jaccard={parity.word_jaccard:.3f}, "
                f"prefix={parity.common_prefix_ratio:.3f}"
            )
            for reason in parity.reasons:
                print(f"  FAIL REASON: {reason}")

    if parity is not None and not parity.passed:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
