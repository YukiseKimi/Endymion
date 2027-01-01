#!/usr/bin/env python3
"""Inspect Qwen 3.5 .safetensors headers and verify mlx-lm LoRA/DoRA key coverage.

Reads ONLY `model.safetensors.index.json` or the JSON header prefix of `.safetensors`
files (zero GPU memory, zero tensor payload reads, zero MLX dependency). Verifies
that a training YAML config's `lora_parameters.keys` covers ALL hybrid decoder layer
types in Qwen 3.5:
  - Gated DeltaNet linear-attention layers (`linear_attn.*`, 3/4 of layers)
  - Full softmax attention layers (`self_attn.*`, 1/4 of layers)
  - MLP projections (`mlp.*`, all layers)

Exits with a non-zero status if Gated DeltaNet layers would be skipped, if any
configured key does not exist in the checkpoint, or if unsafe defaults (such as
`scale: 20.0` or partial `num_layers`) are detected.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
from pathlib import Path
import re
import struct
import sys
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

# Guard against corrupted .safetensors header length prefixes (256 MiB max header).
MAX_SAFETENSORS_HEADER_BYTES = 256 * 1024 * 1024

# Matches text decoder layer tensors across official HF BF16 and MLX Qwen 3.5 checkpoints:
#   - model.layers.0.linear_attn.in_proj_qkv.weight
#   - language_model.model.layers.3.self_attn.q_proj.scales
#   - model.language_model.layers.0.linear_attn.in_proj_qkv.weight  (official HF Qwen/Qwen3.5-4B & 9B)
DECODER_LAYER_RE = re.compile(
    r"^(?:language_model\.model|model\.language_model|model)\.layers\.(\d+)\.(.+)$"
)

# Auxiliary towers that are not part of the text decoder stack.
IGNORED_TOWER_PREFIXES = (
    "visual.",
    "model.visual.",
    "vision_tower.",
    "vision_model.",
    "mtp.",
    "language_model.mtp.",
)

# Parameter leaf suffixes stripped to recover the module path.
PARAM_LEAF_SUFFIXES = (
    ".weight",
    ".scales",
    ".biases",
    ".bias",
)

# Submodule tokens that correspond to norms, 1D convolutions, or scalar decay parameters
# rather than LoRA-targetable linear projections.
NON_LINEAR_LEAF_NAMES = frozenset({
    "conv1d",
    "norm",
    "q_norm",
    "k_norm",
    "v_norm",
    "o_norm",
    "input_layernorm",
    "post_attention_layernorm",
    "pre_feedforward_layernorm",
    "post_feedforward_layernorm",
    "a_log",
    "dt_bias",
    "rms_norm",
})


@dataclass
class LayerInspectionReport:
    """Structured summary of Qwen 3.5 decoder layer projections found in a checkpoint."""

    source_path: str
    inspection_mode: str
    total_tensors: int
    total_decoder_layers: int
    gated_deltanet_layer_indices: List[int] = field(default_factory=list)
    full_attention_layer_indices: List[int] = field(default_factory=list)
    mlp_layer_indices: List[int] = field(default_factory=list)
    gated_deltanet_keys: List[str] = field(default_factory=list)
    full_attention_keys: List[str] = field(default_factory=list)
    mlp_keys: List[str] = field(default_factory=list)
    non_linear_keys: List[str] = field(default_factory=list)
    per_layer_linear_keys: Dict[int, Set[str]] = field(default_factory=dict)
    model_type: Optional[str] = None
    quantization_bits: Optional[int] = None

    @property
    def all_targetable_linear_keys(self) -> List[str]:
        return sorted(
            set(self.gated_deltanet_keys)
            | set(self.full_attention_keys)
            | set(self.mlp_keys)
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source_path": self.source_path,
            "inspection_mode": self.inspection_mode,
            "model_type": self.model_type,
            "quantization_bits": self.quantization_bits,
            "total_tensors": self.total_tensors,
            "total_decoder_layers": self.total_decoder_layers,
            "gated_deltanet_layer_count": len(self.gated_deltanet_layer_indices),
            "full_attention_layer_count": len(self.full_attention_layer_indices),
            "mlp_layer_count": len(self.mlp_layer_indices),
            "gated_deltanet_layer_indices": self.gated_deltanet_layer_indices,
            "full_attention_layer_indices": self.full_attention_layer_indices,
            "gated_deltanet_keys": self.gated_deltanet_keys,
            "full_attention_keys": self.full_attention_keys,
            "mlp_keys": self.mlp_keys,
            "non_linear_keys": self.non_linear_keys,
        }


@dataclass
class CoverageVerificationResult:
    """Result of verifying a YAML training config against an inspected Qwen 3.5 checkpoint."""

    config_path: str
    passed: bool
    configured_keys: List[str]
    matched_gated_deltanet_keys: List[str]
    matched_full_attention_keys: List[str]
    matched_mlp_keys: List[str]
    missing_gated_deltanet_keys: List[str]
    missing_full_attention_keys: List[str]
    missing_mlp_keys: List[str]
    unknown_configured_keys: List[str]
    covered_gated_deltanet_layers: int
    total_gated_deltanet_layers: int
    covered_full_attention_layers: int
    total_full_attention_layers: int
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "config_path": self.config_path,
            "passed": self.passed,
            "configured_keys": self.configured_keys,
            "matched_gated_deltanet_keys": self.matched_gated_deltanet_keys,
            "matched_full_attention_keys": self.matched_full_attention_keys,
            "matched_mlp_keys": self.matched_mlp_keys,
            "missing_gated_deltanet_keys": self.missing_gated_deltanet_keys,
            "missing_full_attention_keys": self.missing_full_attention_keys,
            "missing_mlp_keys": self.missing_mlp_keys,
            "unknown_configured_keys": self.unknown_configured_keys,
            "covered_gated_deltanet_layers": self.covered_gated_deltanet_layers,
            "total_gated_deltanet_layers": self.total_gated_deltanet_layers,
            "covered_full_attention_layers": self.covered_full_attention_layers,
            "total_full_attention_layers": self.total_full_attention_layers,
            "errors": self.errors,
            "warnings": self.warnings,
        }


def read_safetensors_header(path: Path) -> Dict[str, Any]:
    """Read ONLY the JSON metadata header of a single `.safetensors` file."""
    with path.open("rb") as fh:
        prefix = fh.read(8)
        if len(prefix) != 8:
            raise ValueError(f"Truncated safetensors file (missing 8-byte header size): {path}")
        (header_len,) = struct.unpack("<Q", prefix)
        if header_len == 0 or header_len > MAX_SAFETENSORS_HEADER_BYTES:
            raise ValueError(
                f"Invalid safetensors header length ({header_len} bytes) in {path}"
            )
        raw_header = fh.read(header_len)
        if len(raw_header) != header_len:
            raise ValueError(
                f"Truncated safetensors header in {path}: expected {header_len} bytes, got {len(raw_header)}"
            )
    header = json.loads(raw_header.decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError(f"Safetensors header is not a JSON object in {path}")
    return header


def read_safetensors_header_keys(path: Path) -> Dict[str, Optional[List[int]]]:
    """Return tensor_name -> shape (when present) from a `.safetensors` binary header."""
    header = read_safetensors_header(path)
    tensors: Dict[str, Optional[List[int]]] = {}
    for key, meta in header.items():
        if key == "__metadata__":
            continue
        shape: Optional[List[int]] = None
        if isinstance(meta, dict) and isinstance(meta.get("shape"), list):
            parsed_shape: List[int] = []
            for dim in meta["shape"]:
                if isinstance(dim, bool):
                    raise ValueError(f"Invalid boolean shape dimension on tensor '{key}' in {path}")
                try:
                    parsed_shape.append(int(dim))
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"Non-numeric shape dimension {dim!r} on tensor '{key}' in {path}"
                    ) from exc
            shape = parsed_shape
        tensors[key] = shape
    return tensors


def _load_index_json_weight_map(index_path: Path) -> Dict[str, Optional[List[int]]]:
    data = json.loads(index_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Index JSON root must be a JSON object: {index_path}")
    weight_map = data.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError(f"Index JSON missing non-empty 'weight_map': {index_path}")
    return {str(k): None for k in weight_map.keys()}


def collect_model_tensor_names(model_path: Path) -> Tuple[Dict[str, Optional[List[int]]], str]:
    """Collect all tensor names (and optional shapes) from a local checkpoint with zero GPU RAM.

    Accepts:
      - A directory containing `model.safetensors.index.json`
      - A directory containing one or more `*.safetensors` shards
      - A direct path to `model.safetensors.index.json` or a `.safetensors` file
    """
    if not model_path.exists():
        raise FileNotFoundError(f"Model path does not exist: {model_path}")

    if model_path.is_file():
        if model_path.name.endswith(".safetensors"):
            return read_safetensors_header_keys(model_path), "safetensors_header"
        if model_path.name.endswith(".json"):
            return _load_index_json_weight_map(model_path), "safetensors_index"
        raise ValueError(
            f"Unsupported file type for inspection (expected .safetensors or index .json): {model_path}"
        )

    index_file = model_path / "model.safetensors.index.json"
    if index_file.is_file():
        return _load_index_json_weight_map(index_file), "safetensors_index"

    shard_files = sorted(model_path.glob("*.safetensors"))
    if not shard_files:
        raise FileNotFoundError(
            f"No model.safetensors.index.json or *.safetensors files found in {model_path}"
        )

    tensors: Dict[str, Optional[List[int]]] = {}
    for shard in shard_files:
        tensors.update(read_safetensors_header_keys(shard))
    return tensors, "safetensors_header"


def _strip_param_suffix(subpath: str) -> str:
    for suffix in PARAM_LEAF_SUFFIXES:
        if subpath.endswith(suffix):
            return subpath[: -len(suffix)]
    return subpath


def _is_non_linear_module(module_path: str, tensor_name: str, shape: Optional[List[int]]) -> bool:
    segments = [seg.lower() for seg in module_path.split(".")]
    leaf = segments[-1]
    if leaf in NON_LINEAR_LEAF_NAMES:
        return True
    if any("norm" in seg or "conv" in seg for seg in segments):
        return True
    # For unquantized `.weight` tensors with header shapes available, 1D or 3D+ weights
    # (norms, conv1d kernels) are never 2D Linear projections.
    if shape is not None and tensor_name.endswith(".weight") and len(shape) != 2:
        # Allow 3D SwitchGLU batched expert tensors under mlp.switch_mlp.*
        if not (len(shape) == 3 and "switch_mlp" in segments):
            return True
    return False


def _read_optional_config_json(model_path: Path) -> Tuple[Optional[str], Optional[int]]:
    config_dir = model_path if model_path.is_dir() else model_path.parent
    cfg_path = config_dir / "config.json"
    if not cfg_path.is_file():
        return None, None
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None, None
    if not isinstance(cfg, dict):
        return None, None
    model_type = cfg.get("model_type")
    quant_bits: Optional[int] = None
    quant = cfg.get("quantization") or cfg.get("quantization_config")
    if isinstance(quant, dict) and isinstance(quant.get("bits"), int):
        quant_bits = int(quant["bits"])
    return (str(model_type) if model_type is not None else None), quant_bits


def analyze_qwen35_layers(model_path: Path) -> LayerInspectionReport:
    """Analyze a local Qwen 3.5 checkpoint directory or file into projection categories."""
    tensors, mode = collect_model_tensor_names(model_path)
    model_type, quant_bits = _read_optional_config_json(model_path)

    gated_layers: Set[int] = set()
    full_attn_layers: Set[int] = set()
    mlp_layers: Set[int] = set()
    all_layers: Set[int] = set()

    gated_keys: Set[str] = set()
    full_attn_keys: Set[str] = set()
    mlp_keys: Set[str] = set()
    non_linear_keys: Set[str] = set()
    per_layer_linear: Dict[int, Set[str]] = {}

    for tensor_name, shape in tensors.items():
        if tensor_name.startswith(IGNORED_TOWER_PREFIXES):
            continue
        match = DECODER_LAYER_RE.match(tensor_name)
        if not match:
            continue

        layer_idx = int(match.group(1))
        subpath = match.group(2)
        all_layers.add(layer_idx)
        module_path = _strip_param_suffix(subpath)

        if _is_non_linear_module(module_path, tensor_name, shape):
            non_linear_keys.add(module_path)
            continue

        if module_path.startswith("linear_attn."):
            gated_layers.add(layer_idx)
            gated_keys.add(module_path)
            per_layer_linear.setdefault(layer_idx, set()).add(module_path)
        elif module_path.startswith("self_attn."):
            full_attn_layers.add(layer_idx)
            full_attn_keys.add(module_path)
            per_layer_linear.setdefault(layer_idx, set()).add(module_path)
        elif module_path.startswith("mlp."):
            mlp_layers.add(layer_idx)
            mlp_keys.add(module_path)
            per_layer_linear.setdefault(layer_idx, set()).add(module_path)
        else:
            non_linear_keys.add(module_path)

    return LayerInspectionReport(
        source_path=str(model_path),
        inspection_mode=mode,
        total_tensors=len(tensors),
        total_decoder_layers=len(all_layers),
        gated_deltanet_layer_indices=sorted(gated_layers),
        full_attention_layer_indices=sorted(full_attn_layers),
        mlp_layer_indices=sorted(mlp_layers),
        gated_deltanet_keys=sorted(gated_keys),
        full_attention_keys=sorted(full_attn_keys),
        mlp_keys=sorted(mlp_keys),
        non_linear_keys=sorted(non_linear_keys),
        per_layer_linear_keys=per_layer_linear,
        model_type=model_type,
        quantization_bits=quant_bits,
    )


def _load_yaml_config(config_path: Path) -> Dict[str, Any]:
    try:
        import yaml  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "Validating --config YAML files requires PyYAML (`pip install pyyaml` or `uv run python inspect_qwen35_keys.py`)."
        ) from exc
    try:
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"Malformed YAML in {config_path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError(f"YAML config is not a mapping: {config_path}")
    return raw


def verify_config_coverage(
    report: LayerInspectionReport,
    config_path: Path,
    *,
    allow_partial_keys: bool = False,
    allow_partial_layers: bool = False,
    allow_default_scale: bool = False,
) -> CoverageVerificationResult:
    """Verify a YAML `mlx_lm.lora` config covers all Qwen 3.5 hybrid layer types safely."""
    cfg = _load_yaml_config(config_path)
    lora_params = cfg.get("lora_parameters")
    if not isinstance(lora_params, dict):
        lora_params = {}

    raw_keys = lora_params.get("keys")
    configured_keys: List[str] = (
        [str(k) for k in raw_keys] if isinstance(raw_keys, list) else []
    )

    errors: List[str] = []
    warnings: List[str] = []

    if report.total_decoder_layers == 0:
        errors.append("No text decoder layers were discovered in the inspected checkpoint.")

    if not configured_keys:
        errors.append(
            "Config is missing `lora_parameters.keys`; mlx-lm default keys will skip Qwen 3.5 Gated DeltaNet layers."
        )

    configured_set = set(configured_keys)
    gated_set = set(report.gated_deltanet_keys)
    full_set = set(report.full_attention_keys)
    mlp_set = set(report.mlp_keys)
    all_known_linear = gated_set | full_set | mlp_set

    matched_gated = sorted(configured_set & gated_set)
    matched_full = sorted(configured_set & full_set)
    matched_mlp = sorted(configured_set & mlp_set)

    missing_gated = sorted(gated_set - configured_set)
    missing_full = sorted(full_set - configured_set)
    missing_mlp = sorted(mlp_set - configured_set)
    unknown_keys = sorted(configured_set - all_known_linear)

    # Determine which layers are actually covered by num_layers + configured keys.
    # Note: mlx-lm defaults omitted `num_layers` to 16, which silently skips early layers on 24–64 layer models.
    num_layers_cfg = cfg.get("num_layers")
    active_layer_indices: Set[int] = set(report.per_layer_linear_keys.keys())
    effective_num_layers: Optional[int] = None
    if num_layers_cfg is None:
        if len(active_layer_indices) > 16:
            effective_num_layers = 16
    elif isinstance(num_layers_cfg, bool) or not isinstance(num_layers_cfg, int):
        errors.append(
            f"Invalid `num_layers` value {num_layers_cfg!r} (expected -1 for all layers or a positive integer)."
        )
        active_layer_indices = set()
    elif num_layers_cfg == 0 or num_layers_cfg < -1:
        errors.append(
            f"Invalid `num_layers` value {num_layers_cfg} (must be -1 for all layers or a positive integer >= 1)."
        )
        active_layer_indices = set()
    elif num_layers_cfg > 0:
        effective_num_layers = num_layers_cfg

    if effective_num_layers is not None:
        sorted_all = sorted(active_layer_indices)
        if effective_num_layers < len(sorted_all):
            active_layer_indices = set(sorted_all[-effective_num_layers:])
            origin = "omits `num_layers` (mlx-lm defaults to 16)" if num_layers_cfg is None else f"sets num_layers={effective_num_layers}"
            msg = (
                f"Config {origin} out of {len(sorted_all)} decoder layers; "
                "set `num_layers: -1` so early Gated DeltaNet and attention blocks also adapt."
            )
            if allow_partial_layers:
                warnings.append(msg)
            else:
                errors.append(msg)

    covered_gated_layers = sum(
        1
        for idx in report.gated_deltanet_layer_indices
        if idx in active_layer_indices
        and bool(report.per_layer_linear_keys.get(idx, set()) & gated_set & configured_set)
    )
    covered_full_layers = sum(
        1
        for idx in report.full_attention_layer_indices
        if idx in active_layer_indices
        and bool(report.per_layer_linear_keys.get(idx, set()) & full_set & configured_set)
    )

    if report.gated_deltanet_layer_indices:
        if not matched_gated or covered_gated_layers == 0:
            errors.append(
                f"CRITICAL: Gated DeltaNet (`linear_attn.*`) layers would be SKIPPED "
                f"({covered_gated_layers}/{len(report.gated_deltanet_layer_indices)} layers covered). "
                f"Add discovered linear_attn keys: {report.gated_deltanet_keys}"
            )
        elif covered_gated_layers < len(report.gated_deltanet_layer_indices):
            errors.append(
                f"Only {covered_gated_layers}/{len(report.gated_deltanet_layer_indices)} "
                "Gated DeltaNet layers are covered."
            )
        elif missing_gated:
            msg = f"Partial Gated DeltaNet coverage — missing keys: {missing_gated}"
            if allow_partial_keys:
                warnings.append(msg)
            else:
                errors.append(msg)

    if report.full_attention_layer_indices:
        if not matched_full or covered_full_layers == 0:
            errors.append(
                f"CRITICAL: Full softmax attention (`self_attn.*`) layers would be SKIPPED "
                f"({covered_full_layers}/{len(report.full_attention_layer_indices)} layers covered). "
                f"Add discovered self_attn keys: {report.full_attention_keys}"
            )
        elif covered_full_layers < len(report.full_attention_layer_indices):
            errors.append(
                f"Only {covered_full_layers}/{len(report.full_attention_layer_indices)} "
                "full-attention layers are covered."
            )
        elif missing_full:
            msg = f"Partial full-attention coverage — missing keys: {missing_full}"
            if allow_partial_keys:
                warnings.append(msg)
            else:
                errors.append(msg)

    if report.mlp_layer_indices:
        if not matched_mlp:
            errors.append(
                f"MLP projections (`mlp.*`) are not covered by `lora_parameters.keys`. "
                f"Discovered MLP keys: {report.mlp_keys}"
            )
        elif missing_mlp:
            msg = f"Partial MLP coverage — missing keys: {missing_mlp}"
            if allow_partial_keys:
                warnings.append(msg)
            else:
                errors.append(msg)

    if unknown_keys:
        errors.append(
            f"Config lists keys absent from this checkpoint (possible Qwen 3.5 schema drift): {unknown_keys}"
        )

    # Guard against mlx-lm's unstable default scale: 20.0 on Qwen 3.5.
    scale = lora_params.get("scale")
    if scale is None:
        msg = "Config omits `lora_parameters.scale`; mlx-lm defaults to unstable scale: 20.0 on Qwen 3.5 (use 16.0)."
        if allow_default_scale:
            warnings.append(msg)
        else:
            errors.append(msg)
    elif float(scale) == 20.0:
        msg = "Config sets `lora_parameters.scale: 20.0`, which destabilizes Qwen 3.5 (use 16.0)."
        if allow_default_scale:
            warnings.append(msg)
        else:
            errors.append(msg)

    if report.quantization_bits is not None and report.quantization_bits <= 4:
        warnings.append(
            f"Inspected checkpoint is {report.quantization_bits}-bit quantized; "
            "on M1 Max 64 GB train on BF16 (4B) or 8-bit/BF16 (9B) instead of 4-bit."
        )

    return CoverageVerificationResult(
        config_path=str(config_path),
        passed=len(errors) == 0,
        configured_keys=configured_keys,
        matched_gated_deltanet_keys=matched_gated,
        matched_full_attention_keys=matched_full,
        matched_mlp_keys=matched_mlp,
        missing_gated_deltanet_keys=missing_gated,
        missing_full_attention_keys=missing_full,
        missing_mlp_keys=missing_mlp,
        unknown_configured_keys=unknown_keys,
        covered_gated_deltanet_layers=covered_gated_layers,
        total_gated_deltanet_layers=len(report.gated_deltanet_layer_indices),
        covered_full_attention_layers=covered_full_layers,
        total_full_attention_layers=len(report.full_attention_layer_indices),
        errors=errors,
        warnings=warnings,
    )


def format_yaml_keys_snippet(report: LayerInspectionReport) -> str:
    lines = ["lora_parameters:", "  keys:"]
    if report.gated_deltanet_keys:
        lines.append("    # Gated DeltaNet linear-attention projections")
        for key in report.gated_deltanet_keys:
            lines.append(f'    - "{key}"')
    if report.full_attention_keys:
        lines.append("    # Full softmax attention projections")
        for key in report.full_attention_keys:
            lines.append(f'    - "{key}"')
    if report.mlp_keys:
        lines.append("    # MLP projections")
        for key in report.mlp_keys:
            lines.append(f'    - "{key}"')
    return "\n".join(lines)


def _print_human_report(
    report: LayerInspectionReport,
    verifications: Sequence[CoverageVerificationResult],
) -> None:
    print("=== Qwen 3.5 Safetensors Layer Key Inspection ===")
    print(f"Checkpoint:       {report.source_path}")
    print(f"Inspection Mode:  {report.inspection_mode} (0 MiB GPU RAM)")
    if report.model_type:
        print(f"Model Type:       {report.model_type}")
    if report.quantization_bits is not None:
        print(f"Quantization:     {report.quantization_bits}-bit")
    print(f"Total Tensors:    {report.total_tensors}")
    print(
        f"Decoder Layers:   {report.total_decoder_layers} "
        f"({len(report.gated_deltanet_layer_indices)} Gated DeltaNet + "
        f"{len(report.full_attention_layer_indices)} full softmax attention)"
    )
    print("")
    print(f"Gated DeltaNet linear projections ({len(report.gated_deltanet_keys)}):")
    for key in report.gated_deltanet_keys:
        print(f"  - {key}")
    print(f"Full softmax attention projections ({len(report.full_attention_keys)}):")
    for key in report.full_attention_keys:
        print(f"  - {key}")
    print(f"MLP linear projections ({len(report.mlp_keys)}):")
    for key in report.mlp_keys:
        print(f"  - {key}")
    if report.non_linear_keys:
        print(f"Excluded non-linear / conv / norm modules ({len(report.non_linear_keys)}):")
        for key in report.non_linear_keys:
            print(f"  - {key}")

    for result in verifications:
        status = "PASS" if result.passed else "FAIL"
        print("")
        print(f"=== Config Coverage Check [{status}]: {result.config_path} ===")
        print(
            f"  Gated DeltaNet layers covered: "
            f"{result.covered_gated_deltanet_layers}/{result.total_gated_deltanet_layers} "
            f"(keys: {len(result.matched_gated_deltanet_keys)}/{len(report.gated_deltanet_keys)})"
        )
        print(
            f"  Full-attention layers covered: "
            f"{result.covered_full_attention_layers}/{result.total_full_attention_layers} "
            f"(keys: {len(result.matched_full_attention_keys)}/{len(report.full_attention_keys)})"
        )
        print(
            f"  MLP projections covered:       "
            f"{len(result.matched_mlp_keys)}/{len(report.mlp_keys)}"
        )
        for warning in result.warnings:
            print(f"  WARNING: {warning}")
        for error in result.errors:
            print(f"  ERROR:   {error}")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Inspect Qwen 3.5 .safetensors headers and verify LoRA/DoRA target key coverage."
    )
    parser.add_argument(
        "--model",
        required=True,
        type=Path,
        help="Local Qwen 3.5 checkpoint directory, model.safetensors.index.json, or .safetensors file.",
    )
    parser.add_argument(
        "--config",
        action="append",
        type=Path,
        default=[],
        help="YAML training config to validate against the inspected checkpoint (repeatable).",
    )
    parser.add_argument(
        "--allow-partial-keys",
        action="store_true",
        help="Allow missing individual projections as long as every layer family is covered.",
    )
    parser.add_argument(
        "--allow-partial-layers",
        action="store_true",
        help="Allow positive num_layers smaller than total decoder layers.",
    )
    parser.add_argument(
        "--allow-default-scale",
        action="store_true",
        help="Do not fail when lora_parameters.scale is omitted or set to 20.0.",
    )
    parser.add_argument(
        "--emit-yaml-keys",
        action="store_true",
        help="Print a ready-to-paste `lora_parameters.keys` YAML block for this checkpoint.",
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
        report = analyze_qwen35_layers(args.model)
    except (FileNotFoundError, ValueError, OSError, json.JSONDecodeError) as exc:
        print(f"Error inspecting model '{args.model}': {exc}", file=sys.stderr)
        return 2

    verifications: List[CoverageVerificationResult] = []
    for cfg_path in args.config:
        try:
            verifications.append(
                verify_config_coverage(
                    report,
                    cfg_path,
                    allow_partial_keys=args.allow_partial_keys,
                    allow_partial_layers=args.allow_partial_layers,
                    allow_default_scale=args.allow_default_scale,
                )
            )
        except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
            print(f"Error validating config '{cfg_path}': {exc}", file=sys.stderr)
            return 2

    if args.json:
        payload = {
            "inspection": report.to_dict(),
            "verifications": [v.to_dict() for v in verifications],
        }
        print(json.dumps(payload, indent=2, sort_keys=True))
    elif args.emit_yaml_keys:
        print(format_yaml_keys_snippet(report))
    else:
        _print_human_report(report, verifications)

    if any(not v.passed for v in verifications):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
