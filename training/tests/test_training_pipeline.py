"""Comprehensive headless unit tests for Endymion's Milestone 6 training toolkit.

Runs with macOS system Python (`/usr/bin/python3 -m unittest discover -s training/tests -v`)
with zero GPU, zero model weights, and zero external network calls.
"""

from __future__ import annotations

import contextlib
import copy
from http.server import BaseHTTPRequestHandler, HTTPServer
import io
import json
import os
from pathlib import Path
import platform
import struct
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from unittest import mock
import urllib.error
from typing import Any, Dict, List

try:
    import yaml  # type: ignore
except ImportError:  # pragma: no cover - optional when running without PyYAML
    yaml = None

TRAINING_DIR = Path(__file__).resolve().parent.parent
CONFIGS_DIR = TRAINING_DIR / "configs"

if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

import fuse_quantize_verify  # noqa: E402
import generate_synthetic  # noqa: E402
import inspect_qwen35_keys  # noqa: E402
import validate_dataset  # noqa: E402


def _make_synthetic_qwen35_weight_map(
    num_layers: int = 8,
    *,
    layer_root: str = "language_model.model",
    visual_prefix: str = "visual",
) -> Dict[str, str]:
    """Create a realistic Qwen 3.5 hybrid 3:1 (Gated DeltaNet + full attention) weight map."""
    weight_map: Dict[str, str] = {
        f"{layer_root}.embed_tokens.weight": "model-00001-of-00002.safetensors",
        f"{layer_root}.norm.weight": "model-00002-of-00002.safetensors",
        "language_model.lm_head.weight": "model-00002-of-00002.safetensors",
        # Auxiliary vision & MTP towers that should be ignored by text decoder inspection
        f"{visual_prefix}.blocks.0.attn.qkv.weight": "model-00001-of-00002.safetensors",
        "mtp.fc.weight": "model-00002-of-00002.safetensors",
    }

    for idx in range(num_layers):
        prefix = f"{layer_root}.layers.{idx}"
        shard = "model-00001-of-00002.safetensors" if idx < num_layers // 2 else "model-00002-of-00002.safetensors"
        weight_map[f"{prefix}.input_layernorm.weight"] = shard
        weight_map[f"{prefix}.post_attention_layernorm.weight"] = shard

        # Qwen 3.5 hybrid cadence: layers 0,1,2 linear_attn; layer 3 self_attn (3:1 ratio)
        if (idx + 1) % 4 == 0:
            for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
                weight_map[f"{prefix}.self_attn.{proj}.weight"] = shard
                weight_map[f"{prefix}.self_attn.{proj}.scales"] = shard
            weight_map[f"{prefix}.self_attn.q_norm.weight"] = shard
            weight_map[f"{prefix}.self_attn.k_norm.weight"] = shard
        else:
            for proj in ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj"):
                weight_map[f"{prefix}.linear_attn.{proj}.weight"] = shard
                weight_map[f"{prefix}.linear_attn.{proj}.scales"] = shard
            weight_map[f"{prefix}.linear_attn.conv1d.weight"] = shard
            weight_map[f"{prefix}.linear_attn.norm.weight"] = shard
            weight_map[f"{prefix}.linear_attn.A_log"] = shard
            weight_map[f"{prefix}.linear_attn.dt_bias"] = shard

        for mlp_proj in ("gate_proj", "up_proj", "down_proj"):
            weight_map[f"{prefix}.mlp.{mlp_proj}.weight"] = shard
            weight_map[f"{prefix}.mlp.{mlp_proj}.scales"] = shard

    return weight_map


def _write_synthetic_safetensors(path: Path, tensors: Dict[str, List[Any]]) -> None:
    """Write a minimal valid `.safetensors` binary file with real header metadata and tiny payload."""
    header: Dict[str, Any] = {"__metadata__": {"format": "mlx"}}
    offset = 0
    for name, shape in tensors.items():
        header[name] = {
            "dtype": "F16",
            "shape": shape,
            "data_offsets": [offset, offset + 4],
        }
        offset += 4
    header_bytes = json.dumps(header).encode("utf-8")
    with path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(header_bytes)))
        fh.write(header_bytes)
        fh.write(b"\x00" * offset)


def _valid_tutor_record(
    topic_label: str = "CPU cache false sharing",
    *,
    extra_user_suffix: str = "",
    assistant_reply: str | None = None,
    phase: str = "intuition_and_anchor",
    with_visual_tool: bool = True,
    multi_turn: bool = False,
) -> Dict[str, Any]:
    reply = assistant_reply or (
        "<think>Learner knows Swift actors. Bridge false sharing to two workers sharing one notebook page "
        "and note where the analogy breaks.</think>\n"
        f"Think of a 64-byte cache line like one shared sticky note holding two counters for {topic_label}. "
        "Even when two CPU cores edit different fields, coherence ping-pongs the whole line, slowing throughput "
        "without corrupting data (unlike a data race). Where do you think two adjacent `int64_t` fields land?"
    )
    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": "You are Endymion, a concise cognitive tutor."},
        {"role": "user", "content": f"Explain {topic_label} concisely.{extra_user_suffix}"},
    ]
    if with_visual_tool:
        messages.extend([
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_vis_1",
                        "type": "function",
                        "function": {
                            "name": "emit_visual_artifact",
                            "arguments": json.dumps({
                                "kind": "memory_layout",
                                "title": f"{topic_label} layout",
                                "body": "| bytes 0..7: a | bytes 8..15: b | bytes 16..63: pad |",
                            }),
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "name": "emit_visual_artifact",
                "tool_call_id": "call_vis_1",
                "content": json.dumps({"rendered": True}),
            },
        ])
    messages.append({"role": "assistant", "content": reply, "phase": phase})
    if multi_turn:
        messages.extend([
            {"role": "user", "content": f"They sit on the same cache line for {topic_label}, right? Confidence: 2."},
            {
                "role": "assistant",
                "content": f"Spot on for {topic_label}! Padding each counter to 64 bytes isolates ownership. Ready for a transfer check?",
            },
        ])

    return {
        "messages": messages,
        "metadata": {
            "license": "Apache-2.0",
            "source": "qwen35_selfplay",
            "generator_model": "mlx-community/Qwen3.5-35B-A3B-6bit",
            "judge_model": "mlx-community/Qwen3.5-27B-8bit",
        },
    }


class TestTrainingConfigs(unittest.TestCase):
    """Verify pyproject.toml and all training YAML configs enforce Milestone 6 invariants."""

    def test_pyproject_metadata_and_dependencies(self) -> None:
        pyproject_text = (TRAINING_DIR / "pyproject.toml").read_text(encoding="utf-8")
        self.assertIn('requires-python = ">=3.11"', pyproject_text)
        self.assertIn("Apache-2.0", pyproject_text)
        self.assertIn("mlx-lm>=0.30.0", pyproject_text)
        self.assertIn("pyyaml", pyproject_text)

    @unittest.skipIf(yaml is None, "PyYAML not installed")
    def test_all_yaml_configs_enforce_qwen35_safety_invariants(self) -> None:
        expected_configs = (
            "qwen35_9b_m1max_8bit.yaml",
            "qwen35_9b_m1max_lora_bakeoff.yaml",
            "qwen35_9b_m1max_dora_bakeoff.yaml",
            "qwen35_4b_m1max_bf16.yaml",
        )
        for filename in expected_configs:
            path = CONFIGS_DIR / filename
            self.assertTrue(path.is_file(), f"Missing config file: {path}")
            cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
            self.assertIsInstance(cfg, dict)

            self.assertTrue(cfg["mask_prompt"], f"{filename}: mask_prompt must be true")
            self.assertTrue(cfg["grad_checkpoint"], f"{filename}: grad_checkpoint must be true")
            self.assertEqual(cfg["num_layers"], -1, f"{filename}: must adapt all layers (-1)")
            self.assertEqual(cfg["max_seq_length"], 2560, f"{filename}: expected M1 Max safe max_seq_length=2560")
            self.assertEqual(cfg["save_every"], 100, f"{filename}: save_every must be 100")

            precision = fuse_quantize_verify.detect_base_model_precision(cfg["model"])
            self.assertFalse(
                precision.is_low_bit_4_or_less,
                f"{filename}: base model '{cfg['model']}' must not be <=4-bit on M1 Max",
            )

            lora = cfg["lora_parameters"]
            self.assertEqual(lora["rank"], 16, f"{filename}: rank must be 16")
            self.assertEqual(float(lora["scale"]), 16.0, f"{filename}: scale must be 16.0 (never default 20.0)")
            self.assertNotEqual(float(lora["scale"]), 20.0)
            self.assertAlmostEqual(float(lora["dropout"]), 0.05, places=6)

            keys = set(lora["keys"])
            self.assertTrue(any(k.startswith("linear_attn.") for k in keys), f"{filename}: missing Gated DeltaNet keys")
            self.assertTrue(any(k.startswith("self_attn.") for k in keys), f"{filename}: missing full-attention keys")
            self.assertTrue(any(k.startswith("mlp.") for k in keys), f"{filename}: missing MLP keys")

            sched = cfg["lr_schedule"]
            self.assertEqual(sched["name"], "cosine_decay")
            self.assertEqual(sched["warmup"], int(cfg["iters"] * 0.05))
            self.assertAlmostEqual(float(sched["arguments"][0]), float(cfg["learning_rate"]))
            self.assertEqual(int(sched["arguments"][1]), int(cfg["iters"] - sched["warmup"]))

    @unittest.skipIf(yaml is None, "PyYAML not installed")
    def test_specific_model_configs_match_plan_and_controlled_bakeoff(self) -> None:
        cfg_9b = yaml.safe_load((CONFIGS_DIR / "qwen35_9b_m1max_8bit.yaml").read_text(encoding="utf-8"))
        self.assertEqual(cfg_9b["model"], "mlx-community/Qwen3.5-9B-8bit")
        self.assertEqual(cfg_9b["fine_tune_type"], "lora")
        self.assertEqual(cfg_9b["batch_size"], 1)
        self.assertEqual(cfg_9b["grad_accumulation_steps"], 4)
        self.assertAlmostEqual(float(cfg_9b["learning_rate"]), 1.0e-5)
        self.assertAlmostEqual(float(cfg_9b["lr_schedule"]["arguments"][0]), 1.0e-5)
        self.assertAlmostEqual(float(cfg_9b["lr_schedule"]["arguments"][2]), 1.0e-6)
        self.assertEqual(cfg_9b["iters"], 1000)

        cfg_lora_bo = yaml.safe_load((CONFIGS_DIR / "qwen35_9b_m1max_lora_bakeoff.yaml").read_text(encoding="utf-8"))
        cfg_dora_bo = yaml.safe_load((CONFIGS_DIR / "qwen35_9b_m1max_dora_bakeoff.yaml").read_text(encoding="utf-8"))
        self.assertEqual(cfg_lora_bo["fine_tune_type"], "lora")
        self.assertEqual(cfg_dora_bo["fine_tune_type"], "dora")
        for shared_key in ("model", "data", "seed", "num_layers", "batch_size", "grad_accumulation_steps", "iters", "steps_per_eval", "learning_rate", "lr_schedule", "lora_parameters"):
            self.assertEqual(cfg_lora_bo[shared_key], cfg_dora_bo[shared_key], f"Bake-off mismatch on {shared_key}")
        self.assertAlmostEqual(float(cfg_dora_bo["learning_rate"]), 1.0e-5)
        self.assertEqual(cfg_dora_bo["iters"], 200)
        self.assertEqual(cfg_dora_bo["lr_schedule"]["warmup"], 10)
        self.assertEqual(cfg_dora_bo["lr_schedule"]["arguments"][1], 190)
        self.assertAlmostEqual(float(cfg_dora_bo["lr_schedule"]["arguments"][2]), 1.0e-6)

        cfg_4b = yaml.safe_load((CONFIGS_DIR / "qwen35_4b_m1max_bf16.yaml").read_text(encoding="utf-8"))
        self.assertEqual(cfg_4b["model"], "Qwen/Qwen3.5-4B")
        self.assertEqual(cfg_4b["fine_tune_type"], "lora")
        self.assertEqual(cfg_4b["batch_size"], 1)
        self.assertEqual(cfg_4b["grad_accumulation_steps"], 2)
        self.assertAlmostEqual(float(cfg_4b["learning_rate"]), 1.5e-5)
        self.assertAlmostEqual(float(cfg_4b["lr_schedule"]["arguments"][0]), 1.5e-5)
        self.assertAlmostEqual(float(cfg_4b["lr_schedule"]["arguments"][2]), 1.5e-6)
        self.assertEqual(cfg_4b["iters"], 1000)


class TestInspectQwen35Keys(unittest.TestCase):
    """Test zero-GPU Qwen 3.5 key inspection across MLX & official HF layouts and malformed inputs."""

    @unittest.skipIf(yaml is None, "PyYAML not installed")
    def test_repo_configs_pass_against_synthetic_qwen35_index_and_official_hf_layout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # 1. MLX VLM layout: language_model.model.layers.* + visual.*
            model_dir = Path(tmp) / "Qwen3.5-9B-8bit"
            model_dir.mkdir()
            (model_dir / "config.json").write_text(
                json.dumps({"model_type": "qwen3_5", "quantization": {"bits": 8, "group_size": 64}}),
                encoding="utf-8",
            )
            (model_dir / "model.safetensors.index.json").write_text(
                json.dumps({"metadata": {}, "weight_map": _make_synthetic_qwen35_weight_map(8)}),
                encoding="utf-8",
            )

            report = inspect_qwen35_keys.analyze_qwen35_layers(model_dir)
            self.assertEqual(report.inspection_mode, "safetensors_index")
            self.assertEqual(report.total_decoder_layers, 8)
            self.assertEqual(len(report.gated_deltanet_layer_indices), 6)
            self.assertEqual(len(report.full_attention_layer_indices), 2)
            self.assertEqual(report.quantization_bits, 8)
            self.assertNotIn("linear_attn.conv1d", report.gated_deltanet_keys)
            self.assertNotIn("self_attn.q_norm", report.full_attention_keys)

            for cfg_name in (
                "qwen35_9b_m1max_8bit.yaml",
                "qwen35_9b_m1max_lora_bakeoff.yaml",
                "qwen35_9b_m1max_dora_bakeoff.yaml",
                "qwen35_4b_m1max_bf16.yaml",
            ):
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = inspect_qwen35_keys.main([
                        "--model",
                        str(model_dir),
                        "--config",
                        str(CONFIGS_DIR / cfg_name),
                        "--json",
                    ])
                self.assertEqual(rc, 0, f"Expected {cfg_name} to pass Qwen 3.5 key coverage check")
                parsed = json.loads(buf.getvalue())
                self.assertTrue(parsed["verifications"][0]["passed"])

            # 2. Official HF BF16 layout: model.language_model.layers.* + model.visual.*
            hf_dir = Path(tmp) / "Qwen3.5-4B-HF"
            hf_dir.mkdir()
            (hf_dir / "model.safetensors.index.json").write_text(
                json.dumps({
                    "weight_map": _make_synthetic_qwen35_weight_map(
                        8,
                        layer_root="model.language_model",
                        visual_prefix="model.visual",
                    )
                }),
                encoding="utf-8",
            )
            hf_report = inspect_qwen35_keys.analyze_qwen35_layers(hf_dir)
            self.assertEqual(hf_report.total_decoder_layers, 8)
            self.assertEqual(len(hf_report.gated_deltanet_layer_indices), 6)
            self.assertEqual(len(hf_report.full_attention_layer_indices), 2)
            hf_res = inspect_qwen35_keys.verify_config_coverage(
                hf_report, CONFIGS_DIR / "qwen35_4b_m1max_bf16.yaml"
            )
            self.assertTrue(hf_res.passed, f"HF layout should pass: {hf_res.errors}")

    @unittest.skipIf(yaml is None, "PyYAML not installed")
    def test_fails_when_gated_deltanet_keys_are_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp) / "qwen35_mock"
            model_dir.mkdir()
            (model_dir / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": _make_synthetic_qwen35_weight_map(8)}),
                encoding="utf-8",
            )
            bad_cfg = Path(tmp) / "missing_deltanet.yaml"
            bad_cfg.write_text(
                yaml.safe_dump({
                    "num_layers": -1,
                    "lora_parameters": {
                        "rank": 16,
                        "scale": 16.0,
                        "keys": [
                            "self_attn.q_proj",
                            "self_attn.k_proj",
                            "self_attn.v_proj",
                            "self_attn.o_proj",
                            "mlp.gate_proj",
                            "mlp.up_proj",
                            "mlp.down_proj",
                        ],
                    },
                }),
                encoding="utf-8",
            )

            proc = subprocess.run(
                [
                    sys.executable,
                    str(TRAINING_DIR / "inspect_qwen35_keys.py"),
                    "--model",
                    str(model_dir),
                    "--config",
                    str(bad_cfg),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("Gated DeltaNet", proc.stdout)
            self.assertIn("SKIPPED", proc.stdout)

    @unittest.skipIf(yaml is None, "PyYAML not installed")
    def test_fails_on_unknown_key_default_scale_20_and_invalid_num_layers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp) / "qwen35_mock"
            model_dir.mkdir()
            (model_dir / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": _make_synthetic_qwen35_weight_map(4)}),
                encoding="utf-8",
            )
            report = inspect_qwen35_keys.analyze_qwen35_layers(model_dir)

            typo_cfg = Path(tmp) / "typo_scale20.yaml"
            typo_cfg.write_text(
                yaml.safe_dump({
                    "num_layers": -1,
                    "lora_parameters": {
                        "rank": 16,
                        "scale": 20.0,
                        "keys": report.all_targetable_linear_keys + ["linear_attn.in_proj_qkvz"],
                    },
                }),
                encoding="utf-8",
            )
            result = inspect_qwen35_keys.verify_config_coverage(report, typo_cfg)
            self.assertFalse(result.passed)
            self.assertIn("linear_attn.in_proj_qkvz", result.unknown_configured_keys)
            self.assertTrue(any("20.0" in err for err in result.errors))

            # Explicitly reject num_layers: 0, -2, and boolean True
            for bad_nl in (0, -2, True):
                bad_nl_cfg = Path(tmp) / f"bad_nl_{bad_nl}.yaml"
                bad_nl_cfg.write_text(
                    yaml.safe_dump({
                        "num_layers": bad_nl,
                        "lora_parameters": {
                            "rank": 16,
                            "scale": 16.0,
                            "keys": report.all_targetable_linear_keys,
                        },
                    }),
                    encoding="utf-8",
                )
                nl_res = inspect_qwen35_keys.verify_config_coverage(report, bad_nl_cfg)
                self.assertFalse(nl_res.passed, f"Expected num_layers={bad_nl!r} to fail")
                self.assertTrue(any("num_layers" in e for e in nl_res.errors))

    @unittest.skipIf(yaml is None, "PyYAML not installed")
    def test_reads_binary_safetensors_header_without_index_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp) / "qwen35_bf16"
            model_dir.mkdir()
            tensors: Dict[str, List[int]] = {}
            for key in _make_synthetic_qwen35_weight_map(4).keys():
                if key.endswith(".scales"):
                    continue
                if "conv1d" in key:
                    tensors[key] = [64, 4, 1]
                elif "norm" in key or key.endswith(("A_log", "dt_bias")):
                    tensors[key] = [64]
                else:
                    tensors[key] = [64, 64]
            _write_synthetic_safetensors(model_dir / "model.safetensors", tensors)

            report = inspect_qwen35_keys.analyze_qwen35_layers(model_dir)
            self.assertEqual(report.inspection_mode, "safetensors_header")
            self.assertEqual(report.total_decoder_layers, 4)
            self.assertEqual(len(report.gated_deltanet_layer_indices), 3)
            self.assertEqual(len(report.full_attention_layer_indices), 1)
            res = inspect_qwen35_keys.verify_config_coverage(
                report, CONFIGS_DIR / "qwen35_4b_m1max_bf16.yaml"
            )
            self.assertTrue(res.passed, f"Unexpected errors: {res.errors}")

    @unittest.skipIf(yaml is None, "PyYAML not installed")
    def test_fails_when_num_layers_omitted_on_deep_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp) / "qwen35_24l"
            model_dir.mkdir()
            (model_dir / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": _make_synthetic_qwen35_weight_map(24)}),
                encoding="utf-8",
            )
            report = inspect_qwen35_keys.analyze_qwen35_layers(model_dir)
            omitted_cfg = Path(tmp) / "omitted_num_layers.yaml"
            omitted_cfg.write_text(
                yaml.safe_dump({
                    "lora_parameters": {
                        "rank": 16,
                        "scale": 16.0,
                        "keys": report.all_targetable_linear_keys,
                    },
                }),
                encoding="utf-8",
            )
            res = inspect_qwen35_keys.verify_config_coverage(report, omitted_cfg)
            self.assertFalse(res.passed)
            self.assertTrue(any("num_layers" in err for err in res.errors))

    def test_rejects_malformed_safetensors_headers_and_non_dict_index_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # 1. Oversized header length (> 256 MiB)
            oversized = Path(tmp) / "oversized.safetensors"
            oversized.write_bytes(struct.pack("<Q", inspect_qwen35_keys.MAX_SAFETENSORS_HEADER_BYTES + 1))
            with self.assertRaises(ValueError):
                inspect_qwen35_keys.read_safetensors_header_keys(oversized)

            # 2. Non-JSON header bytes
            non_json = Path(tmp) / "non_json.safetensors"
            payload = b"<<<not json>>>"
            non_json.write_bytes(struct.pack("<Q", len(payload)) + payload)
            with self.assertRaises(json.JSONDecodeError):
                inspect_qwen35_keys.read_safetensors_header_keys(non_json)

            # 3. Non-numeric shape entry in header
            bad_shape = Path(tmp) / "bad_shape.safetensors"
            _write_synthetic_safetensors(bad_shape, {"model.layers.0.mlp.gate_proj.weight": ["not_an_int", 64]})
            with self.assertRaises(ValueError):
                inspect_qwen35_keys.read_safetensors_header_keys(bad_shape)

            # 4. Non-dict index.json root (`[]`)
            bad_idx_dir = Path(tmp) / "bad_idx"
            bad_idx_dir.mkdir()
            (bad_idx_dir / "model.safetensors.index.json").write_text("[]", encoding="utf-8")
            with self.assertRaises(ValueError):
                inspect_qwen35_keys.analyze_qwen35_layers(bad_idx_dir)


class TestValidateDataset(unittest.TestCase):
    """Test schema, provenance, cognitive load, hint ladder, dual coding, leakage, splits & Seatbelt sandbox."""

    def test_rejects_malformed_jsonl_and_broken_role_alternation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.jsonl"
            lines = [
                "{not valid json",
                json.dumps({"messages": [{"role": "user", "content": "A"}, {"role": "user", "content": "B"}]}),
                json.dumps({
                    "messages": [
                        {"role": "user", "content": "Explain paging."},
                        {"role": "tool", "content": "{}"},
                        {"role": "assistant", "content": "Done."},
                    ]
                }),
            ]
            path.write_text("\n".join(lines) + "\n", encoding="utf-8")

            summary, valid = validate_dataset.validate_dataset([(path, "train", False)])
            self.assertFalse(summary.passed)
            self.assertEqual(len(valid), 0)
            codes = {issue.code for issue in summary.issues}
            self.assertIn("malformed_json", codes)
            self.assertIn("consecutive_user_turns", codes)
            self.assertIn("orphan_tool_message", codes)

    def test_provenance_guards_and_untrusted_is_gold_cannot_bypass(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            contaminated = Path(tmp) / "contaminated.jsonl"
            rec_claude = _valid_tutor_record("Raft leader election")
            rec_claude["metadata"]["generator_model"] = "claude-3-5-sonnet-20241022"
            rec_gpt = _valid_tutor_record("B+ tree splits")
            rec_gpt["metadata"]["source"] = "distilled_from_gpt-4o"
            # Untrusted record self-declaring is_gold=True without license MUST NOT bypass --strict-provenance!
            rec_spoofed_gold = {
                "messages": _valid_tutor_record("TCP slow start")["messages"],
                "metadata": {"is_gold": True, "source": "endymion_gold_session"},
            }

            contaminated.write_text(
                "\n".join(json.dumps(r) for r in (rec_claude, rec_gpt, rec_spoofed_gold)) + "\n",
                encoding="utf-8",
            )

            summary_relaxed, _ = validate_dataset.validate_dataset(
                [(contaminated, "train", False)],
                strict_provenance=False,
            )
            self.assertFalse(summary_relaxed.passed)
            closed_issues = [i for i in summary_relaxed.issues if i.code == "closed_api_contamination"]
            self.assertEqual(len(closed_issues), 2)
            # Untrusted --input self-declared is_gold must NOT be counted as trusted gold!
            self.assertEqual(summary_relaxed.gold_records, 0)

            summary_strict, _ = validate_dataset.validate_dataset(
                [(contaminated, "train", False)],
                strict_provenance=True,
            )
            # Spoofed gold record on line 3 must fail missing_license under --strict-provenance!
            line3_codes = {i.code for i in summary_strict.issues if i.line_number == 3}
            self.assertIn("missing_license", line3_codes)

            # Trusted --gold-input with clean messages-only export passes, but disallowed license still fails!
            gold_ok = Path(tmp) / "gold_ok.jsonl"
            gold_ok.write_text(json.dumps({"messages": _valid_tutor_record("TLB")["messages"]}) + "\n", encoding="utf-8")
            s_ok, valid_gold = validate_dataset.validate_dataset([(gold_ok, "gold_0", True)], strict_provenance=True)
            self.assertTrue(s_ok.passed, f"Trusted gold export should pass: {s_ok.issues}")
            self.assertEqual(s_ok.gold_records, 1)
            self.assertEqual(len(valid_gold), 1)

            gold_bad_lic = Path(tmp) / "gold_bad_license.jsonl"
            gold_bad_lic.write_text(
                json.dumps({
                    "messages": _valid_tutor_record("TLB")["messages"],
                    "metadata": {"license": "CC-BY-NC-4.0"},
                }) + "\n",
                encoding="utf-8",
            )
            s_bad_lic, _ = validate_dataset.validate_dataset([(gold_bad_lic, "gold_0", True)], strict_provenance=True)
            self.assertFalse(s_bad_lic.passed)
            self.assertIn("invalid_license", {i.code for i in s_bad_lic.issues})

    def test_word_ceiling_ignores_think_and_code_and_flags_think_only_reply(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            infodump_prose = " ".join(["explanation"] * 150) + "?"
            rec_bad = _valid_tutor_record("WAL recovery", assistant_reply=infodump_prose)

            huge_think = " ".join(["reasoning"] * 200)
            huge_c_code = "\n".join(f"int x{i} = {i}; // comment words here" for i in range(40))
            huge_py_code = "\n".join(f"val_{i} = {i}  # python trace words" for i in range(40))
            concise_with_blocks = (
                f"prefilled thoughts {huge_think}</think>\n"
                f"<think>{huge_think}</think>\n"
                "A write-ahead log writes the intent to disk before modifying data pages.\n"
                f"```c\n{huge_c_code}\n```\n"
                f"~~~python\n{huge_py_code}\n~~~\n"
                "What happens if power fails right before the log flush?"
            )
            rec_ok = _valid_tutor_record("WAL crash recovery", assistant_reply=concise_with_blocks)

            rec_think_only = _valid_tutor_record(
                "Empty prose",
                assistant_reply="<think>Only private thoughts, zero learner-facing reply.</think>",
            )

            p_bad = Path(tmp) / "infodump.jsonl"
            p_ok = Path(tmp) / "concise.jsonl"
            p_empty = Path(tmp) / "think_only.jsonl"
            p_bad.write_text(json.dumps(rec_bad) + "\n", encoding="utf-8")
            p_ok.write_text(json.dumps(rec_ok) + "\n", encoding="utf-8")
            p_empty.write_text(json.dumps(rec_think_only) + "\n", encoding="utf-8")

            s_bad, _ = validate_dataset.validate_dataset([(p_bad, "train", False)], max_words=60)
            self.assertFalse(s_bad.passed)
            self.assertIn("word_ceiling_exceeded", {i.code for i in s_bad.issues})

            s_ok, _ = validate_dataset.validate_dataset([(p_ok, "train", False)], max_words=60)
            self.assertTrue(s_ok.passed, f"Expected think+code to be excluded from word cap: {s_ok.issues}")

            s_empty, _ = validate_dataset.validate_dataset([(p_empty, "train", False)], max_words=60)
            self.assertFalse(s_empty.passed)
            self.assertIn("empty_visible_prose", {i.code for i in s_empty.issues})

    def test_hint_ladder_spoiler_clamps_rung_and_enforces_dual_coding(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # Rung 0 in hint_ladder MUST clamp to rung 1 and still catch spoilers!
            rec_spoiler_rung0 = {
                "messages": [
                    {"role": "user", "content": "I think offset is 4. [phase: hint_ladder, hint_rung: 0]"},
                    {"role": "assistant", "content": "Not quite — the final answer is 8 because int64_t is 8 bytes."},
                ],
                "metadata": {"license": "Apache-2.0", "source": "qwen35_selfplay"},
            }
            rec_rung4_ok = {
                "messages": [
                    {"role": "user", "content": "Still stuck. [phase: hint_ladder, hint_rung: 4]"},
                    {
                        "role": "assistant",
                        "content": (
                            "Here is the full solution: `int64_t a` uses bytes 0..7 so `b` starts at offset 8. "
                            "Now for a transfer check: if `a` were `int32_t` followed by `int64_t b`, what offset would alignment pick?"
                        ),
                    },
                ],
                "metadata": {"license": "Apache-2.0", "source": "qwen35_selfplay"},
            }
            rec_no_visual = _valid_tutor_record(
                "Virtual memory paging",
                phase="concrete_trace",
                with_visual_tool=False,
                assistant_reply="A page table maps virtual page numbers to physical frames. What happens on a TLB miss?",
            )

            p1 = Path(tmp) / "spoiler.jsonl"
            p2 = Path(tmp) / "rung4.jsonl"
            p3 = Path(tmp) / "novis.jsonl"
            p1.write_text(json.dumps(rec_spoiler_rung0) + "\n", encoding="utf-8")
            p2.write_text(json.dumps(rec_rung4_ok) + "\n", encoding="utf-8")
            p3.write_text(json.dumps(rec_no_visual) + "\n", encoding="utf-8")

            # Non-hint phase carrying `hint_rung: 0` (matching Swift PromptCompiler output) must NOT
            # be treated as a hint turn or falsely reject "the solution is" prose!
            rec_formalize_rung0 = _valid_tutor_record(
                "Struct alignment formalization",
                phase="formalizeAndName",
                extra_user_suffix=" [phase: formalizeAndName, hint_rung: 0]",
                assistant_reply=(
                    "Formally, the solution is to align each counter to a 64-byte boundary so two cores never share "
                    "a cache line. Can you state the invariant in one sentence?"
                ),
            )
            p4 = Path(tmp) / "formalize_rung0.jsonl"
            p4.write_text(json.dumps(rec_formalize_rung0) + "\n", encoding="utf-8")

            s1, _ = validate_dataset.validate_dataset([(p1, "train", False)], strict_provenance=True)
            self.assertIn("hint_ladder_spoiler", {i.code for i in s1.issues})

            s2, _ = validate_dataset.validate_dataset([(p2, "train", False)], strict_provenance=True)
            self.assertTrue(s2.passed, f"Rung 4 with transfer check should pass: {s2.issues}")

            s3, _ = validate_dataset.validate_dataset([(p3, "train", False)], strict_provenance=True)
            self.assertIn("missing_dual_coding_artifact", {i.code for i in s3.issues})

            s4, _ = validate_dataset.validate_dataset([(p4, "train", False)], strict_provenance=True)
            self.assertTrue(s4.passed, f"Non-hint formalizeAndName with hint_rung: 0 should pass: {s4.issues}")

    def test_detects_exact_near_duplicate_and_valid_test_split_leakage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base_rec = _valid_tutor_record("MESI cache coherence protocol")
            # Distinct paraphrased user prompt (NOT exact user match!) so near-duplicate Jaccard MUST fire.
            near_dup_rec = _valid_tutor_record(
                "MESI cache coherence protocol",
                extra_user_suffix=" Please keep it short for review.",
                assistant_reply=(
                    "Think of a 64-byte cache line like one shared sticky note holding two counters for "
                    "MESI cache coherence protocol. Even when two CPU cores edit different fields, coherence "
                    "ping-pongs the whole line, slowing throughput without corrupting data (unlike a data race). "
                    "Where do you think two adjacent `int64_t` fields land?"
                ),
            )
            valid_only_rec = _valid_tutor_record("B+ tree leaf splitting and page fanout")

            train_p = Path(tmp) / "train.jsonl"
            valid_p = Path(tmp) / "valid.jsonl"
            test_p = Path(tmp) / "test.jsonl"

            train_p.write_text(json.dumps(base_rec) + "\n", encoding="utf-8")
            valid_p.write_text(
                json.dumps(base_rec) + "\n" + json.dumps(valid_only_rec) + "\n",
                encoding="utf-8",
            )
            # test.jsonl has BOTH a near-duplicate of train AND an exact duplicate of valid!
            test_p.write_text(
                json.dumps(near_dup_rec) + "\n" + json.dumps(valid_only_rec) + "\n",
                encoding="utf-8",
            )

            summary, _ = validate_dataset.validate_dataset(
                [(train_p, "train", False), (valid_p, "valid", False), (test_p, "test", False)],
                near_dup_threshold=0.70,
            )
            self.assertFalse(summary.passed)
            codes = {i.code for i in summary.issues}
            self.assertGreaterEqual(summary.near_dup_leakage_pairs, 1)
            self.assertIn("near_duplicate_split_leakage", codes)
            self.assertIn("exact_split_leakage", codes)
            # Confirm (valid, test) leakage was caught specifically!
            self.assertTrue(
                any("valid:2" in i.message and i.split == "test" for i in summary.issues),
                f"Expected valid<->test leakage issue in {[i.message for i in summary.issues]}",
            )

    def test_prepare_splits_qwen35_tool_dict_cumulative_prefixes_and_train_only_gold_upsampling(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            raw_syn = Path(tmp) / "synthetic.jsonl"
            raw_gold = Path(tmp) / "gold.jsonl"
            out_dir = Path(tmp) / "prepared"

            syn_records: List[Dict[str, Any]] = []
            for i in range(12):
                code_lines = "\n".join(f"# trace step {j} for topic {i}" for j in range((i % 4) * 35 + 2))
                reply = (
                    f"Concrete trace for topic number {i}: keep each invariant small.\n"
                    f"```python\n{code_lines}\n```\n"
                    f"What changes at step {i + 1}?"
                )
                syn_records.append(
                    _valid_tutor_record(f"Unique CS topic #{i}", assistant_reply=reply, multi_turn=True)
                )

            # Add one duplicate and one contaminated record to confirm --drop-invalid + dedup
            syn_records.append(syn_records[0])
            bad_rec = _valid_tutor_record("Bad closed record")
            bad_rec["metadata"]["source"] = "openai_gpt4"
            syn_records.append(bad_rec)

            # 6 distinct multi-turn Gold sessions so gold lands in train AND valid/test
            gold_records = [
                {"messages": _valid_tutor_record(f"Gold real study session #{g}", multi_turn=True)["messages"]}
                for g in range(6)
            ]

            raw_syn.write_text("\n".join(json.dumps(r) for r in syn_records) + "\n", encoding="utf-8")
            raw_gold.write_text("\n".join(json.dumps(r) for r in gold_records) + "\n", encoding="utf-8")

            out_buf = io.StringIO()
            with contextlib.redirect_stdout(out_buf):
                rc = validate_dataset.main([
                    "--input",
                    str(raw_syn),
                    "--gold-input",
                    str(raw_gold),
                    "--strict-provenance",
                    "--prepare-splits",
                    "--drop-invalid",
                    "--gold-weight",
                    "2",
                    "--valid-ratio",
                    "0.20",
                    "--test-ratio",
                    "0.15",
                    "--output-dir",
                    str(out_dir),
                    "--seed",
                    "42",
                    "--json",
                ])
            self.assertEqual(rc, 0)
            cli_payload = json.loads(out_buf.getvalue())
            self.assertEqual(cli_payload["validation"]["invalid_records"], 1)
            self.assertTrue(
                any(i["code"] == "closed_api_contamination" for i in cli_payload["validation"]["issues"])
            )

            manifest = json.loads((out_dir / "dataset_manifest.json").read_text(encoding="utf-8"))
            self.assertTrue(manifest["cumulative_prefix_expanded"])
            train_info = manifest["splits"]["train"]
            # Each multi_turn + with_visual_tool dialogue has 3 assistant turns -> 3 cumulative prefixes!
            self.assertEqual(train_info["unique_gold_count"], train_info["unique_gold_dialogues"] * 3)
            self.assertEqual(train_info["upsampled_gold_count"], train_info["unique_gold_count"] * 2)

            # Verify valid & test Gold records are NOT upsampled (exact 1x per prefix, zero duplicate lines!)
            for split_name in ("valid", "test"):
                split_lines = [
                    line for line in (out_dir / f"{split_name}.jsonl").read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
                self.assertEqual(
                    len(split_lines),
                    len(set(split_lines)),
                    f"{split_name}.jsonl must NOT contain upsampled duplicate Gold records",
                )

            # Verify Qwen 3.5 chat_template.jinja compatibility:
            #   1. `tool_calls[].function.arguments` is decoded to `dict` (NEVER `str`!)
            #   2. `tools` schema array is attached whenever `tool_calls` appear
            #   3. No leaked `metadata` keys
            train_objs = [
                json.loads(line)
                for line in (out_dir / "train.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(len(train_objs), train_info["count"])
            saw_tool_call_dict = False
            saw_tool_prefix_target = False
            for obj in train_objs:
                self.assertTrue(set(obj.keys()).issubset({"messages", "tools"}))
                if obj["messages"][-1].get("tool_calls"):
                    saw_tool_prefix_target = True
                for msg in obj["messages"]:
                    if msg.get("tool_calls"):
                        self.assertIn("tools", obj)
                        self.assertEqual(len(obj["tools"]), 8)
                        for call in msg["tool_calls"]:
                            self.assertIsInstance(call["function"]["arguments"], dict)
                            saw_tool_call_dict = True
            self.assertTrue(saw_tool_call_dict)
            self.assertTrue(saw_tool_prefix_target, "Expected cumulative prefix supervising tool_calls emission")

            # Verify ascending length-bucket ordering in train.jsonl
            est_lengths = [validate_dataset.estimate_token_length(obj) for obj in train_objs]
            self.assertEqual(est_lengths, sorted(est_lengths))

            # Verify ZERO cross-split leakage across (train, valid), (train, test), and (valid, test)!
            recheck_summary, _ = validate_dataset.validate_dataset([
                (out_dir / "train.jsonl", "train", False),
                (out_dir / "valid.jsonl", "valid", False),
                (out_dir / "test.jsonl", "test", False),
            ])
            self.assertTrue(recheck_summary.passed, f"Prepared splits failed re-validation: {recheck_summary.issues}")
            self.assertEqual(recheck_summary.exact_leakage_pairs, 0)
            self.assertEqual(recheck_summary.near_dup_leakage_pairs, 0)

    def test_verify_code_sandbox_isolation_and_recovery_dialogue(self) -> None:
        # 1. Fail closed when sandbox-exec is unavailable (unless allow_unsandboxed=True)
        closed_res = validate_dataset.verify_code_snippet_sandboxed(
            "python",
            "print(42)",
            expected_output="42",
            sandbox_exec_path="/nonexistent/sandbox-exec",
        )
        self.assertFalse(closed_res.succeeded)
        self.assertIn("refusing", (closed_res.error_detail or "").lower())

        # 2. On macOS with Seatbelt, verify isolation guarantees:
        if platform.system() == "Darwin" and Path("/usr/bin/sandbox-exec").is_file():
            real_home = os.path.realpath(os.path.expanduser("~"))

            # 2a. Reading real $HOME is blocked by Seatbelt
            home_read_res = validate_dataset.verify_code_snippet_sandboxed(
                "python",
                f"import os; print(os.listdir({real_home!r}))",
            )
            self.assertFalse(home_read_res.succeeded, "Seatbelt must deny reads under real $HOME")

            # 2b. Network connections are blocked by Seatbelt
            net_res = validate_dataset.verify_code_snippet_sandboxed(
                "python",
                "import socket; s = socket.socket(); s.settimeout(1.0); s.connect(('1.1.1.1', 80))",
            )
            self.assertFalse(net_res.succeeded, "Seatbelt must deny outbound network access")

            # 2c. clang #include outside tmp_dir (under real $HOME) is blocked during compile
            c_include_res = validate_dataset.verify_code_snippet_sandboxed(
                "c",
                f'#include "{real_home}/.zshrc"\nint main(void) {{ return 0; }}\n',
            )
            self.assertFalse(c_include_res.succeeded, "Seatbelt must wrap clang compile and block $HOME includes")

            # 2d. Runaway stdout is capped safely with stdout_truncated=True
            trunc_res = validate_dataset.verify_code_snippet_sandboxed(
                "python",
                "print('A' * 100000)",
                max_output_bytes=4096,
            )
            self.assertTrue(trunc_res.succeeded)
            self.assertTrue(trunc_res.stdout_truncated)
            self.assertLessEqual(len(trunc_res.stdout.encode("utf-8")), 4096)

            # 2e. Timed-out child + forked grandchild process group is cleanly reaped
            with tempfile.TemporaryDirectory() as pid_dir:
                # Write child PID inside snippet's own stdout before spawning grandchild and sleeping
                reap_code = (
                    "import subprocess, sys, time\n"
                    "p = subprocess.Popen(['/bin/sleep', '30'])\n"
                    "print(p.pid, flush=True)\n"
                    "time.sleep(30)\n"
                )
                reap_res = validate_dataset.verify_code_snippet_sandboxed(
                    "python",
                    reap_code,
                    run_timeout=0.3,
                )
                self.assertTrue(reap_res.timed_out)
                self.assertFalse(reap_res.succeeded)
                child_pid_text = reap_res.stdout.strip().splitlines()[0] if reap_res.stdout.strip() else ""
                if child_pid_text.isdigit():
                    child_pid = int(child_pid_text)
                    time.sleep(0.1)
                    with self.assertRaises(ProcessLookupError):
                        os.kill(child_pid, 0)

        # 3. `code_verifier_recovery` dialogue: attempt 1 fails (recorded succeeded=false) -> attempt 2 passes!
        with tempfile.TemporaryDirectory() as tmp:
            recovery_record = {
                "messages": [
                    {"role": "user", "content": "Verify struct offset in C."},
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {
                                    "name": "verify_code_snippet",
                                    "arguments": {
                                        "language": "c",
                                        "code": "int main(void) { printf(\"%zu\\n\", offsetof(struct S, b)); return 0; }\n",
                                        "expected_output": "8",
                                    },
                                },
                            }
                        ],
                    },
                    {
                        "role": "tool",
                        "name": "verify_code_snippet",
                        "tool_call_id": "call_1",
                        "content": json.dumps({"succeeded": False, "compile_exit_code": 1, "stderr": "missing headers"}),
                    },
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_2",
                                "type": "function",
                                "function": {
                                    "name": "verify_code_snippet",
                                    "arguments": {
                                        "language": "c",
                                        "code": (
                                            "#include <stddef.h>\n"
                                            "#include <stdint.h>\n"
                                            "#include <stdio.h>\n"
                                            "struct Counters { int64_t a; int64_t b; };\n"
                                            "int main(void) { printf(\"%zu\\n\", offsetof(struct Counters, b)); return 0; }\n"
                                        ),
                                        "expected_output": "8",
                                    },
                                },
                            }
                        ],
                    },
                    {
                        "role": "tool",
                        "name": "verify_code_snippet",
                        "tool_call_id": "call_2",
                        "content": json.dumps({"succeeded": True, "stdout": "8\n"}),
                    },
                    {
                        "role": "assistant",
                        "content": "After adding `<stddef.h>`, `<stdint.h>`, and `<stdio.h>`, `b` compiles cleanly at offset 8. How much padding separates them?",
                    },
                ],
                "metadata": {"license": "Apache-2.0", "source": "qwen35_selfplay"},
            }

            bad_py_record = {
                "messages": [
                    {"role": "user", "content": "Show a working Python sum."},
                    {
                        "role": "assistant",
                        "content": "Here is the snippet:\n```python\nprint(1 / 0)\n```\nWhat does it output?",
                    },
                ],
                "metadata": {"license": "Apache-2.0", "source": "qwen35_selfplay"},
            }

            p_rec = Path(tmp) / "recovery.jsonl"
            p_bad = Path(tmp) / "bad_code.jsonl"
            p_rec.write_text(json.dumps(recovery_record) + "\n", encoding="utf-8")
            p_bad.write_text(json.dumps(bad_py_record) + "\n", encoding="utf-8")

            s_rec, _ = validate_dataset.validate_dataset(
                [(p_rec, "train", False)],
                strict_provenance=True,
                strict_tools=True,
                verify_code=True,
            )
            self.assertTrue(s_rec.passed, f"code_verifier_recovery trajectory should pass: {s_rec.issues}")
            self.assertEqual(s_rec.code_snippets_verified, 2)
            self.assertEqual(s_rec.code_snippets_failed, 0)

            s_bad, _ = validate_dataset.validate_dataset(
                [(p_bad, "train", False)],
                strict_provenance=True,
                verify_code=True,
            )
            self.assertFalse(s_bad.passed)
            self.assertEqual(s_bad.code_snippets_failed, 1)
            self.assertIn("code_verification_failed", {i.code for i in s_bad.issues})

    def test_accepts_swift_gold_export_tool_calls_but_rejects_dangling_empty_tool_call(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            swift_gold = {
                "messages": [
                    {"role": "user", "content": "Explain CPU cache false sharing."},
                    {
                        "role": "assistant",
                        "content": "Two counters share a 64-byte cache line and ping-pong ownership. Where is offset b?",
                        "tool_calls": [
                            {
                                "id": "call-1",
                                "type": "function",
                                "function": {
                                    "name": "emit_visual_artifact",
                                    "arguments": '{"body":"|a|b|","kind":"memory_layout","title":"Cache line"}',
                                },
                            }
                        ],
                    },
                    {"role": "user", "content": "At byte 8!"},
                    {"role": "assistant", "content": "Spot on! Padding to 64 bytes isolates each core's counter."},
                ]
            }
            dangling = {
                "messages": [
                    {"role": "user", "content": "Explain CPU cache false sharing."},
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "type": "function",
                                "function": {"name": "read_learner_profile", "arguments": "{}"},
                            }
                        ],
                    },
                ],
                "metadata": {"license": "Apache-2.0", "source": "qwen35_selfplay"},
            }

            p_gold = Path(tmp) / "swift_gold.jsonl"
            p_dangling = Path(tmp) / "dangling.jsonl"
            p_gold.write_text(json.dumps(swift_gold) + "\n", encoding="utf-8")
            p_dangling.write_text(json.dumps(dangling) + "\n", encoding="utf-8")

            s_gold, _ = validate_dataset.validate_dataset(
                [(p_gold, "gold_0", True)],
                strict_provenance=True,
                strict_tools=True,
            )
            self.assertTrue(s_gold.passed, f"Swift gold export should pass: {s_gold.issues}")

            s_dangling, _ = validate_dataset.validate_dataset(
                [(p_dangling, "train", False)],
                strict_provenance=True,
                strict_tools=True,
            )
            self.assertFalse(s_dangling.passed)
            self.assertIn("dangling_tool_call", {i.code for i in s_dangling.issues})

    def test_prepare_splits_clusters_near_duplicates_to_prevent_cross_split_leakage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "near_dups.jsonl"
            out_dir = Path(tmp) / "prepared"
            records: List[Dict[str, Any]] = []
            for i in range(10):
                records.append(_valid_tutor_record(f"Distinct systems topic alpha_{i} and invariant_{i}"))
            for variant in ("v1", "v2", "v3", "v4"):
                records.append(
                    _valid_tutor_record(
                        "Distinct systems topic alpha_0 and invariant_0",
                        extra_user_suffix=f" ({variant})",
                    )
                )
            raw.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

            out_buf = io.StringIO()
            with contextlib.redirect_stdout(out_buf):
                rc = validate_dataset.main([
                    "--input",
                    str(raw),
                    "--strict-provenance",
                    "--prepare-splits",
                    "--valid-ratio",
                    "0.25",
                    "--test-ratio",
                    "0.15",
                    "--output-dir",
                    str(out_dir),
                    "--seed",
                    "7",
                ])
            self.assertEqual(rc, 0)

            recheck, _ = validate_dataset.validate_dataset([
                (out_dir / "train.jsonl", "train", False),
                (out_dir / "valid.jsonl", "valid", False),
                (out_dir / "test.jsonl", "test", False),
            ])
            self.assertTrue(recheck.passed, f"Near-dup clustering leaked across splits: {recheck.issues}")
            self.assertEqual(recheck.exact_leakage_pairs, 0)
            self.assertEqual(recheck.near_dup_leakage_pairs, 0)

    def test_prepare_splits_does_not_upsample_non_gold_records_sharing_gold_cluster(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            syn_p = Path(tmp) / "syn.jsonl"
            gold_p = Path(tmp) / "gold.jsonl"
            out_dir = Path(tmp) / "prepared"

            # One synthetic record near-duplicate of a Gold record (same cluster, different is_gold flag!)
            syn_shared = _valid_tutor_record("Clustered Raft consensus log invariant", extra_user_suffix=" (draft)")
            gold_shared = {"messages": _valid_tutor_record("Clustered Raft consensus log invariant")["messages"]}
            syn_other = _valid_tutor_record("Completely separate B+ tree split topic")

            syn_p.write_text(json.dumps(syn_shared) + "\n" + json.dumps(syn_other) + "\n", encoding="utf-8")
            gold_p.write_text(json.dumps(gold_shared) + "\n", encoding="utf-8")

            summary, valid_recs = validate_dataset.validate_dataset(
                [(syn_p, "train", False), (gold_p, "gold_0", True)],
                strict_provenance=True,
            )
            self.assertTrue(summary.passed)

            manifest = validate_dataset.prepare_splits(
                valid_recs,
                out_dir,
                valid_ratio=0.0,
                test_ratio=0.0,
                gold_weight=2,
                seed=42,
                expand_prefixes=False,
            )
            tr = manifest["splits"]["train"]
            # 1 Gold record (upsampled 2x -> 2) + 2 non-Gold records (1x each -> 2) = 4 total!
            self.assertEqual(tr["unique_gold_dialogues"], 1)
            self.assertEqual(tr["unique_gold_count"], 1)
            self.assertEqual(tr["upsampled_gold_count"], 2)
            self.assertEqual(tr["count"], 4)

    def test_turn_budget_per_turn_word_ceiling_spurious_visual_and_check_in_question(self) -> None:
        user_short_non_visual = (
            "Quick warm-up review please.\n\n"
            "<endymion_turn_context>\n"
            "### Pedagogical State\n"
            "phase: warmUpReview (Warm-Up Review)\n"
            "concept_id: cs-warmup-1\n"
            "hint_rung: 0\n"
            "explanations_since_last_check: 0\n"
            "consecutive_errors: 0\n\n"
            "### Turn Budget\n"
            "max_new_ideas: 1\n"
            "target_words: 40...120\n"
            "requires_visual_artifact: false\n"
            "requires_check_in_question: true\n"
            "tone_guidance: Micro-chunked.\n"
            "</endymion_turn_context>"
        )
        user_consolidate = (
            "Here is my recap.\n\n"
            "<endymion_turn_context>\n"
            "### Pedagogical State\n"
            "phase: consolidate (Consolidate)\n"
            "concept_id: cs-cons-1\n"
            "hint_rung: 0\n"
            "explanations_since_last_check: 0\n"
            "consecutive_errors: 0\n\n"
            "### Turn Budget\n"
            "max_new_ideas: 2\n"
            "target_words: 40...180\n"
            "requires_visual_artifact: false\n"
            "requires_check_in_question: false\n"
            "tone_guidance: Crisp recap.\n"
            "</endymion_turn_context>"
        )
        meta = {"license": "Apache-2.0", "source": "qwen35_selfplay"}

        # 1. Exceeds per-turn 120-word cap even though global max_words=220
        rec_over_budget = {
            "messages": [
                {"role": "user", "content": user_short_non_visual},
                {"role": "assistant", "content": " ".join(["word"] * 135) + "?"},
            ],
            "metadata": meta,
        }
        issues_over, *_ = validate_dataset.validate_record(
            validate_dataset.LoadedRecord("train", "mem", 1, rec_over_budget),
            max_words=220,
        )
        self.assertIn("word_ceiling_exceeded", {i.code for i in issues_over})

        # 2. Spurious emit_visual_artifact when requires_visual_artifact: false
        rec_spurious_vis = {
            "messages": [
                {"role": "user", "content": user_short_non_visual},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_spur",
                            "type": "function",
                            "function": {
                                "name": "emit_visual_artifact",
                                "arguments": {"kind": "trace_table", "title": "Unrequested", "body": "| a | b |"},
                            },
                        }
                    ],
                },
                {"role": "tool", "name": "emit_visual_artifact", "tool_call_id": "call_spur", "content": '{"rendered": true}'},
                {"role": "assistant", "content": "Quick recall: what happens on a TLB miss?"},
            ],
            "metadata": meta,
        }
        issues_spur, *_ = validate_dataset.validate_record(
            validate_dataset.LoadedRecord("train", "mem", 2, rec_spurious_vis),
            max_words=220,
            strict_tools=True,
        )
        self.assertIn("spurious_visual_artifact", {i.code for i in issues_spur})

        # 3. Missing check-in question when requires_check_in_question: true
        rec_no_q = {
            "messages": [
                {"role": "user", "content": user_short_non_visual},
                {"role": "assistant", "content": "A TLB caches recent virtual-to-physical page translations."},
            ],
            "metadata": meta,
        }
        issues_noq, *_ = validate_dataset.validate_record(
            validate_dataset.LoadedRecord("train", "mem", 3, rec_no_q),
            max_words=220,
        )
        self.assertIn("missing_check_in_question", {i.code for i in issues_noq})

        # 4. Clean short non-visual turn passes with zero tools
        rec_ok_short = {
            "messages": [
                {"role": "user", "content": user_short_non_visual},
                {"role": "assistant", "content": "Quick warm-up: when a virtual page misses in the TLB, what structure does the CPU consult next?"},
            ],
            "metadata": meta,
        }
        issues_ok, *_ = validate_dataset.validate_record(
            validate_dataset.LoadedRecord("train", "mem", 4, rec_ok_short),
            max_words=220,
        )
        self.assertEqual(issues_ok, [])

        # 5. Consolidate turn (requires_check_in_question: false) passes declaratively with no '?'
        rec_ok_cons = {
            "messages": [
                {"role": "user", "content": user_consolidate},
                {"role": "assistant", "content": "Great summary: you captured how TLB hits bypass RAM walks. Next review is scheduled in 3 days."},
            ],
            "metadata": meta,
        }
        issues_cons, *_ = validate_dataset.validate_record(
            validate_dataset.LoadedRecord("train", "mem", 5, rec_ok_cons),
            max_words=220,
        )
        self.assertEqual(issues_cons, [])

    def test_strict_tools_validates_argument_schemas_required_keys_additional_properties_and_enums(self) -> None:
        def _make_tool_rec(tool_name: str, args: Dict[str, Any]) -> Dict[str, Any]:
            return {
                "messages": [
                    {"role": "user", "content": "Check state."},
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": tool_name, "arguments": args},
                            }
                        ],
                    },
                    {"role": "tool", "name": tool_name, "tool_call_id": "call_1", "content": '{"ok": true}'},
                    {"role": "assistant", "content": "Checked and noted. Ready to continue?"},
                ],
                "metadata": {"license": "Apache-2.0", "source": "qwen35_selfplay"},
            }

        bad_cases = [
            # camelCase phase instead of snake_case LearningEventPhase
            ("record_learning_event", {"concept_id": "c1", "phase": "intuitionAndAnchor", "outcome": "correct"}),
            # missing required key
            ("record_learning_event", {"concept_id": "c1", "phase": "active_check"}),
            # disallowed extra key (additionalProperties: false)
            ("get_concept_state", {"concept_query": "wal", "extra_flag": True}),
            # out-of-range integer & bool-as-int
            ("record_learning_event", {"concept_id": "c1", "phase": "active_check", "outcome": "correct", "learner_confidence": 5}),
            ("record_learning_event", {"concept_id": "c1", "phase": "active_check", "outcome": "correct", "learner_confidence": True}),
            # invalid visual artifact enum
            ("emit_visual_artifact", {"kind": "flowchart", "title": "Bad", "body": "A -> B"}),
            # invalid language enum
            ("verify_code_snippet", {"language": "rust", "code": "fn main() {}"}),
            # invalid discrete preference value
            ("update_learner_preference", {"field": "cognitive_budget", "value": "ultra", "reason": "test"}),
        ]
        for t_name, t_args in bad_cases:
            rec = _make_tool_rec(t_name, t_args)
            issues, *_ = validate_dataset.validate_record(
                validate_dataset.LoadedRecord("train", "mem", 1, rec),
                strict_tools=True,
            )
            self.assertIn(
                "invalid_tool_arguments",
                {i.code for i in issues},
                f"Expected invalid_tool_arguments for {t_name}({t_args}), got {issues}",
            )

        good_cases = [
            ("read_learner_profile", {}),
            ("get_concept_state", {"concept_query": "raft_leader_election"}),
            ("record_learning_event", {"concept_id": "c1", "phase": "active_check", "outcome": "correct", "learner_confidence": 2}),
            ("emit_visual_artifact", {"kind": "comparison_table", "title": "Sync", "body": "| A | B |\n|---|---|\n| 1 | 2 |"}),
            ("verify_code_snippet", {"language": "python", "code": "print(1)", "expected_output": ""}),
            ("search_study_sources", {"query": "mixed_4_6", "top_k": 15}),
            ("update_learner_preference", {"field": "cognitive_budget", "value": "short", "reason": "learner is tired"}),
        ]
        for t_name, t_args in good_cases:
            rec = _make_tool_rec(t_name, t_args)
            issues, *_ = validate_dataset.validate_record(
                validate_dataset.LoadedRecord("train", "mem", 1, rec),
                strict_tools=True,
            )
            self.assertEqual(issues, [], f"Expected valid {t_name}({t_args}), got {issues}")

    def test_always_attach_offline_tools_and_max_seq_length_filtering_in_prepare_splits(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "no_tools_records.jsonl"
            out_dir = Path(tmp) / "prepared"

            records: List[Dict[str, Any]] = []
            for i in range(6):
                # Multi-turn records with ZERO tool_calls and NO top-level `tools` field.
                # Turn 2 contains a large fenced code block on i==0 so prefix 2 exceeds max_seq_length!
                long_code = "\n".join(f"x_{k} = {k} # padding token sequence line for topic {i}" for k in range(120)) if i == 0 else ""
                turn2_reply = (
                    f"Concrete trace for distinct concept {i}.\n```python\n{long_code}\n```\nWhat happens next?"
                    if long_code
                    else f"Nice work on distinct concept {i}. What edge case breaks this?"
                )
                records.append({
                    "messages": [
                        {"role": "system", "content": "You are Endymion."},
                        {"role": "user", "content": f"Quick check on unique topic alpha-{i}."},
                        {"role": "assistant", "content": f"Let's test unique topic alpha-{i}: what changes first?"},
                        {"role": "user", "content": f"My guess for alpha-{i} is the index shifts."},
                        {"role": "assistant", "content": turn2_reply},
                    ],
                    "metadata": {"license": "Apache-2.0", "source": "qwen35_selfplay"},
                })
            raw.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = validate_dataset.main([
                    "--input",
                    str(raw),
                    "--strict-provenance",
                    "--prepare-splits",
                    "--always-attach-offline-tools",
                    "--max-seq-length",
                    "1200",
                    "--valid-ratio",
                    "0.20",
                    "--test-ratio",
                    "0.15",
                    "--output-dir",
                    str(out_dir),
                    "--seed",
                    "42",
                    "--json",
                ])
            self.assertEqual(rc, 0)
            manifest = json.loads((out_dir / "dataset_manifest.json").read_text(encoding="utf-8"))
            self.assertTrue(manifest["always_attach_offline_tools"])
            self.assertEqual(manifest["max_seq_length"], 1200)
            self.assertGreaterEqual(manifest["dropped_over_max_seq_length"], 1)

            total_written = 0
            for split_name in ("train", "valid", "test"):
                for line in (out_dir / f"{split_name}.jsonl").read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    total_written += 1
                    obj = json.loads(line)
                    self.assertIn("tools", obj, f"{split_name} record missing offline tools on no-tool turn")
                    self.assertEqual(len(obj["tools"]), 7)
                    tool_names = {t["function"]["name"] for t in obj["tools"]}
                    self.assertNotIn("fetch_latest_docs", tool_names)
                    self.assertLessEqual(validate_dataset.measure_record_token_length(obj), 1200)
            self.assertGreater(total_written, 0)

            # Verify custom tokenizer hook in measure_record_token_length
            class FakeTokenizer:
                def apply_chat_template(self, messages: Any, **kwargs: Any) -> List[int]:
                    tool_bonus = 500 if kwargs.get("tools") else 0
                    return [0] * (len(messages) * 40 + tool_bonus)

            sample_with_tools = validate_dataset.strip_for_mlx_lm(
                records[1],
                always_attach_offline_tools=True,
            )
            self.assertEqual(
                validate_dataset.measure_record_token_length(sample_with_tools, FakeTokenizer()),
                5 * 40 + 500,
            )

    def test_max_seq_length_2560_preserves_aligned_prompt_fails_on_empty_split_and_buckets_with_tokenizer(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "aligned.jsonl"
            out_ok = Path(tmp) / "prepared_ok"
            out_empty = Path(tmp) / "prepared_empty"
            out_tok = Path(tmp) / "prepared_tok"

            distinct_pairs = [
                ("Explain TLB translation misses during page walks.", "When a virtual address misses the TLB, what memory table does the MMU consult first?"),
                ("Walk me through Raft leader election split votes.", "If two candidates request votes simultaneously in term 4, how do randomized timeouts break the tie?"),
                ("Quiz me on write-ahead logging crash recovery.", "Before modifying a dirty heap page on disk, which append-only record must reach fsync first?"),
                ("Check my intuition on TCP fast recovery windows.", "After three duplicate ACKs arrive, how does cwnd adjust compared to a full retransmission timeout?"),
                ("Review Bayes theorem with rare medical prevalence.", "Why can a 99% accurate screening test still produce mostly false positives at 0.1% prevalence?"),
                ("Test my grasp of competitive enzyme inhibition.", "When substrate concentration climbs far above Km, what happens to Vmax under reversible competition?"),
                ("Review ARC strong reference cycles in Swift closures.", "Why does capturing self strongly inside an owned closure keep its retain count above zero?"),
                ("Check my recall of entropy and microstate counts.", "Why does thermal energy flow from hot pans into cool countertops without violating energy conservation?"),
            ]
            records: List[Dict[str, Any]] = []
            for i, (u_text, a_text) in enumerate(distinct_pairs):
                profile = copy.deepcopy(generate_synthetic.LEARNER_PROFILES[i % len(generate_synthetic.LEARNER_PROFILES)])
                profile["anchor_domains"] = ["Cooking", "Music/Audio"]
                sys_prompt = generate_synthetic.compile_static_prefix(profile)
                budget = generate_synthetic.compute_turn_budget("warmUpReview", profile)
                thinking = generate_synthetic.compute_thinking_directive("warmUpReview", ceiling="workstation64GB")
                user_msg = generate_synthetic.compile_turn_suffix(
                    u_text,
                    phase="warmUpReview",
                    concept_id=f"cs-align-{i}",
                    budget=budget,
                    thinking=thinking,
                    due_reviews=[{"concept_id": f"due-{i}", "title": f"Aligned concept #{i}", "overdue_days": 2.0}],
                )
                records.append({
                    "messages": [
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": user_msg},
                        {"role": "assistant", "content": a_text},
                    ],
                    "tools": list(validate_dataset.OFFLINE_ENDYMION_TOOL_SCHEMAS),
                    "metadata": {"license": "Apache-2.0", "source": "qwen35_selfplay"},
                })
            raw.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

            # 1. Real aligned PromptCompiler + 7 offline tools records survive under max_seq_length=2560
            #    and emit a stderr warning when --tokenizer-path is omitted.
            out_buf = io.StringIO()
            err_buf = io.StringIO()
            with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
                rc_ok = validate_dataset.main([
                    "--input",
                    str(raw),
                    "--strict-provenance",
                    "--strict-tools",
                    "--prepare-splits",
                    "--always-attach-offline-tools",
                    "--max-seq-length",
                    "2560",
                    "--valid-ratio",
                    "0.20",
                    "--test-ratio",
                    "0.15",
                    "--output-dir",
                    str(out_ok),
                    "--seed",
                    "42",
                    "--json",
                ])
            self.assertEqual(rc_ok, 0, f"stderr: {err_buf.getvalue()}")
            self.assertIn("--tokenizer-path", err_buf.getvalue())
            manifest_ok = json.loads((out_ok / "dataset_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest_ok["dropped_over_max_seq_length"], 0)
            self.assertGreater(manifest_ok["splits"]["train"]["count"], 0)
            self.assertGreater(manifest_ok["splits"]["valid"]["count"], 0)
            self.assertGreater(manifest_ok["splits"]["test"]["count"], 0)
            recheck_aligned, _ = validate_dataset.validate_dataset(
                [
                    (out_ok / "train.jsonl", "train", False),
                    (out_ok / "valid.jsonl", "valid", False),
                    (out_ok / "test.jsonl", "test", False),
                ],
                strict_tools=True,
            )
            self.assertTrue(recheck_aligned.passed, f"Aligned split re-validation failed: {recheck_aligned.issues}")
            self.assertEqual(recheck_aligned.near_dup_leakage_pairs, 0)

            # 2. Fails non-zero when --max-seq-length drops all records to 0!
            out_empty_buf = io.StringIO()
            err_empty_buf = io.StringIO()
            with contextlib.redirect_stdout(out_empty_buf), contextlib.redirect_stderr(err_empty_buf):
                rc_empty = validate_dataset.main([
                    "--input",
                    str(raw),
                    "--strict-provenance",
                    "--prepare-splits",
                    "--max-seq-length",
                    "200",
                    "--output-dir",
                    str(out_empty),
                ])
            self.assertEqual(rc_empty, 1)
            self.assertIn("empty split", err_empty_buf.getvalue().lower())

            # 3. Verify loaded_tokenizer drives BOTH filtering AND length_bucket_records histograms!
            class FixedBucketTokenizer:
                def apply_chat_template(self, messages: Any, **kwargs: Any) -> List[int]:
                    # Return 700 tokens -> must land in "512-1024" bucket (not heuristic 1024-2048!)
                    return [0] * 700

            _, loaded_valid = validate_dataset.validate_dataset([(raw, "train", False)])
            manifest_tok = validate_dataset.prepare_splits(
                loaded_valid,
                out_tok,
                valid_ratio=0.0,
                test_ratio=0.0,
                max_seq_length=2560,
                tokenizer=FixedBucketTokenizer(),
            )
            self.assertEqual(manifest_tok["splits"]["train"]["length_buckets"]["512-1024"], len(loaded_valid))
            self.assertEqual(manifest_tok["splits"]["train"]["length_buckets"]["1024-2048"], 0)

    def test_revalidation_of_cumulative_tool_prefix_with_short_preamble_passes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "tool_preamble.jsonl"
            out_dir = Path(tmp) / "prepared"
            profile = dict(generate_synthetic.LEARNER_PROFILES[1], anchor_domains=["Cooking", "Music/Audio"])
            budget = generate_synthetic.compute_turn_budget("intuitionAndAnchor", profile)
            thinking = generate_synthetic.compute_thinking_directive("intuitionAndAnchor", ceiling="workstation64GB")
            user_msg = generate_synthetic.compile_turn_suffix(
                "Explain cache lines using cooking.",
                phase="intuitionAndAnchor",
                concept_id="cs-preamble-1",
                budget=budget,
                thinking=thinking,
            )
            rec = {
                "messages": [
                    {"role": "system", "content": generate_synthetic.compile_static_prefix(profile)},
                    {"role": "user", "content": user_msg},
                    {
                        "role": "assistant",
                        "content": "Let me inspect your concept state first.",
                        "tool_calls": [
                            {
                                "id": "call_state",
                                "type": "function",
                                "function": {"name": "get_concept_state", "arguments": {"concept_query": "cache lines"}},
                            }
                        ],
                    },
                    {"role": "tool", "name": "get_concept_state", "tool_call_id": "call_state", "content": '{"ok": true}'},
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_vis",
                                "type": "function",
                                "function": {
                                    "name": "emit_visual_artifact",
                                    "arguments": {"kind": "memory_layout", "title": "64B Line", "body": "| a (0..7) | b (8..15) |"},
                                },
                            }
                        ],
                    },
                    {"role": "tool", "name": "emit_visual_artifact", "tool_call_id": "call_vis", "content": '{"rendered": true}'},
                    {
                        "role": "assistant",
                        "content": "Think of a 64-byte cache line like one shared cutting board (unlike real wood, MESI keeps edits valid while slowing cores down). What happens if two counters sit side by side?",
                    },
                ],
                "tools": list(validate_dataset.OFFLINE_ENDYMION_TOOL_SCHEMAS),
                "metadata": {"license": "Apache-2.0", "source": "qwen35_selfplay"},
            }
            raw.write_text(json.dumps(rec) + "\n", encoding="utf-8")

            s_raw, valid_recs = validate_dataset.validate_dataset([(raw, "train", False)], strict_tools=True)
            self.assertTrue(s_raw.passed, f"Raw preamble record should pass: {s_raw.issues}")

            validate_dataset.prepare_splits(
                valid_recs,
                out_dir,
                valid_ratio=0.0,
                test_ratio=0.0,
                expand_prefixes=True,
                always_attach_offline_tools=True,
            )
            recheck, _ = validate_dataset.validate_dataset(
                [(out_dir / "train.jsonl", "train", False)],
                strict_tools=True,
            )
            self.assertTrue(recheck.passed, f"Re-validating prepared tool prefix with preamble failed: {recheck.issues}")

    def test_infer_turn_pedagogy_ignores_learner_prose_outside_endymion_turn_context_and_honors_high_mastery_cap(self) -> None:
        # Learner prose contains "phase: prepare" and "rung 2" BEFORE `<endymion_turn_context>`
        # while the real Turn Context is `formalizeAndName`, `hint_rung: 0`, and high-mastery `170...260`!
        user_msg = (
            "In phase: prepare on rung 2 of the protocol, I think I get alignment.\n\n"
            "<endymion_turn_context>\n"
            "### Pedagogical State\n"
            "phase: formalizeAndName (Formalize & Name)\n"
            "concept_id: cs-align-high\n"
            "hint_rung: 0\n"
            "explanations_since_last_check: 0\n"
            "consecutive_errors: 0\n\n"
            "### Turn Budget\n"
            "max_new_ideas: 3\n"
            "target_words: 170...260\n"
            "requires_visual_artifact: true\n"
            "requires_check_in_question: true\n"
            "tone_guidance: Crisp peer-level density.\n"
            "</endymion_turn_context>"
        )
        # 245 words + "the solution is" (would trigger BOTH word_ceiling_exceeded at 220 AND
        # hint_ladder_spoiler if learner prose "rung 2" leaked out of `<endymion_turn_context>`!)
        prose_245 = "Formally, the solution is to align each struct field to its natural boundary. " + " ".join(["invariant"] * 230) + " Ready?"
        rec_ok = {
            "messages": [
                {"role": "user", "content": user_msg},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{
                        "id": "v1",
                        "type": "function",
                        "function": {"name": "emit_visual_artifact", "arguments": {"kind": "memory_layout", "title": "Align", "body": "| 0..7 |"}},
                    }],
                },
                {"role": "tool", "name": "emit_visual_artifact", "tool_call_id": "v1", "content": '{"rendered": true}'},
                {"role": "assistant", "content": prose_245},
            ],
            "tools": list(validate_dataset.OFFLINE_ENDYMION_TOOL_SCHEMAS),
            "metadata": {"license": "Apache-2.0", "source": "qwen35_selfplay"},
        }
        issues_ok, *_ = validate_dataset.validate_record(
            validate_dataset.LoadedRecord("train", "mem", 1, rec_ok),
            max_words=220,
            strict_tools=True,
        )
        self.assertEqual(issues_ok, [], f"Expected high-mastery 245-word formalizeAndName to pass: {issues_ok}")

        # Exceeding the explicit 260 ceiling still fails!
        rec_over = copy.deepcopy(rec_ok)
        rec_over["messages"][-1]["content"] = " ".join(["invariant"] * 265) + "?"
        issues_over, *_ = validate_dataset.validate_record(
            validate_dataset.LoadedRecord("train", "mem", 2, rec_over),
            max_words=220,
            strict_tools=True,
        )
        self.assertIn("word_ceiling_exceeded", {i.code for i in issues_over})

    def test_offline_undeclared_tool_rejected_and_schema_defaults_present(self) -> None:
        # 1. Schema metadata checks (Minor #7)
        by_name = validate_dataset.ENDYMION_TOOL_SCHEMA_BY_NAME
        self.assertEqual(by_name["read_learner_profile"]["function"]["parameters"]["required"], [])
        self.assertEqual(by_name["search_study_sources"]["function"]["parameters"]["properties"]["top_k"]["default"], 5)
        self.assertIn(
            "snake_case",
            by_name["update_learner_preference"]["function"]["parameters"]["properties"]["value"]["description"],
        )

        # 2. Record declaring only the 7 offline tools calling `fetch_latest_docs` MUST fail `undeclared_tool_call`
        rec_online_leak = {
            "messages": [
                {"role": "user", "content": "Check latest Swift docs."},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{
                        "id": "call_web",
                        "type": "function",
                        "function": {
                            "name": "fetch_latest_docs",
                            "arguments": {"url_or_query": "https://swift.org", "tool_name": "swift", "tool_version": "6.5"},
                        },
                    }],
                },
                {"role": "tool", "name": "fetch_latest_docs", "tool_call_id": "call_web", "content": '{"ok": false}'},
                {"role": "assistant", "content": "Offline mode blocks online fetches. Want to check local notes?"},
            ],
            "tools": list(validate_dataset.OFFLINE_ENDYMION_TOOL_SCHEMAS),
            "metadata": {"license": "Apache-2.0", "source": "qwen35_selfplay"},
        }
        issues, *_ = validate_dataset.validate_record(
            validate_dataset.LoadedRecord("train", "mem", 1, rec_online_leak),
            strict_tools=True,
        )
        self.assertIn("undeclared_tool_call", {i.code for i in issues})

    def test_thinking_budget_validation_enforces_enabled_and_disabled_think_blocks(self) -> None:
        profile = dict(generate_synthetic.LEARNER_PROFILES[1], anchor_domains=["Cooking", "Music/Audio"])
        sys_prompt = generate_synthetic.compile_static_prefix(profile)
        meta = {"license": "Apache-2.0", "source": "qwen35_selfplay"}

        user_enabled_visual = generate_synthetic.compile_turn_suffix(
            "I think TLB misses always hit disk. Confidence: 3.",
            phase="repairMisconception",
            concept_id="cs-tlb-think",
            budget=generate_synthetic.compute_turn_budget("repairMisconception", profile, consecutive_errors=1),
            thinking=generate_synthetic.compute_thinking_directive("repairMisconception", ceiling="companion16GB"),
            consecutive_errors=1,
            last_confidence=3,
        )
        user_disabled = generate_synthetic.compile_turn_suffix(
            "Ready for warm-up review.",
            phase="warmUpReview",
            concept_id="cs-tlb-nothink",
            budget=generate_synthetic.compute_turn_budget("warmUpReview", profile),
            thinking=generate_synthetic.compute_thinking_directive("warmUpReview", ceiling="companion16GB"),
        )
        user_disabled_visual = generate_synthetic.compile_turn_suffix(
            "Build plain intuition for TLB caching.",
            phase="intuitionAndAnchor",
            concept_id="cs-tlb-vis-nothink",
            budget=generate_synthetic.compute_turn_budget("intuitionAndAnchor", profile),
            thinking=generate_synthetic.compute_thinking_directive("intuitionAndAnchor", ceiling="companion16GB"),
        )
        visual_tool_calls = [{
            "id": "call_vis_think",
            "type": "function",
            "function": {
                "name": "emit_visual_artifact",
                "arguments": {"kind": "comparison_table", "title": "TLB vs Fault", "body": "| Case | Disk? |\n|---|---|\n| TLB miss | No |"},
            },
        }]
        visual_tool_pair_empty = [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": copy.deepcopy(visual_tool_calls),
            },
            {
                "role": "tool",
                "name": "emit_visual_artifact",
                "tool_call_id": "call_vis_think",
                "content": '{"ok": true, "rendered": true}',
            },
        ]
        visual_tool_pair_with_think = [
            {
                "role": "assistant",
                "content": "<think>\nEmit a compact comparison_table visual ('TLB vs Fault') to ground this repairMisconception turn.\n</think>",
                "tool_calls": copy.deepcopy(visual_tool_calls),
            },
            {
                "role": "tool",
                "name": "emit_visual_artifact",
                "tool_call_id": "call_vis_think",
                "content": '{"ok": true, "rendered": true}',
            },
        ]

        # 1. enabled: true + missing <think> on prose (and empty tool turn) -> missing_think_block_when_enabled
        rec_missing = {
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_enabled_visual},
                *visual_tool_pair_with_think,
                {"role": "assistant", "content": "A TLB miss walks the page table in RAM rather than disk. What triggers disk I/O?"},
            ],
            "tools": list(validate_dataset.OFFLINE_ENDYMION_TOOL_SCHEMAS),
            "metadata": meta,
        }
        issues_missing, *_ = validate_dataset.validate_record(
            validate_dataset.LoadedRecord("train", "mem", 1, rec_missing),
            strict_provenance=True,
            strict_tools=True,
        )
        self.assertIn("missing_think_block_when_enabled", {i.code for i in issues_missing})

        # 1b. enabled: true + `content: ""` on `tool_calls` turn (even with valid `<think>` on final prose!)
        #     MUST fail `missing_think_block_when_enabled` on the tool turn!
        rec_empty_tool_when_enabled = {
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_enabled_visual},
                *visual_tool_pair_empty,
                {
                    "role": "assistant",
                    "content": (
                        "<think>\nContrast TLB miss RAM walk against major page fault disk I/O.\n</think>\n"
                        "A TLB miss walks the page table in RAM rather than disk. What triggers disk I/O?"
                    ),
                },
            ],
            "tools": list(validate_dataset.OFFLINE_ENDYMION_TOOL_SCHEMAS),
            "metadata": meta,
        }
        issues_empty_tool, *_ = validate_dataset.validate_record(
            validate_dataset.LoadedRecord("train", "mem", 11, rec_empty_tool_when_enabled),
            strict_provenance=True,
            strict_tools=True,
        )
        self.assertEqual(
            [(i.code, i.turn_index) for i in issues_empty_tool],
            [("missing_think_block_when_enabled", 2)],
            f"Expected enabled:true empty tool_calls turn to fail on turn 2: {issues_empty_tool}",
        )

        # 2. enabled: true + empty or malformed `<think>` variants -> missing_think_block_when_enabled
        malformed_think_replies = (
            "<think>   </think>\nA TLB miss walks RAM, not disk. What triggers disk I/O?",
            "</think><think>x</think>\nA TLB miss walks RAM, not disk. What triggers disk I/O?",
            "<think>a<think>b</think>\nA TLB miss walks RAM, not disk. What triggers disk I/O?",
            "<THINK>x</THINK>\nA TLB miss walks RAM, not disk. What triggers disk I/O?",
            "Prose <think>x</think>\nA TLB miss walks RAM, not disk. What triggers disk I/O?",
        )
        for offset, bad_reply in enumerate(malformed_think_replies, start=2):
            self.assertFalse(
                validate_dataset.has_closed_nonempty_think_block(bad_reply),
                f"Malformed think block must be rejected: {bad_reply!r}",
            )
            rec_bad_think = copy.deepcopy(rec_missing)
            rec_bad_think["messages"][-1]["content"] = bad_reply
            issues_bad_think, *_ = validate_dataset.validate_record(
                validate_dataset.LoadedRecord("train", "mem", offset, rec_bad_think),
                strict_provenance=True,
                strict_tools=True,
            )
            self.assertIn(
                "missing_think_block_when_enabled",
                {i.code for i in issues_bad_think},
                f"Expected missing_think_block_when_enabled for {bad_reply!r}, got {issues_bad_think}",
            )

        # 3. enabled: true + tool_calls WITH closed non-empty <think>...</think> (zero visible prose)
        #    + final prose WITH closed non-empty <think>...</think> -> PASS raw AND cumulative prefix target!
        rec_enabled_ok = copy.deepcopy(rec_missing)
        rec_enabled_ok["messages"][-1]["content"] = (
            "<think>\nContrast TLB miss RAM walk against major page fault disk I/O.\n</think>\n"
            "A TLB miss walks the page table in RAM rather than disk. What triggers disk I/O?"
        )
        issues_en_ok, turns_en_ok, dual_en_ok, *_ = validate_dataset.validate_record(
            validate_dataset.LoadedRecord("train", "mem", 3, rec_enabled_ok),
            strict_provenance=True,
            strict_tools=True,
        )
        self.assertEqual(issues_en_ok, [], f"Valid enabled:true turn with think on tool_calls + prose should pass: {issues_en_ok}")
        self.assertEqual(turns_en_ok, 1, "Tool-call turn with <think> only must NOT increment assistant_turns_checked")
        self.assertEqual(dual_en_ok, 1)

        # Cumulative prefix ending at the enabled:true `<think>` tool_calls turn passes ONLY with allow_prefix_tool_targets=True
        tool_prefix_rec = {
            "messages": copy.deepcopy(rec_enabled_ok["messages"][:3]),
            "tools": list(validate_dataset.OFFLINE_ENDYMION_TOOL_SCHEMAS),
            "metadata": meta,
        }
        prefix_ok_issues, prefix_turns, *_ = validate_dataset.validate_record(
            validate_dataset.LoadedRecord("train", "mem", 31, tool_prefix_rec),
            strict_provenance=True,
            strict_tools=True,
            allow_prefix_tool_targets=True,
        )
        self.assertEqual(prefix_ok_issues, [], f"Tool-call <think> prefix target must pass cleanly: {prefix_ok_issues}")
        self.assertEqual(prefix_turns, 0, "Tool-call <think> prefix target must not trigger prose checks")

        prefix_dangling_issues, *_ = validate_dataset.validate_record(
            validate_dataset.LoadedRecord("train", "mem", 32, tool_prefix_rec),
            strict_provenance=True,
            strict_tools=True,
            allow_prefix_tool_targets=False,
        )
        self.assertIn("dangling_tool_call", {i.code for i in prefix_dangling_issues})

        # 4. enabled: false + <think>...</think> on prose OR on tool_calls -> unexpected_think_block_when_disabled
        rec_unexpected = {
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_disabled},
                {"role": "assistant", "content": "<think>Should not think here.</think>\nQuick recall: what does the TLB cache?"},
            ],
            "tools": list(validate_dataset.OFFLINE_ENDYMION_TOOL_SCHEMAS),
            "metadata": meta,
        }
        issues_unexp, *_ = validate_dataset.validate_record(
            validate_dataset.LoadedRecord("train", "mem", 4, rec_unexpected),
            strict_provenance=True,
            strict_tools=True,
        )
        self.assertIn("unexpected_think_block_when_disabled", {i.code for i in issues_unexp})

        rec_unexpected_tool_think = {
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_disabled_visual},
                *visual_tool_pair_with_think,
                {"role": "assistant", "content": "Think of a TLB like a small desk cheat-sheet. What happens on a miss?"},
            ],
            "tools": list(validate_dataset.OFFLINE_ENDYMION_TOOL_SCHEMAS),
            "metadata": meta,
        }
        issues_unexp_tool, *_ = validate_dataset.validate_record(
            validate_dataset.LoadedRecord("train", "mem", 41, rec_unexpected_tool_think),
            strict_provenance=True,
            strict_tools=True,
        )
        self.assertEqual(
            [(i.code, i.turn_index) for i in issues_unexp_tool],
            [("unexpected_think_block_when_disabled", 2)],
            f"Expected enabled:false tool_calls with <think> to fail on turn 2: {issues_unexp_tool}",
        )

        # 5. enabled: false + clean tool_calls (`content: ""`) & clean prose without <think> -> PASS
        rec_dis_ok = copy.deepcopy(rec_unexpected)
        rec_dis_ok["messages"][-1]["content"] = "Quick recall: what does the TLB cache?"
        issues_dis_ok, *_ = validate_dataset.validate_record(
            validate_dataset.LoadedRecord("train", "mem", 5, rec_dis_ok),
            strict_provenance=True,
            strict_tools=True,
        )
        self.assertEqual(issues_dis_ok, [])

        rec_dis_visual_ok = copy.deepcopy(rec_unexpected_tool_think)
        rec_dis_visual_ok["messages"][2]["content"] = ""
        issues_dis_vis_ok, *_ = validate_dataset.validate_record(
            validate_dataset.LoadedRecord("train", "mem", 51, rec_dis_visual_ok),
            strict_provenance=True,
            strict_tools=True,
        )
        self.assertEqual(issues_dis_vis_ok, [], f"enabled:false tool_calls with content:'' must pass: {issues_dis_vis_ok}")

        # 6. Legacy/Gold & anti-forgetting direct Q&A records without `### Thinking Budget` pass cleanly,
        #    and `strip_for_mlx_lm(..., always_attach_offline_tools=True)` omits `tools` on anti-forgetting records.
        anti_forgetting_rec = {
            "messages": [
                {"role": "system", "content": generate_synthetic.ANTI_FORGETTING_SYSTEM_PROMPT},
                {"role": "user", "content": "What is 2^10 mod 7? State the final integer."},
                {"role": "assistant", "content": "Since 2^3 = 8 = 1 (mod 7), 2^10 = (2^3)^3 * 2 = 2 (mod 7). Final answer: 2."},
            ],
            "metadata": {
                "license": "Apache-2.0",
                "source": "qwen35_selfplay",
                "slice": "anti_forgetting",
                "disable_tools": True,
            },
        }
        issues_af, *_ = validate_dataset.validate_record(
            validate_dataset.LoadedRecord("train", "mem", 6, anti_forgetting_rec),
            strict_provenance=True,
            strict_tools=True,
        )
        self.assertEqual(issues_af, [], f"Anti-forgetting direct Q&A record must pass strict validation: {issues_af}")

        stripped_af = validate_dataset.strip_for_mlx_lm(anti_forgetting_rec, always_attach_offline_tools=True)
        self.assertNotIn("tools", stripped_af, "Anti-forgetting record must keep zero tools even with always_attach_offline_tools=True")
        self.assertNotIn("metadata", stripped_af)

        # Even if `tools` were pre-attached on a record with `metadata.disable_tools: True`, `strip_for_mlx_lm` strips them!
        preattached_disabled = copy.deepcopy(anti_forgetting_rec)
        preattached_disabled["tools"] = list(validate_dataset.OFFLINE_ENDYMION_TOOL_SCHEMAS)
        stripped_preattached = validate_dataset.strip_for_mlx_lm(preattached_disabled, always_attach_offline_tools=True)
        self.assertNotIn("tools", stripped_preattached, "disable_tools=True must strip pre-attached tools")

        # Also verify multi-turn anti-forgetting prefixes preserve zero tools through `prepare_splits`
        # alongside tutoring records that keep 7 offline tools, AND pass CLI `--data-dir --strict-tools` re-validation!
        with tempfile.TemporaryDirectory() as tmp:
            mixed_dir = Path(tmp) / "prepared_mixed"
            af_multi = copy.deepcopy(anti_forgetting_rec)
            af_multi["messages"].extend([
                {"role": "user", "content": "What about 2^11 mod 7?"},
                {"role": "assistant", "content": "Multiply 2 by 2 mod 7. Final answer: 4."},
            ])
            loaded_mixed = [
                validate_dataset.LoadedRecord("train", "mem", 1, rec_enabled_ok),
                validate_dataset.LoadedRecord("train", "mem", 2, af_multi),
            ]
            validate_dataset.prepare_splits(
                loaded_mixed,
                mixed_dir,
                valid_ratio=0.0,
                test_ratio=0.0,
                expand_prefixes=True,
                always_attach_offline_tools=True,
                max_seq_length=2560,
            )
            written = [
                json.loads(line)
                for line in (mixed_dir / "train.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            af_written = [w for w in written if w["messages"][0]["content"] == generate_synthetic.ANTI_FORGETTING_SYSTEM_PROMPT]
            tutor_written = [w for w in written if w["messages"][0]["content"] == sys_prompt]
            self.assertEqual(len(af_written), 2)
            self.assertTrue(all("tools" not in w and "metadata" not in w for w in af_written))
            self.assertTrue(all(len(w.get("tools") or []) == 7 and "metadata" not in w for w in tutor_written))
            with contextlib.redirect_stdout(io.StringIO()):
                rc_mixed = validate_dataset.main(["--data-dir", str(mixed_dir), "--strict-tools"])
            self.assertEqual(rc_mixed, 0, "Mixed tutoring + anti-forgetting prepared splits must pass --data-dir --strict-tools")

        legacy_gold_no_budget = {
            "messages": [
                {"role": "user", "content": "Explain TLB misses briefly."},
                *visual_tool_pair_empty,
                {"role": "assistant", "content": "A TLB miss walks the page table in RAM. Ready to trace one?"},
            ],
        }
        issues_gold, *_ = validate_dataset.validate_record(
            validate_dataset.LoadedRecord("gold_0", "mem", 7, legacy_gold_no_budget, is_gold=True),
            strict_provenance=True,
            strict_tools=True,
        )
        self.assertEqual(issues_gold, [])


class TestGenerateSynthetic(unittest.TestCase):
    """Test Apache 2.0 synthetic generator --dry-run, SSRF/provenance guards, XML tool parsing & multi-round recovery."""

    def test_dry_run_covers_all_8_cs_pillars_general_domains_and_8_tools(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                str(TRAINING_DIR / "generate_synthetic.py"),
                "--dry-run",
                "--json",
                "--count",
                "135",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"stderr: {proc.stderr}")
        payload = json.loads(proc.stdout)

        self.assertTrue(payload["dry_run"])
        self.assertEqual(payload["license"], "Apache-2.0")
        self.assertTrue(payload["prompt_contracts_valid"])
        self.assertEqual(payload["tool_schema_count"], 8)
        self.assertEqual(set(payload["tool_names"]), set(validate_dataset.CANONICAL_ENDYMION_TOOLS))

        plan = payload["plan"]
        self.assertEqual(plan["total_scenarios"], 135)
        self.assertEqual(len(plan["cs_pillars"]), 8)
        self.assertEqual(len(plan["general_domains"]), 6)
        self.assertEqual(len(plan["tool_and_freshness_archetypes"]), 6)
        self.assertIn("post_cutoff_abstention_offline", plan["tool_and_freshness_archetypes"])
        self.assertIn("code_verifier_recovery", plan["tool_and_freshness_archetypes"])

    def test_ssrf_and_closed_api_endpoint_and_redirect_guards(self) -> None:
        bad_urls = (
            "file:///etc/passwd",
            "ftp://127.0.0.1/v1",
            "https://api.openai.com/v1",
            "https://myorg.openai.azure.com/v1",
            "https://bedrock-runtime.us-west-2.amazonaws.com/v1",
            "https://us-central1-aiplatform.googleapis.com/v1",
        )
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertNotEqual(generate_synthetic.main(["--dry-run", "--generator-model", "gpt-4o"]), 0)
            self.assertNotEqual(generate_synthetic.main(["--dry-run", "--judge-model", "claude-3-7-sonnet"]), 0)
            for bad_url in bad_urls:
                self.assertNotEqual(
                    generate_synthetic.main(["--dry-run", "--base-url", bad_url, "--allow-lan-endpoint"]),
                    0,
                    f"Expected URL '{bad_url}' to be rejected",
                )
            # Public IP, cloud IMDS 169.254.169.254, and unspecified 0.0.0.0 / :: rejected even under --allow-lan-endpoint
            for blocked_lan_url in (
                "http://8.8.8.8:8080/v1",
                "http://example.com:8080/v1",
                "http://169.254.169.254/v1",
                "http://0.0.0.0:8080/v1",
                "http://[::]:8080/v1",
                "http://[::ffff:169.254.169.254]/v1",
            ):
                self.assertNotEqual(
                    generate_synthetic.main(["--dry-run", "--base-url", blocked_lan_url, "--allow-lan-endpoint"]),
                    0,
                    f"Expected '{blocked_lan_url}' to be rejected under --allow-lan-endpoint",
                )

        # Scoped IPv6 link-local (macOS `.local` mDNS resolution) parses cleanly
        self.assertTrue(generate_synthetic._is_private_or_loopback_ip("fe80::1%en0"))
        self.assertFalse(generate_synthetic._is_private_or_loopback_ip("169.254.169.254"))
        self.assertFalse(generate_synthetic._is_private_or_loopback_ip("0.0.0.0"))

        # Private RFC1918 LAN IP succeeds with --allow-lan-endpoint
        with contextlib.redirect_stdout(io.StringIO()):
            rc_lan = generate_synthetic.main([
                "--dry-run",
                "--base-url",
                "http://192.168.1.42:8080/v1",
                "--allow-lan-endpoint",
                "--count",
                "6",
            ])
        self.assertEqual(rc_lan, 0)

        # HTTP 302 redirect MUST be refused by LocalOpenAICompatClient
        class RedirectHandler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                self.send_response(302)
                self.send_header("Location", "https://api.openai.com/v1/chat/completions")
                self.end_headers()

            def log_message(self, format: str, *args: Any) -> None:
                return

        class LocalRedirectServer(HTTPServer):
            def server_bind(self) -> None:
                # Skip HTTPServer's reverse-DNS socket.getfqdn() lookup which can stall 30s on macOS.
                super(HTTPServer, self).server_bind()
                host, port = self.server_address[:2]
                self.server_name = str(host)
                self.server_port = int(port)

        server = LocalRedirectServer(("127.0.0.1", 0), RedirectHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            port = server.server_address[1]
            client = generate_synthetic.LocalOpenAICompatClient(f"http://127.0.0.1:{port}/v1", timeout_seconds=5.0)
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                client.chat(model="qwen35", messages=[{"role": "user", "content": "hi"}])
            self.assertEqual(ctx.exception.code, 302)
            self.assertIn("redirect", str(ctx.exception).lower())
        finally:
            server.shutdown()
            server.server_close()

    def test_qwen35_tool_call_xml_parser_handles_json_and_xml_formats(self) -> None:
        raw_json_tag = (
            'Checking profile now.\n'
            '<tool_call>\n{"name": "read_learner_profile", "arguments": {}}\n</tool_call>'
        )
        cleaned1, calls1 = generate_synthetic.parse_qwen35_tool_calls(raw_json_tag)
        self.assertEqual(cleaned1, "Checking profile now.")
        self.assertEqual(len(calls1), 1)
        self.assertEqual(calls1[0]["function"]["name"], "read_learner_profile")
        self.assertEqual(calls1[0]["function"]["arguments"], {})

        raw_xml_tag = (
            '<tool_call>\n'
            '<function=verify_code_snippet>\n'
            '<parameter=language>python</parameter>\n'
            '<parameter=code>print(2 + 2)</parameter>\n'
            '<parameter=expected_output>4</parameter>\n'
            '</function>\n'
            '</tool_call>'
        )
        cleaned2, calls2 = generate_synthetic.parse_qwen35_tool_calls(raw_xml_tag)
        self.assertEqual(cleaned2, "")
        self.assertEqual(len(calls2), 1)
        self.assertEqual(calls2[0]["function"]["name"], "verify_code_snippet")
        self.assertEqual(calls2[0]["function"]["arguments"]["language"], "python")
        self.assertEqual(calls2[0]["function"]["arguments"]["code"], "print(2 + 2)")

    def test_multi_round_code_verifier_recovery_roleplay_and_tools_attachment(self) -> None:
        scenario = generate_synthetic.build_scenario_plan(total_count=10, seed=42)[0]
        scenario.target_turns = 4
        test_case = self

        class MockRecoveryClient:
            def __init__(self) -> None:
                self.tutor_calls = 0
                self.learner_calls = 0

            def chat(
                self,
                *,
                model: str,
                messages: List[Dict[str, Any]],
                temperature: float = 0.7,
                max_tokens: int = 768,
                tools: Any = None,
            ) -> Dict[str, Any]:
                if model == generate_synthetic.DEFAULT_JUDGE_MODEL:
                    return {
                        "role": "assistant",
                        "content": json.dumps({
                            "technical_accuracy": 5,
                            "cognitive_load_discipline": 5,
                            "dual_coding_quality": 5,
                            "hint_ladder_fidelity": 5,
                            "analogy_and_boundary_quality": 4,
                            "tool_and_grounding_hygiene": 5,
                            "pass": True,
                            "fatal_flaws": [],
                        }),
                    }
                sys_prompt = messages[0].get("content", "")
                if "realistic human learner" in sys_prompt:
                    self.learner_calls += 1
                    if self.learner_calls == 1:
                        return {"role": "assistant", "content": "Teach me amortized dynamic array resizing."}
                    return {"role": "assistant", "content": "So doubling copies n elements only once every n pushes? Confidence: 2."}

                self.tutor_calls += 1
                # Round 1: intentionally buggy Python snippet -> real Seatbelt sandbox returns succeeded=false
                if self.tutor_calls == 1:
                    test_case.assertIsNotNone(tools)
                    return {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_try1",
                                "type": "function",
                                "function": {
                                    "name": "verify_code_snippet",
                                    "arguments": {
                                        "language": "python",
                                        "code": "print(undefined_var)",
                                        "expected_output": "7",
                                    },
                                },
                            }
                        ],
                    }
                # Round 2: tutor sees real sandbox error, fixes code & emits visual artifact!
                if self.tutor_calls == 2:
                    test_case.assertIsNotNone(tools)
                    last_tool = messages[-1]
                    test_case.assertEqual(last_tool["role"], "tool")
                    test_case.assertEqual(last_tool["tool_call_id"], "call_try1")
                    test_case.assertFalse(json.loads(last_tool["content"])["succeeded"])
                    return {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_try2",
                                "type": "function",
                                "function": {
                                    "name": "verify_code_snippet",
                                    "arguments": {
                                        "language": "python",
                                        "code": "cap = 1\ncopies = 0\nfor n in range(1, 9):\n    if n > cap:\n        copies += cap\n        cap *= 2\nprint(copies)",
                                        "expected_output": "7",
                                    },
                                },
                            },
                            {
                                "id": "call_vis",
                                "type": "function",
                                "function": {
                                    "name": "emit_visual_artifact",
                                    "arguments": {
                                        "kind": "trace_table",
                                        "title": "Doubling copies",
                                        "body": "| n | cap | copies |\n|---|---|---|\n| 1 | 1 | 0 |\n| 2 | 2 | 1 |",
                                    },
                                },
                            },
                        ],
                    }
                if self.tutor_calls == 3:
                    return {
                        "role": "assistant",
                        "content": "Doubling spreads occasional copy bursts across many cheap appends (7 total copies for 8 pushes). Why does growing by +10 instead hurt?",
                    }
                return {
                    "role": "assistant",
                    "content": "Exactly right — doubling gives O(1) amortized append cost. What is the potential function value right after a resize?",
                }

        record = generate_synthetic.run_roleplay_dialogue(
            scenario,
            MockRecoveryClient(),
            generator_model=generate_synthetic.DEFAULT_GENERATOR_MODEL,
            judge_model=generate_synthetic.DEFAULT_JUDGE_MODEL,
            verify_code=True,
        )
        self.assertIsNotNone(record)
        assert record is not None
        self.assertEqual(record["metadata"]["license"], "Apache-2.0")
        self.assertIn("tools", record)
        self.assertEqual(len(record["tools"]), 7)
        self.assertNotIn("fetch_latest_docs", {t["function"]["name"] for t in record["tools"]})
        self.assertIn("## Core Tutoring Contract", record["messages"][0]["content"])
        self.assertIn("## Stable Learner Profile", record["messages"][0]["content"])
        self.assertIn("Effective Past Analogies:", record["messages"][0]["content"])
        self.assertNotIn("[Drafting Discipline", record["messages"][0]["content"])
        self.assertIn("<endymion_turn_context>", record["messages"][1]["content"])
        self.assertIn("### Thinking Budget", record["messages"][1]["content"])

        tool_msgs = [m for m in record["messages"] if m.get("role") == "tool" and m.get("name") == "verify_code_snippet"]
        self.assertEqual(len(tool_msgs), 2)
        self.assertEqual(tool_msgs[0]["tool_call_id"], "call_try1")
        self.assertFalse(json.loads(tool_msgs[0]["content"])["succeeded"])
        self.assertEqual(tool_msgs[1]["tool_call_id"], "call_try2")
        self.assertTrue(json.loads(tool_msgs[1]["content"])["succeeded"])
        self.assertEqual(json.loads(tool_msgs[1]["content"])["stdout"].strip(), "7")

    def test_prompt_compiler_and_cognitive_load_budgeter_parity_across_all_10_phases(self) -> None:
        profile = {
            "anchor_domains": ["Cooking", "Music/Audio"],
            "abstraction_direction": "bottomUp",
            "pacing_mode": "socratic",
            "depth_target": "engineeringImplementation",
            "cognitive_budget": "shortTired",
            "effective_analogies": ["Cache lines: shared cutting board"],
        }
        prefix = generate_synthetic.compile_static_prefix(profile)
        self.assertIn("## Core Tutoring Contract", prefix)
        self.assertIn("## Concrete-Representational-Abstract (CRA) Progression", prefix)
        self.assertIn("## Tool Usage Rules", prefix)
        self.assertIn("## Stable Learner Profile", prefix)
        self.assertIn("- Anchor Domains: Cooking, Music/Audio", prefix)
        self.assertIn("- Cognitive Budget: shortTired", prefix)
        self.assertIn("- Effective Past Analogies: Cache lines: shared cutting board", prefix)
        self.assertNotIn("fetch_latest_docs", prefix)

        # Tool list in compile_static_prefix must be sorted alphabetically (matching PromptCompiler.swift)
        expected_sorted_tools = "\n".join(
            f"- `{name}`"
            for name in sorted(t["function"]["name"] for t in validate_dataset.OFFLINE_ENDYMION_TOOL_SCHEMAS)
        )
        self.assertIn(expected_sorted_tools, prefix)

        expected_visual = {"intuitionAndAnchor", "concreteTrace", "repairMisconception", "formalizeAndName"}
        self.assertEqual(len(generate_synthetic.PEDAGOGICAL_PHASES), 10)
        for phase, meta in generate_synthetic.PEDAGOGICAL_PHASES.items():
            self.assertEqual(meta["requires_visual_artifact"], phase in expected_visual, phase)
            self.assertEqual(meta["requires_check_in_question"], phase != "consolidate", phase)

            rung = 2 if phase == "hintLadder" else 0
            budget = generate_synthetic.compute_turn_budget(phase, profile, hint_rung=rung)
            thinking = generate_synthetic.compute_thinking_directive(phase, hint_rung=rung, ceiling="workstation64GB")
            suffix = generate_synthetic.compile_turn_suffix(
                "Learner turn text.",
                phase=phase,
                concept_id="concept-1",
                budget=budget,
                thinking=thinking,
                hint_rung=rung,
                explanations_since_last_check=2 if phase == "activeCheck" else 0,
                consecutive_errors=1 if phase in ("hintLadder", "repairMisconception") else 0,
                last_confidence=3 if phase == "repairMisconception" else None,
                due_reviews=[{"concept_id": "due-1", "title": "TLB", "overdue_days": 2.0}] if phase == "warmUpReview" else None,
                unresolved_misconceptions=[{
                    "concept_id": "concept-1",
                    "false_belief": "TLB miss hits disk",
                    "corrective_contrast": "TLB miss walks page table in RAM",
                    "confidence_at_error": 3,
                }] if phase == "repairMisconception" else None,
            )
            self.assertIn("<endymion_turn_context>", suffix)
            self.assertIn("</endymion_turn_context>", suffix)
            self.assertIn(f"phase: {phase} ({meta['display_name']})", suffix)
            self.assertIn("explanations_since_last_check:", suffix)
            self.assertIn("consecutive_errors:", suffix)
            self.assertIn("### Turn Budget", suffix)
            self.assertIn("### Thinking Budget", suffix)
            if phase == "warmUpReview":
                self.assertIn("### Due FSRS Reviews", suffix)
                self.assertIn("enabled: false", suffix)
                self.assertIn("directive: /no_think", suffix)
            if phase == "repairMisconception":
                self.assertIn("### Unresolved Misconceptions", suffix)
                self.assertIn("last_confidence: 3/3", suffix)
                self.assertIn("enabled: true", suffix)
            if phase == "consolidate":
                self.assertIn("requires_check_in_question: false", suffix)
                self.assertIn("directive: /no_think", suffix)

        # Verify all 4 Hint Ladder rungs emit exact guidance + prohibitions
        for rung in (1, 2, 3, 4):
            budget = generate_synthetic.compute_turn_budget("hintLadder", profile, hint_rung=rung, consecutive_errors=1)
            thinking = generate_synthetic.compute_thinking_directive("hintLadder", hint_rung=rung, ceiling="workstation64GB")
            suffix = generate_synthetic.compile_turn_suffix(
                "Still stuck.",
                phase="hintLadder",
                concept_id="c-hint",
                budget=budget,
                thinking=thinking,
                hint_rung=rung,
                consecutive_errors=1,
            )
            self.assertIn("### Active Hint Ladder Constraints", suffix)
            self.assertIn("prohibitions:", suffix)
            expected_reveal = "true" if rung == 4 else "false"
            self.assertIn(f"allows_final_solution_reveal: {expected_reveal}", suffix)
            self.assertIn(f"requires_follow_up_transfer_check: {expected_reveal}", suffix)
            if rung == 1:
                self.assertIn("directive: /no_think", suffix)

        # Verify CognitiveLoadBudgeter exact word ceilings
        bal_profile = {**profile, "cognitive_budget": "balanced"}
        deep_profile = {**profile, "cognitive_budget": "deepFocus"}
        self.assertEqual(generate_synthetic.compute_turn_budget("intuitionAndAnchor", profile)["max_words"], 120)
        self.assertEqual(generate_synthetic.compute_turn_budget("repairMisconception", deep_profile)["max_words"], 120)
        self.assertEqual(generate_synthetic.compute_turn_budget("hintLadder", deep_profile, hint_rung=2)["max_words"], 120)
        self.assertEqual(generate_synthetic.compute_turn_budget("intuitionAndAnchor", bal_profile)["max_words"], 180)
        self.assertEqual(generate_synthetic.compute_turn_budget("intuitionAndAnchor", deep_profile)["max_words"], 220)
        self.assertEqual(generate_synthetic.compute_turn_budget("transferChallenge", deep_profile, concept_mastery=0.9)["max_words"], 260)
        self.assertLessEqual(generate_synthetic.compute_turn_budget("warmUpReview", deep_profile)["min_words"], 40)

    def test_dry_run_140_diversifies_all_10_phases_budgets_and_non_cs_anchors(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                str(TRAINING_DIR / "generate_synthetic.py"),
                "--dry-run",
                "--count",
                "140",
                "--json",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"stderr: {proc.stderr}")
        payload = json.loads(proc.stdout)
        self.assertEqual(payload["offline_tool_schema_count"], 7)
        self.assertNotIn("fetch_latest_docs", payload["offline_tool_names"])

        plan = payload["plan"]
        self.assertEqual(plan["total_scenarios"], 140)
        self.assertEqual(set(plan["starting_phases"].keys()), set(generate_synthetic.PEDAGOGICAL_PHASES.keys()))
        self.assertEqual(set(plan["hint_rungs"].keys()), {"1", "2", "3", "4"})
        self.assertEqual(set(plan["cognitive_budgets"].keys()), {"shortTired", "balanced", "deepFocus"})
        self.assertIn("Cooking", plan["anchor_domains"])
        self.assertIn("Music/Audio", plan["anchor_domains"])
        self.assertIn("Swift/iOS", plan["anchor_domains"])
        self.assertGreaterEqual(plan["visual_vs_non_visual"]["non_visual"], 50)
        self.assertGreaterEqual(plan["visual_vs_non_visual"]["visual"], 55)
        self.assertTrue(all(int(t) <= 4 for t in plan["target_turns_distribution"].keys()))

    def test_judge_prevalidation_rejects_excessive_tool_rounds_and_spurious_visuals(self) -> None:
        scenario = generate_synthetic.ScenarioSpec(
            scenario_id="test-nonvis-1",
            slice_name="deep_cs",
            pillar_or_domain="os_and_virtual_memory",
            topic="TLB misses",
            anchor_domains=["Cooking", "Music/Audio"],
            learner_profile=dict(generate_synthetic.LEARNER_PROFILES[0], anchor_domains=["Cooking", "Music/Audio"]),
            target_turns=2,
            scenario_directive="Warm up without visual.",
            starting_phase="warmUpReview",
        )

        class NeverCalledJudgeClient:
            def chat(self, **kwargs: Any) -> Dict[str, Any]:
                raise AssertionError("Judge should NOT be called when deterministic pre-validation fails")

        sys_msg = {"role": "system", "content": generate_synthetic._build_tutor_system_prompt(scenario)}
        user_msg = {
            "role": "user",
            "content": generate_synthetic._build_runtime_turn_state(scenario, 0, 1, user_message="Ready for warm-up.")[0],
        }

        # 1. >2 consecutive tool rounds without prose -> rejected as excessive_tool_rounds
        spam_msgs: List[Dict[str, Any]] = [sys_msg, user_msg]
        for k in range(3):
            spam_msgs.append({
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": f"c{k}", "type": "function", "function": {"name": "get_concept_state", "arguments": {"concept_query": "tlb"}}}],
            })
            spam_msgs.append({"role": "tool", "name": "get_concept_state", "tool_call_id": f"c{k}", "content": '{"ok": true}'})
        spam_msgs.append({"role": "assistant", "content": "What happens when a TLB lookup misses?"})
        stats1: Dict[str, int] = {}
        res1 = generate_synthetic.judge_and_finalize_dialogue(
            scenario,
            spam_msgs,
            NeverCalledJudgeClient(),
            generator_model=generate_synthetic.DEFAULT_GENERATOR_MODEL,
            judge_model=generate_synthetic.DEFAULT_JUDGE_MODEL,
            rejection_stats=stats1,
        )
        self.assertIsNone(res1)
        self.assertEqual(stats1.get("excessive_tool_rounds"), 1)

        # 2. Spurious emit_visual_artifact on warmUpReview (requires_visual_artifact: false) -> rejected pre-judge
        spurious_msgs = [
            sys_msg,
            user_msg,
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": "cv1",
                    "type": "function",
                    "function": {"name": "emit_visual_artifact", "arguments": {"kind": "mermaid", "title": "T", "body": "A-->B"}},
                }],
            },
            {"role": "tool", "name": "emit_visual_artifact", "tool_call_id": "cv1", "content": '{"rendered": true}'},
            {"role": "assistant", "content": "Quick check: what does a TLB miss trigger next?"},
        ]
        stats2: Dict[str, int] = {}
        res2 = generate_synthetic.judge_and_finalize_dialogue(
            scenario,
            spurious_msgs,
            NeverCalledJudgeClient(),
            generator_model=generate_synthetic.DEFAULT_GENERATOR_MODEL,
            judge_model=generate_synthetic.DEFAULT_JUDGE_MODEL,
            rejection_stats=stats2,
        )
        self.assertIsNone(res2)
        self.assertEqual(stats2.get("validation:spurious_visual_artifact"), 1)

        # 3. Code-verified scenario permits 3 consecutive tool rounds (fail -> fix -> visual -> prose),
        #    while `run_roleplay_dialogue` threads `rejection_stats` on single-pass failures.
        code_scenario = generate_synthetic.ScenarioSpec(
            scenario_id="test-code-3rounds",
            slice_name="deep_cs",
            pillar_or_domain="concurrency_and_memory_models",
            topic="C struct alignment",
            anchor_domains=["Cooking", "Music/Audio"],
            learner_profile=dict(generate_synthetic.LEARNER_PROFILES[1], anchor_domains=["Cooking", "Music/Audio"]),
            target_turns=2,
            scenario_directive="Trace and verify C struct.",
            requires_code_verification=True,
            starting_phase="concreteTrace",
        )
        self.assertEqual(generate_synthetic._max_tool_rounds_for_scenario(code_scenario), 3)
        self.assertEqual(generate_synthetic._max_tool_rounds_for_scenario(scenario), 2)

        class EmptyDraftClient:
            def chat(self, **kwargs: Any) -> Dict[str, Any]:
                return {"role": "assistant", "content": ""}

        single_pass_stats: Dict[str, int] = {}
        empty_res = generate_synthetic.run_roleplay_dialogue(
            scenario,
            EmptyDraftClient(),
            generator_model=generate_synthetic.DEFAULT_GENERATOR_MODEL,
            judge_model=generate_synthetic.DEFAULT_JUDGE_MODEL,
            rejection_stats=single_pass_stats,
        )
        self.assertIsNone(empty_res)
        self.assertEqual(single_pass_stats.get("draft_empty"), 1)

    def test_offline_tool_executor_blocks_fetch_latest_docs_and_tool_freshness_topics_and_prompts(self) -> None:
        scenarios = generate_synthetic.build_scenario_plan(total_count=140, seed=42)
        tool_scenarios = [s for s in scenarios if s.slice_name == "tool_and_freshness"]
        self.assertGreaterEqual(len(tool_scenarios), 6)
        for s in tool_scenarios:
            # Concrete human study topics (never raw underscored archetype slugs)
            self.assertNotIn("_", s.topic)
            self.assertNotEqual(s.topic.lower(), s.pillar_or_domain.replace("_", " ").lower())
            opening = generate_synthetic._learner_opening_prompt(s)
            if s.pillar_or_domain == "hint_ladder_hypercorrection":
                self.assertIn("3/3", opening)
                self.assertNotIn("2/3", opening)
                self.assertIn("mutex", opening.lower())
            if s.pillar_or_domain == "post_cutoff_abstention_offline":
                self.assertIn("offline", opening.lower())

        # `_execute_local_tool_call` must reject `fetch_latest_docs` in Offline Mode
        tool_resp = generate_synthetic._execute_local_tool_call(
            {
                "id": "call_online",
                "type": "function",
                "function": {
                    "name": "fetch_latest_docs",
                    "arguments": {"url_or_query": "https://swift.org", "tool_name": "swift", "tool_version": "6.5"},
                },
            },
            call_id="call_online",
            scenario=tool_scenarios[0],
            verify_code=False,
        )
        payload = json.loads(tool_resp["content"])
        self.assertFalse(payload["ok"])
        self.assertTrue(payload["retryable"])
        self.assertIn("disabled in Offline Mode", payload["error"])

    def test_direct_mlx_client_restores_prefilled_think_tag_and_tightener_strips_think(self) -> None:
        # 1. DirectMLXLMClient.chat restores prefilled `<think>\n` when template ends with `<think>`
        fake_mlx_lm = types.ModuleType("mlx_lm")
        fake_sample_utils = types.ModuleType("mlx_lm.sample_utils")
        fake_sample_utils.make_sampler = lambda temp=0.7: f"sampler({temp})"  # type: ignore[attr-defined]
        fake_mlx_lm.generate = lambda mdl, tok, prompt, max_tokens, sampler: "truncated private reasoning with no closing tag"  # type: ignore[attr-defined]

        class FakePrefillTokenizer:
            def apply_chat_template(self, messages: Any, **kwargs: Any) -> str:
                return "<|im_start|>assistant\n<think>\n" if kwargs.get("enable_thinking") else "<|im_start|>assistant\n"

        client = generate_synthetic.DirectMLXLMClient()
        with mock.patch.dict(sys.modules, {"mlx_lm": fake_mlx_lm, "mlx_lm.sample_utils": fake_sample_utils}):
            with mock.patch.object(client, "_get_model", return_value=(object(), FakePrefillTokenizer())):
                msg = client.chat(
                    model="mock-qwen35",
                    messages=[{"role": "user", "content": "Hi"}],
                    enable_thinking=True,
                )
        self.assertTrue(msg["content"].startswith("<think>\n"))
        self.assertNotIn("</think>", msg["content"])

        # 2. Truncated `<think>` on an `enabled: true` turn retries WITH `enable_thinking=True` (never
        #    flipping thinking off!), tightener strips `<think>` before tightening, and final output keeps `<think>`.
        scenario = generate_synthetic.ScenarioSpec(
            scenario_id="test-think-retry",
            slice_name="deep_cs",
            pillar_or_domain="os_and_virtual_memory",
            topic="Page table walk",
            anchor_domains=["Cooking", "Music/Audio"],
            learner_profile=dict(generate_synthetic.LEARNER_PROFILES[0], anchor_domains=["Cooking", "Music/Audio"]),
            target_turns=2,
            scenario_directive="Diagnose prior knowledge.",
            starting_phase="diagnosePrior",
        )

        class ThinkRetryAndTightenClient:
            supports_thinking_toggle = True

            def __init__(self) -> None:
                self.tutor_attempts = 0
                self.retry_kept_thinking_enabled = False
                self.retry_saw_concise_nudge = False
                self.tightener_inputs: List[str] = []

            def chat(
                self,
                *,
                model: str,
                messages: List[Dict[str, Any]],
                temperature: float = 0.7,
                max_tokens: int = 768,
                tools: Any = None,
                enable_thinking: bool = False,
            ) -> Dict[str, Any]:
                sys_text = messages[0].get("content", "")
                if "realistic human learner" in sys_text:
                    return {"role": "assistant", "content": "I vaguely remember page tables map addresses."}
                if "Tighten the following Endymion tutor reply" in sys_text:
                    self.tightener_inputs.append(messages[1]["content"])
                    return {"role": "assistant", "content": "Think of a recipe index pointing to shelves. What step happens after a TLB miss?"}
                self.tutor_attempts += 1
                if self.tutor_attempts == 1:
                    return {"role": "assistant", "content": "<think>\nUnclosed reasoning truncated at max_tokens"}
                self.retry_kept_thinking_enabled = bool(enable_thinking)
                self.retry_saw_concise_nudge = "CRITICAL RETRY" in sys_text
                # Return a reply WITH closed `<think>` AND >120 visible prose words to trigger tightening!
                long_prose = " ".join(["explanation"] * 130) + "?"
                return {"role": "assistant", "content": f"<think>SECRET_PRIVATE_THOUGHT</think>\n{long_prose}"}

        mock_client = ThinkRetryAndTightenClient()
        drafted = generate_synthetic.draft_roleplay_dialogue(
            scenario,
            mock_client,
            generator_model=generate_synthetic.DEFAULT_GENERATOR_MODEL,
            verify_code=False,
        )
        self.assertIsNotNone(drafted)
        assert drafted is not None
        self.assertTrue(mock_client.retry_kept_thinking_enabled)
        self.assertTrue(mock_client.retry_saw_concise_nudge)
        self.assertEqual(len(mock_client.tightener_inputs), 1)
        self.assertNotIn("SECRET_PRIVATE_THOUGHT", mock_client.tightener_inputs[0])
        self.assertNotIn("<think>", mock_client.tightener_inputs[0])
        self.assertTrue(validate_dataset.has_closed_nonempty_think_block(drafted[-1]["content"]))

        # 3. If retry STILL omits a closed `<think>...</think>` on an `enabled: true` turn, reject cleanly!
        class AlwaysNoThinkClient:
            supports_thinking_toggle = True

            def chat(self, *, model: str, messages: List[Dict[str, Any]], **kwargs: Any) -> Dict[str, Any]:
                if "realistic human learner" in messages[0].get("content", ""):
                    return {"role": "assistant", "content": "I vaguely remember page tables map addresses."}
                return {"role": "assistant", "content": "Direct reply without any think block. What happens after a TLB miss?"}

        miss_stats: Dict[str, int] = {}
        rejected_no_think = generate_synthetic.draft_roleplay_dialogue(
            scenario,
            AlwaysNoThinkClient(),
            generator_model=generate_synthetic.DEFAULT_GENERATOR_MODEL,
            verify_code=False,
            rejection_stats=miss_stats,
        )
        self.assertIsNone(rejected_no_think)
        self.assertEqual(miss_stats.get("missing_think_block_when_enabled"), 1)

        # 4. Empty visible prose after closed `</think>` triggers retry on `enabled: true` turns;
        #    recovers when retry adds visible prose, and rejects as `empty_visible_prose` if still think-only!
        class ThinkOnlyThenRecoverClient:
            supports_thinking_toggle = True

            def __init__(self, *, recover: bool) -> None:
                self.recover = recover
                self.tutor_attempts = 0
                self.learner_seen: List[str] = []

            def chat(self, *, model: str, messages: List[Dict[str, Any]], **kwargs: Any) -> Dict[str, Any]:
                if "realistic human learner" in messages[0].get("content", ""):
                    self.learner_seen.append(messages[-1]["content"])
                    return {"role": "assistant", "content": "I vaguely remember page tables map addresses."}
                self.tutor_attempts += 1
                if self.tutor_attempts == 1 or not self.recover:
                    return {"role": "assistant", "content": "<think>\nOnly private reasoning, zero visible reply.\n</think>\n   "}
                return {
                    "role": "assistant",
                    "content": "<think>\nProbe TLB vs page-table walk concisely.\n</think>\nWhat does the MMU check right after a TLB miss?",
                }

        recover_client = ThinkOnlyThenRecoverClient(recover=True)
        recovered_draft = generate_synthetic.draft_roleplay_dialogue(
            scenario,
            recover_client,
            generator_model=generate_synthetic.DEFAULT_GENERATOR_MODEL,
            verify_code=False,
        )
        self.assertIsNotNone(recovered_draft)
        self.assertEqual(recover_client.tutor_attempts, 2)
        assert recovered_draft is not None
        self.assertTrue(validate_dataset.has_closed_nonempty_think_block(recovered_draft[-1]["content"]))
        self.assertTrue(bool(validate_dataset.strip_thinking_blocks(recovered_draft[-1]["content"])))

        empty_prose_stats: Dict[str, int] = {}
        always_think_only = ThinkOnlyThenRecoverClient(recover=False)
        rejected_think_only = generate_synthetic.draft_roleplay_dialogue(
            scenario,
            always_think_only,
            generator_model=generate_synthetic.DEFAULT_GENERATOR_MODEL,
            verify_code=False,
            rejection_stats=empty_prose_stats,
        )
        self.assertIsNone(rejected_think_only)
        self.assertEqual(always_think_only.tutor_attempts, 2)
        self.assertEqual(empty_prose_stats.get("empty_visible_prose"), 1)

    def test_concise_simulated_learner_prompt_max_tokens_and_draft_thinking_policy(self) -> None:
        self.assertEqual(generate_synthetic.SIMULATED_LEARNER_MAX_TOKENS, 75)
        self.assertIn("1–2 short, natural sentences (<= 35 words)", generate_synthetic.SIMULATED_LEARNER_PROMPT_TEMPLATE)

        class RecordingClient:
            supports_thinking_toggle = True

            def __init__(self) -> None:
                self.learner_calls: List[Dict[str, Any]] = []
                self.tutor_calls: List[Dict[str, Any]] = []

            def chat(
                self,
                *,
                model: str,
                messages: List[Dict[str, Any]],
                temperature: float = 0.7,
                max_tokens: int = 768,
                tools: Any = None,
                enable_thinking: bool = False,
            ) -> Dict[str, Any]:
                sys_text = messages[0].get("content", "")
                if "realistic human learner" in sys_text:
                    self.learner_calls.append({"max_tokens": max_tokens, "enable_thinking": enable_thinking, "system": sys_text})
                    return {"role": "assistant", "content": "I think TLB misses always read from disk. Confidence: 3."}
                self.tutor_calls.append({"max_tokens": max_tokens, "enable_thinking": enable_thinking, "system": sys_text, "tools": tools})
                if tools and "requires_visual_artifact: true" in messages[-1].get("content", ""):
                    return {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [{
                            "id": "call_v1",
                            "type": "function",
                            "function": {
                                "name": "emit_visual_artifact",
                                "arguments": {
                                    "kind": "comparison_table",
                                    "title": "TLB Miss vs Page Fault",
                                    "body": "| Event | Hits Disk? |\n|---|---|\n| TLB miss | No (RAM walk) |\n| Major fault | Yes |",
                                },
                            },
                        }],
                    }
                prose = (
                    "A TLB miss walks the page table in RAM; only a major page fault reads disk. "
                    "Think of checking the kitchen index before walking to the pantry (hardware is far faster). "
                    "What happens if the page table entry is present?"
                )
                if enable_thinking:
                    prose = f"<think>\nContrast TLB RAM walk against disk page fault concisely.\n</think>\n{prose}"
                return {"role": "assistant", "content": prose}

        # 1. Non-thinking phase (`warmUpReview`) disables thinking in drafting and caps learner at 75 tokens.
        warmup_scenario = generate_synthetic.ScenarioSpec(
            scenario_id="test-warmup-concise",
            slice_name="deep_cs",
            pillar_or_domain="os_and_virtual_memory",
            topic="TLB misses",
            anchor_domains=["Cooking", "Music/Audio"],
            learner_profile=dict(generate_synthetic.LEARNER_PROFILES[1], anchor_domains=["Cooking", "Music/Audio"]),
            target_turns=2,
            scenario_directive="Warm-up review.",
            starting_phase="warmUpReview",
        )
        warmup_client = RecordingClient()
        warmup_draft = generate_synthetic.draft_roleplay_dialogue(
            warmup_scenario,
            warmup_client,
            generator_model=generate_synthetic.DEFAULT_GENERATOR_MODEL,
            verify_code=False,
        )
        self.assertIsNotNone(warmup_draft)
        self.assertEqual(len(warmup_client.learner_calls), 1)
        self.assertEqual(warmup_client.learner_calls[0]["max_tokens"], 75)
        self.assertFalse(warmup_client.learner_calls[0]["enable_thinking"])
        self.assertIn("<= 35 words", warmup_client.learner_calls[0]["system"])
        self.assertEqual(len(warmup_client.tutor_calls), 1)
        self.assertFalse(warmup_client.tutor_calls[0]["enable_thinking"])
        self.assertIn("Do NOT emit `<think>` blocks", warmup_client.tutor_calls[0]["system"])

        # 2. Phases with `Thinking Budget: enabled: true` (`diagnosePrior`, `repairMisconception`) enable
        #    concise drafting `<think>` (<= 40 words) so drafting never contradicts `<endymion_turn_context>`.
        diag_scenario = generate_synthetic.ScenarioSpec(
            scenario_id="test-diag-aligned",
            slice_name="deep_cs",
            pillar_or_domain="os_and_virtual_memory",
            topic="TLB misses",
            anchor_domains=["Cooking", "Music/Audio"],
            learner_profile=dict(generate_synthetic.LEARNER_PROFILES[1], anchor_domains=["Cooking", "Music/Audio"]),
            target_turns=2,
            scenario_directive="Diagnose prior knowledge.",
            starting_phase="diagnosePrior",
        )
        diag_client = RecordingClient()
        diag_draft = generate_synthetic.draft_roleplay_dialogue(
            diag_scenario,
            diag_client,
            generator_model=generate_synthetic.DEFAULT_GENERATOR_MODEL,
            verify_code=False,
        )
        self.assertIsNotNone(diag_draft)
        self.assertTrue(diag_client.tutor_calls[0]["enable_thinking"])
        self.assertIn("REQUIRED: emit a concise, closed `<think>...</think>` block", diag_client.tutor_calls[0]["system"])
        self.assertIn(f"<= {generate_synthetic.TARGET_DRAFT_THINK_WORDS} words", diag_client.tutor_calls[0]["system"])

        repair_scenario = generate_synthetic.ScenarioSpec(
            scenario_id="test-repair-think",
            slice_name="deep_cs",
            pillar_or_domain="os_and_virtual_memory",
            topic="TLB misses",
            anchor_domains=["Cooking", "Music/Audio"],
            learner_profile=dict(generate_synthetic.LEARNER_PROFILES[1], anchor_domains=["Cooking", "Music/Audio"]),
            target_turns=2,
            scenario_directive="Repair misconception.",
            starting_phase="repairMisconception",
            consecutive_errors=1,
            last_confidence=3,
            unresolved_misconceptions=generate_synthetic._build_misconceptions_for_scenario(
                "test-repair-think", "TLB misses", "os_and_virtual_memory"
            ),
        )
        repair_client = RecordingClient()
        repair_draft = generate_synthetic.draft_roleplay_dialogue(
            repair_scenario,
            repair_client,
            generator_model=generate_synthetic.DEFAULT_GENERATOR_MODEL,
            verify_code=False,
        )
        self.assertIsNotNone(repair_draft)
        self.assertTrue(repair_client.tutor_calls[0]["enable_thinking"])
        self.assertIn(f"<= {generate_synthetic.TARGET_DRAFT_THINK_WORDS} words", repair_client.tutor_calls[0]["system"])
        self.assertIn("4–7 compact lines, <= 70 words", repair_client.tutor_calls[0]["system"])

        # 3. Verify `companion16GB` ceiling covers ~60–75% of the 140-scenario plan.
        plan_140 = generate_synthetic.build_scenario_plan(total_count=140, seed=42)
        companion_count = sum(
            1 for s in plan_140 if generate_synthetic._thinking_ceiling_for_scenario(s) == "companion16GB"
        )
        self.assertGreaterEqual(companion_count, 80)
        self.assertLessEqual(companion_count, 105)

    def test_tool_call_turn_preserves_compact_think_when_enabled_and_clears_when_disabled(self) -> None:
        repair_scenario = generate_synthetic.ScenarioSpec(
            scenario_id="test-think-cleanup",
            slice_name="deep_cs",
            pillar_or_domain="concurrency_and_memory_models",
            topic="CPU cache false sharing",
            anchor_domains=["Cooking", "Music/Audio"],
            learner_profile=dict(generate_synthetic.LEARNER_PROFILES[1], anchor_domains=["Cooking", "Music/Audio"]),
            target_turns=2,
            scenario_directive="Repair false sharing misconception.",
            starting_phase="repairMisconception",
            consecutive_errors=1,
            last_confidence=3,
            unresolved_misconceptions=generate_synthetic._build_misconceptions_for_scenario(
                "test-think-cleanup", "CPU cache false sharing", "concurrency_and_memory_models"
            ),
        )
        intuition_scenario = generate_synthetic.ScenarioSpec(
            scenario_id="test-think-disabled-tool",
            slice_name="deep_cs",
            pillar_or_domain="concurrency_and_memory_models",
            topic="CPU cache false sharing",
            anchor_domains=["Cooking", "Music/Audio"],
            learner_profile=dict(generate_synthetic.LEARNER_PROFILES[1], anchor_domains=["Cooking", "Music/Audio"]),
            target_turns=2,
            scenario_directive="Build plain intuition for false sharing.",
            starting_phase="intuitionAndAnchor",
        )
        bloated_tool_think = "<think>\n" + " ".join(["deliberating"] * 180) + "\n</think>\nLet me draw a visual first."
        bloated_prose_think = (
            "<think>\n"
            "Contrast false sharing with a data race using a shared kitchen counter analogy. "
            + " ".join(["padding"] * 130)
            + ".\n</think>\n"
            "False sharing does not corrupt values; MESI keeps both counters valid while bouncing the 64-byte cache line between cores. "
            "It is like two chefs grabbing one shared cutting board (unlike real wood, hardware never scrambles ingredients—only throughput drops). "
            "How would padding each counter to 64 bytes change coherence traffic?"
        )

        class BloatedThinkClient:
            supports_thinking_toggle = True

            def __init__(self, *, tool_content: str = bloated_tool_think, prose_content: str = bloated_prose_think) -> None:
                self.tutor_step = 0
                self.tool_content = tool_content
                self.prose_content = prose_content
                self.tutor_systems: List[str] = []

            def chat(
                self,
                *,
                model: str,
                messages: List[Dict[str, Any]],
                temperature: float = 0.7,
                max_tokens: int = 768,
                tools: Any = None,
                enable_thinking: bool = False,
            ) -> Dict[str, Any]:
                if "realistic human learner" in messages[0].get("content", ""):
                    return {"role": "assistant", "content": "False sharing corrupts both variables like a data race. Confidence: 3."}
                self.tutor_systems.append(messages[0].get("content", ""))
                self.tutor_step += 1
                if self.tutor_step == 1:
                    return {
                        "role": "assistant",
                        "content": self.tool_content,
                        "tool_calls": [{
                            "id": "call_vis_bloated",
                            "type": "function",
                            "function": {
                                "name": "emit_visual_artifact",
                                "arguments": {
                                    "kind": "comparison_table",
                                    "title": "False Sharing vs Data Race",
                                    "body": "| Issue | Corrupts Data? | Cause |\n|---|---|---|\n| False sharing | No | Same 64B line |\n| Data race | Yes | Same address |",
                                },
                            },
                        }],
                    }
                return {"role": "assistant", "content": self.prose_content}

        # 1. `enabled: true` + bloated tool-call `<think>` + stray visible prose:
        #    compacts `<think>` to <= 20 words, strips all visible prose outside `</think>`,
        #    and passes raw `validate_record` AND post-prep `--data-dir --strict-tools`!
        enabled_client = BloatedThinkClient()
        drafted = generate_synthetic.draft_roleplay_dialogue(
            repair_scenario,
            enabled_client,
            generator_model=generate_synthetic.DEFAULT_GENERATOR_MODEL,
            verify_code=False,
        )
        self.assertIsNotNone(drafted)
        assert drafted is not None
        self.assertIn("before your reply or tool call", enabled_client.tutor_systems[0])
        self.assertIn("keep zero visible prose alongside tool calls", enabled_client.tutor_systems[0])

        tool_turn = next(m for m in drafted if m.get("role") == "assistant" and m.get("tool_calls"))
        self.assertTrue(
            validate_dataset.has_closed_nonempty_think_block(tool_turn["content"]),
            f"enabled:true tool_calls turn MUST preserve a closed non-empty <think> block: {tool_turn['content']!r}",
        )
        self.assertEqual(
            validate_dataset.strip_thinking_blocks(tool_turn["content"]),
            "",
            f"enabled:true tool_calls turn MUST have zero visible prose outside </think>: {tool_turn['content']!r}",
        )
        self.assertNotIn("Let me draw a visual first", tool_turn["content"])
        tool_think_inner = tool_turn["content"].split("</think>", 1)[0].replace("<think>", "").strip()
        self.assertLessEqual(len(tool_think_inner.split()), 20)

        final_turn = drafted[-1]
        self.assertEqual(final_turn["role"], "assistant")
        self.assertIn("MESI keeps both counters valid", final_turn["content"])
        self.assertTrue(validate_dataset.has_closed_nonempty_think_block(final_turn["content"]))
        think_part = final_turn["content"].split("</think>", 1)[0].replace("<think>", "").strip()
        self.assertLessEqual(
            len(think_part.split()),
            generate_synthetic.MAX_SAVED_THINK_WORDS,
            f"Expected bloated <think> to be compacted <= {generate_synthetic.MAX_SAVED_THINK_WORDS} words: {think_part}",
        )

        # Raw validate_record + post-prep `--data-dir --strict-tools` + Qwen 3.5 tokenizer `id=198` (`<think>\n`) check!
        enabled_record = {
            "messages": drafted,
            "tools": list(validate_dataset.OFFLINE_ENDYMION_TOOL_SCHEMAS),
            "metadata": {"license": "Apache-2.0", "source": "qwen35_selfplay"},
        }
        raw_issues, *_ = validate_dataset.validate_record(
            validate_dataset.LoadedRecord("train", "mem", 1, enabled_record),
            strict_provenance=True,
            strict_tools=True,
        )
        self.assertEqual(raw_issues, [], f"Drafted enabled:true tool+prose record failed raw validate_record: {raw_issues}")

        with tempfile.TemporaryDirectory() as tmp:
            prep_dir = Path(tmp) / "prepared_tool_think"
            validate_dataset.prepare_splits(
                [validate_dataset.LoadedRecord("train", "mem", 1, enabled_record)],
                prep_dir,
                valid_ratio=0.0,
                test_ratio=0.0,
                expand_prefixes=True,
                always_attach_offline_tools=True,
                max_seq_length=2560,
            )
            with contextlib.redirect_stdout(io.StringIO()):
                rc_prep = validate_dataset.main(["--data-dir", str(prep_dir), "--strict-tools"])
            self.assertEqual(rc_prep, 0, "Prepared enabled:true tool_calls + prose prefixes must pass --data-dir --strict-tools")

            # Verify exact Qwen 3.5 chat template `<think>\n` (`id=198`, NOT `\n\n` `id=271`) when local tokenizer exists!
            hf_hub = Path.home() / ".cache" / "huggingface" / "hub"
            qwen_snaps = sorted(hf_hub.glob("models--mlx-community--Qwen3.5-9B-*/snapshots/*"))
            if qwen_snaps:
                with contextlib.redirect_stderr(io.StringIO()):
                    tok, _ = validate_dataset.load_tokenizer_optional(qwen_snaps[-1])
                if tok is not None:
                    prepared_lines = [
                        json.loads(line)
                        for line in (prep_dir / "train.jsonl").read_text(encoding="utf-8").splitlines()
                        if line.strip()
                    ]
                    tool_prefix = next(p for p in prepared_lines if p["messages"][-1].get("tool_calls"))
                    rendered = tok.apply_chat_template(
                        tool_prefix["messages"],
                        tools=tool_prefix["tools"],
                        tokenize=False,
                        add_generation_prompt=False,
                    )
                    asst_tail = rendered[rendered.rindex("<|im_start|>assistant") :]
                    self.assertIn("<|im_start|>assistant\n<think>\n", asst_tail)
                    self.assertIn("\n</think>\n\n<tool_call>", asst_tail)
                    tail_ids = tok.encode(asst_tail, add_special_tokens=False)
                    think_tok_id = tok.encode("<think>", add_special_tokens=False)[0]
                    think_pos = tail_ids.index(think_tok_id)
                    self.assertEqual(
                        tail_ids[think_pos + 1],
                        198,
                        f"Expected exact BPE id=198 ('\\n') after <think> on tool_calls turn, got {tail_ids[think_pos:think_pos + 4]}",
                    )

        # 2. `enabled: true` when generator emits `content: ""` on `tool_calls`:
        #    synthesizes a crisp factual <= 18-word `<think>...</think>` grounded in the tool call!
        synth_draft = generate_synthetic.draft_roleplay_dialogue(
            repair_scenario,
            BloatedThinkClient(tool_content=""),
            generator_model=generate_synthetic.DEFAULT_GENERATOR_MODEL,
            verify_code=False,
        )
        self.assertIsNotNone(synth_draft)
        assert synth_draft is not None
        synth_tool_turn = next(m for m in synth_draft if m.get("role") == "assistant" and m.get("tool_calls"))
        self.assertTrue(validate_dataset.has_closed_nonempty_think_block(synth_tool_turn["content"]))
        self.assertEqual(validate_dataset.strip_thinking_blocks(synth_tool_turn["content"]), "")
        synth_inner = synth_tool_turn["content"].split("</think>", 1)[0].replace("<think>", "").strip()
        self.assertLessEqual(len(synth_inner.split()), 18)
        self.assertIn("comparison_table", synth_inner)
        self.assertIn("repairMisconception", synth_inner)

        # 3. `enabled: false` (`intuitionAndAnchor` under companion16GB) STILL saves `content: ""` on `tool_calls`!
        disabled_prose = (
            "False sharing does not corrupt values; MESI bounces the 64-byte line between cores. "
            "Think of two chefs sharing one cutting board (unlike wood, data stays valid). "
            "How would 64-byte padding change coherence traffic?"
        )
        disabled_draft = generate_synthetic.draft_roleplay_dialogue(
            intuition_scenario,
            BloatedThinkClient(tool_content=bloated_tool_think, prose_content=disabled_prose),
            generator_model=generate_synthetic.DEFAULT_GENERATOR_MODEL,
            verify_code=False,
        )
        self.assertIsNotNone(disabled_draft)
        assert disabled_draft is not None
        disabled_tool_turn = next(m for m in disabled_draft if m.get("role") == "assistant" and m.get("tool_calls"))
        self.assertEqual(
            disabled_tool_turn["content"],
            "",
            "enabled:false tool_calls assistant turn MUST still save content=''",
        )

        # 4. Direct `_build_tool_call_think_block` unit checks across tool types & adversarial titles.
        for tool_calls_sample, expected_substr in (
            (
                [{"type": "function", "function": {"name": "emit_visual_artifact", "arguments": {"kind": "mermaid", "title": "TLB Walk", "body": "A-->B"}}}],
                "mermaid",
            ),
            (
                [{"type": "function", "function": {"name": "emit_visual_artifact", "arguments": {"kind": "trace_table", "title": "Very Long Title </think> With Many Extra Words That Exceed Any Short Budget", "body": "|a|b|"}}}],
                "trace_table",
            ),
            (
                [{"type": "function", "function": {"name": "verify_code_snippet", "arguments": {"language": "c", "code": "int main(){return 0;}"}}}],
                "verify_code_snippet (c)",
            ),
            (
                [{"type": "function", "function": {"name": "search_study_sources", "arguments": {"query": "mixed_4_6"}}}],
                "Search indexed local study sources",
            ),
            (
                [{"type": "function", "function": {"name": "get_concept_state", "arguments": {"concept_query": "raft"}}}],
                "get_concept_state",
            ),
        ):
            built = generate_synthetic._build_tool_call_think_block("", tool_calls_sample, phase_id="concreteTrace")
            self.assertTrue(validate_dataset.has_closed_nonempty_think_block(built), built)
            self.assertEqual(validate_dataset.strip_thinking_blocks(built), "", built)
            inner = built.split("</think>", 1)[0].replace("<think>", "").strip()
            self.assertLessEqual(len(inner.split()), 18, f"Expected <= 18 words, got: {inner!r}")
            self.assertIn(expected_substr, inner)

        # Direct unit check: non-thinking turns strip `<think>` completely; enabled-thinking turns NEVER
        # strip `<think>` to empty (return None when absent, compact <= 20 words and keep balanced `<think>` even over 2560!).
        stripped = generate_synthetic._normalize_saved_think_block(
            "<think>Private reasoning.</think>\nDirect answer?",
            allow_thinking=False,
        )
        self.assertEqual(stripped, "Direct answer?")
        self.assertIsNone(
            generate_synthetic._normalize_saved_think_block("No think block at all?", allow_thinking=True)
        )
        self.assertIsNone(
            generate_synthetic._normalize_saved_think_block("<think>   </think>\nEmpty think?", allow_thinking=True)
        )

        class AlwaysOverBudgetTokenizer:
            def apply_chat_template(self, messages: Any, **kwargs: Any) -> List[int]:
                has_think = any("<think>" in str(m.get("content", "")) for m in messages)
                return [0] * (2620 if has_think else 2450)

        over_budget_think = (
            "<think>First isolate the 64-byte cache line ownership ping-pong under MESI coherence, "
            "contrast it against a real data race, and bridge carefully to two chefs sharing one cutting board "
            "before asking the check question.</think>\nConcise final prose?"
        )
        budget_kept = generate_synthetic._normalize_saved_think_block(
            over_budget_think,
            allow_thinking=True,
            prior_messages=drafted[:-1],
            max_seq_tokens=2560,
            tokenizer=AlwaysOverBudgetTokenizer(),
        )
        self.assertIsNotNone(budget_kept)
        assert budget_kept is not None
        self.assertTrue(
            validate_dataset.has_closed_nonempty_think_block(budget_kept),
            f"Over-budget allow_thinking=True must NEVER strip <think> to empty: {budget_kept!r}",
        )
        kept_think_inner = budget_kept.split("</think>", 1)[0].replace("<think>", "").strip()
        self.assertLessEqual(
            len(kept_think_inner.split()),
            generate_synthetic.COMPACT_OVERBUDGET_THINK_WORDS,
            f"Expected over-budget <think> compacted <= 20 words, got {len(kept_think_inner.split())}: {kept_think_inner!r}",
        )
        self.assertTrue(budget_kept.endswith("\nConcise final prose?"))

    def test_requires_visual_artifact_rejects_inline_markdown_table_without_emit_visual_artifact_tool(self) -> None:
        repair_scenario = generate_synthetic.ScenarioSpec(
            scenario_id="cs-0005-vis-check",
            slice_name="deep_cs",
            pillar_or_domain="distributed_systems",
            topic="Raft log replication and figure-8 safety",
            anchor_domains=["Cooking", "Music/Audio"],
            learner_profile=dict(generate_synthetic.LEARNER_PROFILES[4], anchor_domains=["Cooking", "Music/Audio"]),
            target_turns=2,
            scenario_directive="Repair Raft commit misconception.",
            starting_phase="repairMisconception",
            consecutive_errors=1,
            last_confidence=3,
            unresolved_misconceptions=generate_synthetic._build_misconceptions_for_scenario(
                "cs-0005-vis-check", "Raft log replication and figure-8 safety", "distributed_systems"
            ),
        )

        class NeverCalledJudgeClient:
            def chat(self, **kwargs: Any) -> Dict[str, Any]:
                raise AssertionError("27B judge must NOT be called when emit_visual_artifact tool is missing")

        sys_msg = {"role": "system", "content": generate_synthetic._build_tutor_system_prompt(repair_scenario)}
        user_msg = {
            "role": "user",
            "content": generate_synthetic._build_runtime_turn_state(
                repair_scenario,
                0,
                1,
                user_message="A Raft leader can commit an old-term entry as soon as a majority stores it. Confidence: 3.",
            )[0],
        }
        # Inline markdown table satisfies validate_record's legacy fallback, but MUST be rejected pre-judge!
        inline_table_reply = (
            "<think>\nContrast old-term vs current-term commit safety in Raft using the kitchen prep analogy.\n</think>\n"
            "Careful: a majority alone is not enough for an earlier-term entry in Raft.\n\n"
            "| Entry Term | Majority Stored? | Directly Committable? |\n"
            "|---|---|---|\n"
            "| Old term | Yes | No (can be overwritten) |\n"
            "| Current term | Yes | Yes (commits older indirectly) |\n\n"
            "Think of confirming today's kitchen prep sheet before locking yesterday's tickets (unlike a real kitchen, a higher-term leader can overwrite uncommitted logs). "
            "What must the new leader commit first?"
        )
        msgs_inline_only = [sys_msg, user_msg, {"role": "assistant", "content": inline_table_reply}]

        # Confirm validate_record alone WOULD accept the legacy inline markdown table...
        loaded_inline = validate_dataset.LoadedRecord(
            split="synthetic",
            source_file="<mem>",
            line_number=1,
            raw={
                "messages": msgs_inline_only,
                "tools": list(validate_dataset.OFFLINE_ENDYMION_TOOL_SCHEMAS),
                "metadata": {"license": "Apache-2.0", "source": "qwen35_selfplay"},
            },
        )
        legacy_issues, *_ = validate_dataset.validate_record(loaded_inline, strict_provenance=True, strict_tools=True)
        self.assertEqual(legacy_issues, [], f"Precondition check: inline table passes legacy validate_record: {legacy_issues}")

        # ...yet judge_and_finalize_dialogue MUST reject pre-judge as `missing_emit_visual_artifact_tool`!
        pre_stats: Dict[str, int] = {}
        res_pre = generate_synthetic.judge_and_finalize_dialogue(
            repair_scenario,
            msgs_inline_only,
            NeverCalledJudgeClient(),
            generator_model=generate_synthetic.DEFAULT_GENERATOR_MODEL,
            judge_model=generate_synthetic.DEFAULT_JUDGE_MODEL,
            rejection_stats=pre_stats,
        )
        self.assertIsNone(res_pre)
        self.assertEqual(pre_stats.get("missing_emit_visual_artifact_tool"), 1)

        # Case B1: `draft_roleplay_dialogue` nudges once when tool is skipped and recovers cleanly.
        class NudgeRecoverClient:
            def __init__(self) -> None:
                self.tutor_calls = 0
                self.saw_retry_reminder = False

            def chat(self, *, model: str, messages: List[Dict[str, Any]], tools: Any = None, **kwargs: Any) -> Dict[str, Any]:
                sys_text = messages[0].get("content", "")
                if "realistic human learner" in sys_text:
                    return {"role": "assistant", "content": "A majority guarantees commit even for an old term. Confidence: 3."}
                self.tutor_calls += 1
                if self.tutor_calls == 1:
                    return {"role": "assistant", "content": inline_table_reply}
                if self.tutor_calls == 2:
                    self.saw_retry_reminder = "CRITICAL RETRY" in sys_text
                    return {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [{
                            "id": "call_vis_retry",
                            "type": "function",
                            "function": {
                                "name": "emit_visual_artifact",
                                "arguments": {
                                    "kind": "comparison_table",
                                    "title": "Raft Figure-8 Safety",
                                    "body": "| Term | Majority | Direct Commit? |\n|---|---|---|\n| Old | Yes | No |\n| Current | Yes | Yes |",
                                },
                            },
                        }],
                    }
                return {
                    "role": "assistant",
                    "content": (
                        "<think>\nExplain current-term commit rule and ask about higher-term overwrite.\n</think>\n"
                        "A leader only directly commits entries from its current term, which indirectly commits earlier entries. "
                        "What can happen if a higher-term leader is elected before that?"
                    ),
                }

        recover_client = NudgeRecoverClient()
        recovered = generate_synthetic.draft_roleplay_dialogue(
            repair_scenario,
            recover_client,
            generator_model=generate_synthetic.DEFAULT_GENERATOR_MODEL,
            verify_code=False,
        )
        self.assertIsNotNone(recovered)
        self.assertTrue(recover_client.saw_retry_reminder)
        assert recovered is not None
        self.assertFalse(generate_synthetic._missing_required_emit_visual_artifact_tool(recovered))
        # Ensure ephemeral drafting directives and discarded tool-less call-1 prose NEVER leak into saved messages!
        for msg in recovered:
            content_str = str(msg.get("content") or "")
            self.assertNotIn("CRITICAL RETRY", content_str)
            self.assertNotIn("[Drafting Discipline", content_str)
            self.assertNotIn("| Entry Term | Majority Stored? |", content_str)

        # Case B2: If generator keeps skipping `emit_visual_artifact` even on retry, `run_roleplay_dialogue`
        # records `missing_emit_visual_artifact_tool`, NEVER invokes the LLM tightener, and NEVER calls the 27B judge.
        long_inline_table_reply = inline_table_reply + " " + " ".join(["extra"] * 130) + "?"

        class StubbornNoVisualToolClient:
            def __init__(self) -> None:
                self.tightener_called = False

            def chat(self, *, model: str, messages: List[Dict[str, Any]], **kwargs: Any) -> Dict[str, Any]:
                if model == generate_synthetic.DEFAULT_JUDGE_MODEL:
                    raise AssertionError("27B judge must NOT be called when draft lacks emit_visual_artifact")
                sys_text = messages[0].get("content", "")
                if "Tighten the following Endymion tutor reply" in sys_text:
                    self.tightener_called = True
                    raise AssertionError("Tightener must NOT be called when emit_visual_artifact was omitted")
                if "realistic human learner" in sys_text:
                    return {"role": "assistant", "content": "Majority means committed, right? Confidence: 3."}
                return {"role": "assistant", "content": long_inline_table_reply}

        stubborn_client = StubbornNoVisualToolClient()
        run_stats: Dict[str, int] = {}
        rejected_run = generate_synthetic.run_roleplay_dialogue(
            repair_scenario,
            stubborn_client,
            generator_model=generate_synthetic.DEFAULT_GENERATOR_MODEL,
            judge_model=generate_synthetic.DEFAULT_JUDGE_MODEL,
            verify_code=False,
            rejection_stats=run_stats,
        )
        self.assertIsNone(rejected_run)
        self.assertFalse(stubborn_client.tightener_called)
        self.assertEqual(run_stats.get("missing_emit_visual_artifact_tool"), 1)
        self.assertEqual(run_stats.get("draft_empty", 0), 0)

        # Case C: Failed `emit_visual_artifact` (`ok: false`) MUST NOT satisfy the visual requirement in either
        # `_missing_required_emit_visual_artifact_tool` or `draft_roleplay_dialogue`!
        failed_vis_msgs = [
            sys_msg,
            user_msg,
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": "call_bad_vis",
                    "type": "function",
                    "function": {"name": "emit_visual_artifact", "arguments": {"kind": "invalid_kind", "title": "Bad", "body": "x"}},
                }],
            },
            {
                "role": "tool",
                "name": "emit_visual_artifact",
                "tool_call_id": "call_bad_vis",
                "content": json.dumps({"ok": False, "error": "invalid kind"}),
            },
            {"role": "assistant", "content": "Only current-term entries commit directly. What happens next?"},
        ]
        self.assertTrue(generate_synthetic._missing_required_emit_visual_artifact_tool(failed_vis_msgs))
        fail_stats: Dict[str, int] = {}
        self.assertIsNone(
            generate_synthetic.judge_and_finalize_dialogue(
                repair_scenario,
                failed_vis_msgs,
                NeverCalledJudgeClient(),
                generator_model=generate_synthetic.DEFAULT_GENERATOR_MODEL,
                judge_model=generate_synthetic.DEFAULT_JUDGE_MODEL,
                rejection_stats=fail_stats,
            )
        )
        self.assertEqual(fail_stats.get("missing_emit_visual_artifact_tool"), 1)

        # Fallback without `tool_call_id` (matched via `name == "emit_visual_artifact"` and `ok: true`) succeeds.
        ok_unkeyed_msgs = [
            sys_msg,
            user_msg,
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "type": "function",
                    "function": {"name": "emit_visual_artifact", "arguments": {"kind": "comparison_table", "title": "Raft", "body": "|a|b|\n|---|---|\n|1|2|"}},
                }],
            },
            {
                "role": "tool",
                "name": "emit_visual_artifact",
                "content": json.dumps({"ok": True, "rendered": True}),
            },
            {"role": "assistant", "content": "Current-term entries commit directly. What happens next?"},
        ]
        self.assertFalse(generate_synthetic._missing_required_emit_visual_artifact_tool(ok_unkeyed_msgs))

        # In `draft_roleplay_dialogue`, an invalid `emit_visual_artifact` call (`ok: false`) followed by prose
        # (and refusing to emit a valid visual on retry) must reject with `missing_emit_visual_artifact_tool`.
        class InvalidVisualDraftClient:
            def __init__(self) -> None:
                self.tutor_calls = 0

            def chat(self, *, model: str, messages: List[Dict[str, Any]], **kwargs: Any) -> Dict[str, Any]:
                if "realistic human learner" in messages[0].get("content", ""):
                    return {"role": "assistant", "content": "Majority commits old entries immediately. Confidence: 3."}
                self.tutor_calls += 1
                if self.tutor_calls == 1:
                    return {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [{
                            "id": "call_invalid_vis",
                            "type": "function",
                            "function": {
                                "name": "emit_visual_artifact",
                                "arguments": {"kind": "not_a_real_kind", "title": "Bad", "body": "|a|b|"},
                            },
                        }],
                    }
                return {"role": "assistant", "content": "Current-term entries commit directly. What happens next?"}

        invalid_vis_stats: Dict[str, int] = {}
        invalid_vis_draft = generate_synthetic.draft_roleplay_dialogue(
            repair_scenario,
            InvalidVisualDraftClient(),
            generator_model=generate_synthetic.DEFAULT_GENERATOR_MODEL,
            verify_code=False,
            rejection_stats=invalid_vis_stats,
        )
        self.assertIsNone(invalid_vis_draft)
        self.assertEqual(invalid_vis_stats.get("missing_emit_visual_artifact_tool"), 1)

    def test_normalize_saved_think_block_malformed_tags_and_abbreviation_safe_compaction(self) -> None:
        # 1. Non-leading `<think>` preserves both leading and trailing prose without corrupting tags.
        non_leading = "Lead prose. <think>Reason clearly here.</think> Tail prose?"
        norm_nl_allow = generate_synthetic._normalize_saved_think_block(non_leading, allow_thinking=True)
        self.assertTrue(norm_nl_allow.startswith("<think>\nReason clearly here.\n</think>\n"))
        self.assertIn("Lead prose.", norm_nl_allow)
        self.assertIn("Tail prose?", norm_nl_allow)
        self.assertEqual(norm_nl_allow.count("<think>"), 1)
        self.assertEqual(norm_nl_allow.count("</think>"), 1)

        norm_nl_disallow = generate_synthetic._normalize_saved_think_block(non_leading, allow_thinking=False)
        self.assertNotIn("<think>", norm_nl_disallow)
        self.assertNotIn("</think>", norm_nl_disallow)
        self.assertIn("Lead prose.", norm_nl_disallow)
        self.assertIn("Tail prose?", norm_nl_disallow)

        # 2. Duplicate opening `<think>` emits single balanced block with no stray inner tag.
        dup_open = "<think><think>Inner check.</think>\nClean answer?"
        norm_dup = generate_synthetic._normalize_saved_think_block(dup_open, allow_thinking=True)
        self.assertEqual(norm_dup, "<think>\nInner check.\n</think>\nClean answer?")

        # 3. Multiple `<think>` blocks emit one balanced block and strip all `<think>` from visible prose.
        multi_think = "<think>First thought.</think>\nPart one. <think>Second thought.</think>\nPart two?"
        norm_multi = generate_synthetic._normalize_saved_think_block(multi_think, allow_thinking=True)
        self.assertEqual(norm_multi.count("<think>"), 1)
        self.assertEqual(norm_multi.count("</think>"), 1)
        self.assertIn("Part one.", norm_multi)
        self.assertIn("Part two?", norm_multi)
        self.assertNotIn("Second thought.", norm_multi)

        # 4. Trailing unclosed `<think>` returns None when `allow_thinking=True` (never poisons enabled:true!),
        #    and strips cleanly when `allow_thinking=False`. Closed leading `<think>` + trailing dangling strips trailing cleanly.
        trailing_unclosed = "Good answer? <think>dangling unclosed thought"
        self.assertIsNone(
            generate_synthetic._normalize_saved_think_block(trailing_unclosed, allow_thinking=True)
        )
        self.assertEqual(
            generate_synthetic._normalize_saved_think_block(trailing_unclosed, allow_thinking=False),
            "Good answer?",
        )
        lead_and_trailing = "<think>Concise plan.</think>\nGood answer? <think>dangling"
        self.assertEqual(
            generate_synthetic._normalize_saved_think_block(lead_and_trailing, allow_thinking=True),
            "<think>\nConcise plan.\n</think>\nGood answer?",
        )

        # 5. Think-only output is preserved untouched so `empty_visible_prose` validation still catches it.
        think_only = "<think>Only internal monologue.</think>"
        self.assertEqual(
            generate_synthetic._normalize_saved_think_block(think_only, allow_thinking=False),
            think_only,
        )

        # 6. `_compact_think_text` preserves common abbreviations (`vs.`, `e.g.`, `i.e.`, `etc.`)
        #    and cleanly compacts a single long run-on sentence without ever returning empty!
        abbrev_text = (
            "Contrast mutex vs. semaphore ownership using e.g. cooking keys, i.e. owner-only unlock, etc. cleanly. "
            + " ".join(["padding"] * 50)
            + "."
        )
        compacted_abbrev = generate_synthetic._compact_think_text(abbrev_text, max_words=35)
        self.assertEqual(
            compacted_abbrev,
            "Contrast mutex vs. semaphore ownership using e.g. cooking keys, i.e. owner-only unlock, etc. cleanly.",
        )
        runon_60 = "Contrast " + " ".join(f"word{k}" for k in range(58)) + " cleanly."
        compacted_runon_35 = generate_synthetic._compact_think_text(runon_60, max_words=35)
        self.assertTrue(1 <= len(compacted_runon_35.split()) <= 35)
        compacted_runon_20 = generate_synthetic._compact_think_text(runon_60, max_words=20)
        self.assertTrue(1 <= len(compacted_runon_20.split()) <= 20)
        norm_custom_cap = generate_synthetic._normalize_saved_think_block(
            f"<think>\n{runon_60}\n</think>\nConcise reply?",
            allow_thinking=True,
            max_think_words=12,
        )
        self.assertIsNotNone(norm_custom_cap)
        assert norm_custom_cap is not None
        custom_cap_inner = norm_custom_cap.split("</think>", 1)[0].replace("<think>", "").strip()
        self.assertTrue(1 <= len(custom_cap_inner.split()) <= 12)

        # 7. Second over-budget `<= 20`-word compaction pass inspects `original_think_inner` (finds short Sentence 2!).
        s1_32_words = "First sentence deliberately spans thirty two words " + " ".join(["detail"] * 24) + " clearly."
        s2_10_words = "Second crisp sentence isolates the single core cache invariant cleanly."
        s3_40_words = "Third sentence adds overflow " + " ".join(["overflow"] * 35) + "."
        two_pass_think = f"<think>\n{s1_32_words} {s2_10_words} {s3_40_words}\n</think>\nConcise final prose?"

        class TightBudgetTokenizer:
            def apply_chat_template(self, messages: Any, **kwargs: Any) -> List[int]:
                # Simulate Qwen 3.5 `arguments|items` requirement to verify `strip_for_mlx_lm` normalization!
                for m in messages:
                    for tc in m.get("tool_calls") or []:
                        args = tc["function"]["arguments"]
                        if not isinstance(args, dict):
                            raise TypeError("arguments must be a dict for |items")
                last_text = str(messages[-1].get("content", ""))
                if "deliberately spans" in last_text:
                    return [0] * 2610  # Sentence 1 (32 words) exceeds 2560
                return [0] * 2480  # Sentence 2 (10 words) fits under 2560!

        prior_with_stringified_args = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "hi"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": "c_str",
                    "type": "function",
                    "function": {
                        "name": "emit_visual_artifact",
                        "arguments": json.dumps({"kind": "trace_table", "title": "T", "body": "|a|b|"}),
                    },
                }],
            },
            {"role": "tool", "name": "emit_visual_artifact", "tool_call_id": "c_str", "content": '{"ok": true}'},
        ]
        norm_two_pass = generate_synthetic._normalize_saved_think_block(
            two_pass_think,
            allow_thinking=True,
            prior_messages=prior_with_stringified_args,
            max_seq_tokens=2560,
            tokenizer=TightBudgetTokenizer(),
        )
        self.assertEqual(norm_two_pass, f"<think>\n{s2_10_words}\n</think>\nConcise final prose?")

    def test_direct_mlx_client_active_tokenizer_lifecycle_and_two_pass_rejection_stats(self) -> None:
        # 1. `DirectMLXLMClient.active_tokenizer` lifecycle: None -> loaded -> evict() -> None.
        fake_mlx_lm = types.ModuleType("mlx_lm")
        fake_sample_utils = types.ModuleType("mlx_lm.sample_utils")
        fake_tok = object()
        fake_mlx_lm.load = lambda model_id: ("mock_model", fake_tok)  # type: ignore[attr-defined]
        fake_mlx_lm.generate = lambda mdl, tok, prompt, max_tokens, sampler: "ok"  # type: ignore[attr-defined]
        fake_sample_utils.make_sampler = lambda temp=0.7: f"sampler({temp})"  # type: ignore[attr-defined]

        mlx_client = generate_synthetic.DirectMLXLMClient()
        self.assertIsNone(mlx_client.active_tokenizer)
        with mock.patch.dict(sys.modules, {"mlx_lm": fake_mlx_lm, "mlx_lm.sample_utils": fake_sample_utils}):
            mlx_client.chat(model="mock-qwen35", messages=[{"role": "user", "content": "hi"}])
            self.assertIs(mlx_client.active_tokenizer, fake_tok)
        mlx_client.evict()
        self.assertIsNone(mlx_client.active_tokenizer)

        # 2. Two-pass `main(["--two-pass", ...])` preserves `missing_emit_visual_artifact_tool` without
        #    double-counting `draft_empty`, while genuinely empty drafts still increment `draft_empty`.
        class TwoPassStatsMockClient:
            def __init__(self, base_url: str) -> None:
                self.base_url = base_url
                self.learner_turn = 0

            def chat(self, *, model: str, messages: List[Dict[str, Any]], **kwargs: Any) -> Dict[str, Any]:
                sys_text = messages[0].get("content", "")
                if "realistic human learner" in sys_text:
                    self.learner_turn += 1
                    # Scenario 1 (`intuitionAndAnchor`, visual required): non-empty learner -> tutor skips visual!
                    # Scenario 2 (`warmUpReview`): empty learner -> genuine `draft_empty`!
                    if self.learner_turn == 1:
                        return {"role": "assistant", "content": "Explain dynamic array resizing with cooking."}
                    return {"role": "assistant", "content": ""}
                return {"role": "assistant", "content": "Here is prose without calling emit_visual_artifact. Ready?"}

        with tempfile.TemporaryDirectory() as tmp:
            out_file = Path(tmp) / "two_pass.jsonl"
            out_buf = io.StringIO()
            err_buf = io.StringIO()
            with mock.patch.object(generate_synthetic, "LocalOpenAICompatClient", TwoPassStatsMockClient):
                with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
                    rc = generate_synthetic.main([
                        "--output",
                        str(out_file),
                        "--count",
                        "2",
                        "--two-pass",
                        "--no-verify-code",
                        "--json",
                    ])
            self.assertEqual(rc, 1)  # 0 accepted out of 2
            summary = json.loads(out_buf.getvalue())
            self.assertEqual(summary["accepted"], 0)
            self.assertEqual(summary["rejected"], 2)
            self.assertEqual(summary["rejection_stats"].get("missing_emit_visual_artifact_tool"), 1)
            self.assertEqual(summary["rejection_stats"].get("draft_empty"), 1)

    def test_real_prefix_token_envelope_and_140_scenario_turn_schedule(self) -> None:
        scenarios = generate_synthetic.build_scenario_plan(total_count=140, seed=42)
        multi_turn = [s for s in scenarios if s.target_turns > 2]
        single_turn = [s for s in scenarios if s.target_turns == 2]
        anti_forgetting = [s for s in scenarios if s.slice_name == "anti_forgetting"]

        # Balanced 140 plan includes ~10% anti-forgetting direct Q&A + standard visual 1-exchange + compact 2-exchange follow-ups.
        self.assertEqual(len(anti_forgetting), 14)
        self.assertGreaterEqual(len(single_turn), 110)
        self.assertGreaterEqual(len(multi_turn), 14)
        self.assertLessEqual(len(multi_turn), 28)
        for s in multi_turn:
            self.assertEqual(s.target_turns, 4)
            self.assertIn(s.starting_phase, ("activeCheck", "hintLadder"))
            self.assertEqual(s.learner_profile["cognitive_budget"], "shortTired")
        for s in scenarios:
            if s.starting_phase in generate_synthetic.PEDAGOGICAL_PHASES and generate_synthetic.PEDAGOGICAL_PHASES[s.starting_phase]["requires_visual_artifact"]:
                self.assertEqual(s.target_turns, 2, f"Visual phase {s.starting_phase} ({s.scenario_id}) must use target_turns=2")

        # Verify full PromptCompiler static prefix + 7 offline tools + Turn Context + compact emit_visual_artifact
        # + concise `<think>` (on enabled:true phases) + prose fits cleanly inside 2,560 tokens!
        sample_phases = ("intuitionAndAnchor", "concreteTrace", "repairMisconception", "formalizeAndName", "activeCheck", "hintLadder")
        enabled_scenarios = generate_synthetic.build_scenario_plan(total_count=30, seed=42, focus="enabled-thinking")
        built_records: List[Dict[str, Any]] = []
        for phase in sample_phases:
            scen = (
                next((s for s in enabled_scenarios if s.starting_phase == phase), None)
                or next(s for s in scenarios if s.starting_phase == phase)
            )
            sys_prompt = generate_synthetic._build_tutor_system_prompt(scen)
            user1, _, budget1, thinking1 = generate_synthetic._build_runtime_turn_state(
                scen,
                0,
                1,
                user_message=f"Can you walk me through {scen.topic} using a concrete example? Confidence: 2.",
            )
            msgs: List[Dict[str, Any]] = [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user1},
            ]
            if budget1["requires_visual_artifact"]:
                vis_calls = [{
                    "id": f"call_vis_{phase}",
                    "type": "function",
                    "function": {
                        "name": "emit_visual_artifact",
                        "arguments": {
                            "kind": "trace_table",
                            "title": f"{phase} trace",
                            "body": "| Step | Input | State | Note |\n|---|---|---|---|\n| 1 | init | ready | start |\n| 2 | next | active | check |\n| 3 | end | done | invariant |",
                        },
                    },
                }]
                tool_content = (
                    generate_synthetic._build_tool_call_think_block("", vis_calls, phase_id=phase)
                    if thinking1.get("enabled")
                    else ""
                )
                msgs.append({
                    "role": "assistant",
                    "content": tool_content,
                    "tool_calls": vis_calls,
                })
                msgs.append({
                    "role": "tool",
                    "name": "emit_visual_artifact",
                    "tool_call_id": f"call_vis_{phase}",
                    "content": json.dumps({"kind": "trace_table", "ok": True, "rendered": True, "title": f"{phase} trace"}, sort_keys=True),
                })
            prose_reply = (
                f"Think of {scen.topic} through {scen.anchor_domains[0]}: isolate the single core invariant first "
                "while noting where the analogy breaks down at real hardware boundaries. "
                "Each step preserves safety while making the tradeoff visible in the state transition above. "
                "What happens on the very next boundary transition?"
            )
            if thinking1.get("enabled"):
                prose_reply = (
                    f"<think>\nIsolate the single core invariant of {scen.topic} via {scen.anchor_domains[0]}, "
                    f"state the analogy boundary, and close with one focused prediction check.\n</think>\n{prose_reply}"
                )
            msgs.append({"role": "assistant", "content": prose_reply})
            rec = {
                "messages": msgs,
                "tools": list(validate_dataset.OFFLINE_ENDYMION_TOOL_SCHEMAS),
                "metadata": {"license": "Apache-2.0", "source": "qwen35_selfplay"},
            }
            est_tokens = generate_synthetic._estimate_draft_tokens(msgs)
            # Without a tokenizer, `_estimate_draft_tokens` uses a conservative char/3.5 ceiling (~120–170 tok
            # above exact Qwen 3.5 tokenization so dense code/tables never underestimate).
            self.assertLessEqual(
                est_tokens,
                2750,
                f"Phase '{phase}' exceeded conservative char/3.5 upper bound: {est_tokens} tokens",
            )
            built_records.append(rec)

        # If a local cached Qwen 3.5 tokenizer snapshot is available in this environment (zero network),
        # assert EXACT Qwen 3.5 chat-templated token counts <= 2560 WITH `<think>` + 7 tools + visual + prose,
        # conservative fallback >= exact, and zero drops in prepare_splits!
        hf_hub = Path.home() / ".cache" / "huggingface" / "hub"
        qwen_snaps = sorted(hf_hub.glob("models--mlx-community--Qwen3.5-9B-*/snapshots/*"))
        if qwen_snaps:
            with contextlib.redirect_stderr(io.StringIO()):
                tok, method = validate_dataset.load_tokenizer_optional(qwen_snaps[-1])
            if tok is not None:
                for phase, rec in zip(sample_phases, built_records):
                    exact_tokens = validate_dataset.measure_record_token_length(rec, tok)
                    est_fallback = generate_synthetic._estimate_draft_tokens(rec["messages"])
                    self.assertGreaterEqual(
                        est_fallback,
                        exact_tokens,
                        f"Conservative char/3.5 fallback ({est_fallback}) underestimated exact Qwen 3.5 ({exact_tokens}) on '{phase}'",
                    )
                    self.assertLessEqual(
                        exact_tokens,
                        2560,
                        f"Phase '{phase}' exceeded exact Qwen 3.5 2560-token envelope ({method}): {exact_tokens} tokens",
                    )
                with tempfile.TemporaryDirectory() as tmp:
                    raw_path = Path(tmp) / "envelope.jsonl"
                    out_dir = Path(tmp) / "prepared"
                    raw_path.write_text("\n".join(json.dumps(r) for r in built_records) + "\n", encoding="utf-8")
                    summary, loaded = validate_dataset.validate_dataset([(raw_path, "train", False)], strict_tools=True)
                    self.assertTrue(summary.passed, f"Envelope records failed validation: {summary.issues}")
                    manifest = validate_dataset.prepare_splits(
                        loaded,
                        out_dir,
                        valid_ratio=0.0,
                        test_ratio=0.0,
                        expand_prefixes=True,
                        always_attach_offline_tools=True,
                        max_seq_length=2560,
                        tokenizer=tok,
                    )
                    self.assertEqual(
                        manifest["dropped_over_max_seq_length"],
                        0,
                        f"Expected 0 drops under exact Qwen 3.5 2560-token cap: {manifest}",
                    )
                    with contextlib.redirect_stdout(io.StringIO()):
                        rc_env_recheck = validate_dataset.main(["--data-dir", str(out_dir), "--strict-tools"])
                    self.assertEqual(rc_env_recheck, 0, "Envelope prepared splits must pass --data-dir --strict-tools")

    def test_backfill_enabled_tool_call_thinks_and_cli(self) -> None:
        profile = dict(generate_synthetic.LEARNER_PROFILES[1], anchor_domains=["Cooking", "Music/Audio"])
        sys_prompt = generate_synthetic.compile_static_prefix(profile)
        meta = {"license": "Apache-2.0", "source": "qwen35_selfplay"}

        user_enabled_trace = generate_synthetic.compile_turn_suffix(
            "Trace C struct alignment step by step.",
            phase="concreteTrace",
            concept_id="cs-backfill-trace",
            budget=generate_synthetic.compute_turn_budget("concreteTrace", profile),
            thinking=generate_synthetic.compute_thinking_directive("concreteTrace", ceiling="workstation64GB"),
        )
        user_disabled_intuition = generate_synthetic.compile_turn_suffix(
            "Build plain intuition for cache lines.",
            phase="intuitionAndAnchor",
            concept_id="cs-backfill-intuition",
            budget=generate_synthetic.compute_turn_budget("intuitionAndAnchor", profile),
            thinking=generate_synthetic.compute_thinking_directive("intuitionAndAnchor", ceiling="companion16GB"),
        )

        # Record 1: `enabled: true` with 2 tool rounds (`verify_code_snippet` + `emit_visual_artifact`), both `content: ""` (legacy v2b shape)
        rec_enabled_v2b = {
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_enabled_trace},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{
                        "id": "call_code_1",
                        "type": "function",
                        "function": {"name": "verify_code_snippet", "arguments": {"language": "c", "code": "int main(){return 0;}"}},
                    }],
                },
                {"role": "tool", "name": "verify_code_snippet", "tool_call_id": "call_code_1", "content": '{"succeeded": true}'},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{
                        "id": "call_vis_1",
                        "type": "function",
                        "function": {"name": "emit_visual_artifact", "arguments": {"kind": "memory_layout", "title": "Struct Padding", "body": "| 0..3: a | 4..7: pad | 8..15: b |"}},
                    }],
                },
                {"role": "tool", "name": "emit_visual_artifact", "tool_call_id": "call_vis_1", "content": '{"ok": true, "rendered": true}'},
                {
                    "role": "assistant",
                    "content": "<think>\nWalk through alignment bytes cleanly and ask about total size.\n</think>\nEach field aligns to its own width, leaving 4 padding bytes between `a` and `b`. What is `sizeof` of the struct?",
                },
            ],
            "tools": list(validate_dataset.OFFLINE_ENDYMION_TOOL_SCHEMAS),
            "metadata": meta,
        }

        # Record 2: `enabled: false` visual turn with `content: ""` -> MUST remain untouched!
        rec_disabled_v2b = {
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_disabled_intuition},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{
                        "id": "call_vis_2",
                        "type": "function",
                        "function": {"name": "emit_visual_artifact", "arguments": {"kind": "memory_layout", "title": "64B Line", "body": "| 0..7: a | 8..15: b |"}},
                    }],
                },
                {"role": "tool", "name": "emit_visual_artifact", "tool_call_id": "call_vis_2", "content": '{"ok": true, "rendered": true}'},
                {
                    "role": "assistant",
                    "content": "Think of a 64-byte cache line like one shared cutting board (unlike wood, MESI keeps data valid). Where do adjacent counters land?",
                },
            ],
            "tools": list(validate_dataset.OFFLINE_ENDYMION_TOOL_SCHEMAS),
            "metadata": meta,
        }

        # Record 3: Legacy/Gold record without `### Thinking Budget` -> MUST remain untouched!
        rec_legacy_gold = {
            "messages": [
                {"role": "user", "content": "Explain cache lines."},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{
                        "id": "call_vis_gold",
                        "type": "function",
                        "function": {"name": "emit_visual_artifact", "arguments": {"kind": "memory_layout", "title": "Line", "body": "| a | b |"}},
                    }],
                },
                {"role": "tool", "name": "emit_visual_artifact", "tool_call_id": "call_vis_gold", "content": '{"ok": true}'},
                {"role": "assistant", "content": "Both counters share one 64-byte line. Ready to trace padding?"},
            ],
            "tools": list(validate_dataset.OFFLINE_ENDYMION_TOOL_SCHEMAS),
            "metadata": meta,
        }

        original_snapshot = copy.deepcopy([rec_enabled_v2b, rec_disabled_v2b, rec_legacy_gold])
        updated, count = generate_synthetic.backfill_enabled_tool_call_thinks(original_snapshot)
        self.assertEqual(count, 2, "Expected exactly 2 enabled:true tool turns to be upgraded")
        # Non-mutating check
        self.assertEqual(original_snapshot[0]["messages"][2]["content"], "")
        self.assertEqual(original_snapshot[0]["messages"][4]["content"], "")

        # Upgraded `enabled: true` tool turns have valid closed `<think>...</think>` and zero visible prose
        for turn_idx, expected_snippet in ((2, "verify_code_snippet (c)"), (4, "memory_layout")):
            c_text = updated[0]["messages"][turn_idx]["content"]
            self.assertTrue(validate_dataset.has_closed_nonempty_think_block(c_text), c_text)
            self.assertEqual(validate_dataset.strip_thinking_blocks(c_text), "", c_text)
            self.assertIn(expected_snippet, c_text)

        # `enabled: false` and legacy/Gold records untouched
        self.assertEqual(updated[1]["messages"][2]["content"], "")
        self.assertEqual(updated[2]["messages"][1]["content"], "")

        # Idempotent: running a second pass changes 0 turns and returns identical records
        updated_again, count_again = generate_synthetic.backfill_enabled_tool_call_thinks(updated)
        self.assertEqual(count_again, 0)
        self.assertEqual(updated_again, updated)

        # All backfilled records pass strict validate_record!
        for idx, rec in enumerate(updated, start=1):
            issues, *_ = validate_dataset.validate_record(
                validate_dataset.LoadedRecord("train", "mem", idx, rec),
                strict_provenance=True,
                strict_tools=True,
            )
            self.assertEqual(issues, [], f"Backfilled record {idx} failed validate_record: {issues}")

        # CLI `--backfill-tool-thinks` end-to-end check + post-prep `--data-dir --strict-tools`
        with tempfile.TemporaryDirectory() as tmp:
            src_jsonl = Path(tmp) / "v2b_raw.jsonl"
            dst_jsonl = Path(tmp) / "v2c_backfilled.jsonl"
            prep_dir = Path(tmp) / "prepared_v2c"
            src_jsonl.write_text(
                "\n".join(json.dumps(r) for r in original_snapshot) + "\n",
                encoding="utf-8",
            )
            out_buf = io.StringIO()
            with contextlib.redirect_stdout(out_buf):
                rc_cli = generate_synthetic.main([
                    "--backfill-tool-thinks",
                    str(src_jsonl),
                    "--output",
                    str(dst_jsonl),
                    "--json",
                ])
            self.assertEqual(rc_cli, 0)
            cli_payload = json.loads(out_buf.getvalue())
            self.assertTrue(cli_payload["backfill_tool_thinks"])
            self.assertEqual(cli_payload["records_processed"], 3)
            self.assertEqual(cli_payload["tool_turns_updated"], 2)

            with contextlib.redirect_stdout(io.StringIO()):
                rc_val = validate_dataset.main([
                    "--input",
                    str(dst_jsonl),
                    "--strict-provenance",
                    "--strict-tools",
                    "--prepare-splits",
                    "--always-attach-offline-tools",
                    "--valid-ratio",
                    "0.0",
                    "--test-ratio",
                    "0.0",
                    "--output-dir",
                    str(prep_dir),
                ])
            self.assertEqual(rc_val, 0)
            with contextlib.redirect_stdout(io.StringIO()):
                rc_reval = validate_dataset.main(["--data-dir", str(prep_dir), "--strict-tools"])
            self.assertEqual(rc_reval, 0)

            # `--dry-run` reports exact counts with zero filesystem writes (neither output file nor parent dir created).
            dry_dst = Path(tmp) / "uncreated_dir" / "dry_backfilled.jsonl"
            dry_buf = io.StringIO()
            with contextlib.redirect_stdout(dry_buf):
                rc_dry = generate_synthetic.main([
                    "--backfill-tool-thinks",
                    str(src_jsonl),
                    "--output",
                    str(dry_dst),
                    "--dry-run",
                    "--json",
                ])
            self.assertEqual(rc_dry, 0)
            dry_payload = json.loads(dry_buf.getvalue())
            self.assertTrue(dry_payload["dry_run"])
            self.assertEqual(dry_payload["records_processed"], 3)
            self.assertEqual(dry_payload["tool_turns_updated"], 2)
            self.assertFalse(dry_dst.exists())
            self.assertFalse(dry_dst.parent.exists())

            # Error & provenance guards in `--backfill-tool-thinks` exit 2 without writing `--output`.
            missing_dst = Path(tmp) / "should_not_exist_missing.jsonl"
            with contextlib.redirect_stderr(io.StringIO()):
                rc_missing = generate_synthetic.main([
                    "--backfill-tool-thinks",
                    str(Path(tmp) / "does_not_exist.jsonl"),
                    "--output",
                    str(missing_dst),
                ])
            self.assertEqual(rc_missing, 2)
            self.assertFalse(missing_dst.exists())

            bad_json_src = Path(tmp) / "bad_json.jsonl"
            bad_json_src.write_text("{broken json\n", encoding="utf-8")
            bad_json_dst = Path(tmp) / "should_not_exist_bad_json.jsonl"
            with contextlib.redirect_stderr(io.StringIO()):
                rc_bad_json = generate_synthetic.main([
                    "--backfill-tool-thinks",
                    str(bad_json_src),
                    "--output",
                    str(bad_json_dst),
                ])
            self.assertEqual(rc_bad_json, 2)
            self.assertFalse(bad_json_dst.exists())

            non_obj_src = Path(tmp) / "non_obj.jsonl"
            non_obj_src.write_text('["not", "an", "object"]\n', encoding="utf-8")
            non_obj_dst = Path(tmp) / "should_not_exist_non_obj.jsonl"
            with contextlib.redirect_stderr(io.StringIO()):
                rc_non_obj = generate_synthetic.main([
                    "--backfill-tool-thinks",
                    str(non_obj_src),
                    "--output",
                    str(non_obj_dst),
                ])
            self.assertEqual(rc_non_obj, 2)
            self.assertFalse(non_obj_dst.exists())

            for label, bad_meta in (
                ("closed_api", {"license": "Apache-2.0", "source": "distilled_from_gpt-4o"}),
                ("bad_license", {"license": "CC-BY-NC-4.0", "source": "qwen35_selfplay"}),
            ):
                prov_rec = copy.deepcopy(rec_enabled_v2b)
                prov_rec["metadata"] = bad_meta
                prov_src = Path(tmp) / f"prov_{label}.jsonl"
                prov_src.write_text(json.dumps(prov_rec) + "\n", encoding="utf-8")
                prov_dst = Path(tmp) / f"should_not_exist_{label}.jsonl"
                err_buf = io.StringIO()
                with contextlib.redirect_stderr(err_buf):
                    rc_prov = generate_synthetic.main([
                        "--backfill-tool-thinks",
                        str(prov_src),
                        "--output",
                        str(prov_dst),
                    ])
                self.assertEqual(rc_prov, 2, f"Expected exit 2 for {label}")
                self.assertIn("Provenance Error", err_buf.getvalue())
                self.assertFalse(prov_dst.exists(), f"Must not write output when provenance fails ({label})")

        # Stray visible prose alongside tool_calls (`next_is_tool=True`) is stripped cleanly by backfill!
        rec_with_stray_prose = copy.deepcopy(rec_enabled_v2b)
        rec_with_stray_prose["messages"][2]["content"] = (
            "<think>\nRun the C verifier first.\n</think>\nLet me compile and test this snippet now."
        )
        rec_with_stray_prose["messages"][4]["content"] = "Drawing the memory layout now."
        cleaned_stray, stray_count = generate_synthetic.backfill_enabled_tool_call_thinks([rec_with_stray_prose])
        self.assertEqual(stray_count, 2)
        self.assertEqual(cleaned_stray[0]["messages"][2]["content"], "<think>\nRun the C verifier first.\n</think>")
        self.assertEqual(validate_dataset.strip_thinking_blocks(cleaned_stray[0]["messages"][2]["content"]), "")
        self.assertTrue(validate_dataset.has_closed_nonempty_think_block(cleaned_stray[0]["messages"][4]["content"]))
        self.assertEqual(validate_dataset.strip_thinking_blocks(cleaned_stray[0]["messages"][4]["content"]), "")
        self.assertNotIn("Drawing the memory layout", cleaned_stray[0]["messages"][4]["content"])

        # `_build_tool_call_think_block` edge cases: nested malformed tags, Unicode `İ` offsets,
        # stringified JSON args, empty/missing title/kind/phase_id, and parallel duplicate tool names.
        nested_raw = generate_synthetic._build_tool_call_think_block(
            "<think>\nKeep </<think>think> exact plan.\n</think>\nStray prose.",
            [{"type": "function", "function": {"name": "get_concept_state", "arguments": {"concept_query": "tlb"}}}],
            phase_id="concreteTrace",
        )
        self.assertEqual(nested_raw, "<think>\nKeep exact plan.\n</think>")
        self.assertTrue(validate_dataset.has_closed_nonempty_think_block(nested_raw))

        nested_title = generate_synthetic._build_tool_call_think_block(
            "",
            [{
                "type": "function",
                "function": {
                    "name": "emit_visual_artifact",
                    "arguments": {"kind": "mermaid", "title": "TLB </<think>think> Flow", "body": "A-->B"},
                },
            }],
            phase_id="concreteTrace",
        )
        self.assertTrue(validate_dataset.has_closed_nonempty_think_block(nested_title), nested_title)
        self.assertEqual(validate_dataset.strip_thinking_blocks(nested_title), "")
        self.assertIn("TLB Flow", nested_title)

        unicode_i_dotted = generate_synthetic._build_tool_call_think_block(
            "İİİ<think>\nKeep exact first word cleanly.\n</think>\nStray visible text.",
            [{"type": "function", "function": {"name": "get_concept_state", "arguments": {"concept_query": "tlb"}}}],
            phase_id="concreteTrace",
        )
        self.assertEqual(unicode_i_dotted, "<think>\nKeep exact first word cleanly.\n</think>")

        stringified_args = generate_synthetic._build_tool_call_think_block(
            "",
            [{
                "type": "function",
                "function": {
                    "name": "emit_visual_artifact",
                    "arguments": json.dumps({"kind": "mermaid", "title": "TLB Map", "body": "A-->B"}),
                },
            }],
            phase_id="repairMisconception",
        )
        self.assertTrue(validate_dataset.has_closed_nonempty_think_block(stringified_args))
        self.assertIn("mermaid", stringified_args)
        self.assertIn("TLB Map", stringified_args)

        missing_fields = generate_synthetic._build_tool_call_think_block(
            "",
            [{"type": "function", "function": {"name": "emit_visual_artifact", "arguments": {}}}],
            phase_id="",
        )
        self.assertTrue(validate_dataset.has_closed_nonempty_think_block(missing_fields))
        self.assertEqual(validate_dataset.strip_thinking_blocks(missing_fields), "")
        self.assertNotIn("  ", missing_fields)
        self.assertIn("structured visual to ground this turn", missing_fields)
        missing_inner = missing_fields.split("</think>", 1)[0].replace("<think>", "").strip()
        self.assertLessEqual(len(missing_inner.split()), 18)

        parallel_dup = generate_synthetic._build_tool_call_think_block(
            "",
            [
                {"type": "function", "function": {"name": "search_study_sources", "arguments": {"query": "tlb"}}},
                {"type": "function", "function": {"name": "search_study_sources", "arguments": {"query": "page table"}}},
            ],
            phase_id="concreteTrace",
        )
        self.assertTrue(validate_dataset.has_closed_nonempty_think_block(parallel_dup))
        self.assertIn("search_study_sources", parallel_dup)
        self.assertNotIn("the required tool", parallel_dup)

    def test_focus_modes_dry_run_anti_forgetting_and_prejudge_think_gates(self) -> None:
        self.assertEqual(generate_synthetic.validate_prompt_and_tool_contracts(), [])

        # 1. `--focus enabled-thinking` dry-run: 100% enabled:true across required phases!
        proc_ethink = subprocess.run(
            [
                sys.executable,
                str(TRAINING_DIR / "generate_synthetic.py"),
                "--dry-run",
                "--focus",
                "enabled-thinking",
                "--count",
                "33",
                "--json",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc_ethink.returncode, 0, f"stderr: {proc_ethink.stderr}")
        payload_ethink = json.loads(proc_ethink.stdout)
        self.assertEqual(payload_ethink["focus"], "enabled-thinking")
        self.assertTrue(payload_ethink["prompt_contracts_valid"])
        plan_et = payload_ethink["plan"]
        self.assertEqual(plan_et["total_scenarios"], 33)
        self.assertEqual(plan_et["thinking_enabled_scenarios"], 33)
        self.assertEqual(plan_et["anti_forgetting_scenarios"], 0)
        for req_phase in ("diagnosePrior", "repairMisconception", "concreteTrace", "hintLadder", "transferChallenge"):
            self.assertIn(req_phase, plan_et["starting_phases"])
        self.assertIn("3", plan_et["hint_rungs"])
        self.assertIn("4", plan_et["hint_rungs"])

        # Double-check every planned scenario's compiled Turn Context literally has `enabled: true`
        ethink_scenarios = generate_synthetic.build_scenario_plan(total_count=33, seed=42, focus="enabled-thinking")
        for scen in ethink_scenarios:
            compiled, _, _, thinking = generate_synthetic._build_runtime_turn_state(scen, 0, 1, user_message="Help me.")
            self.assertTrue(thinking["enabled"], f"{scen.scenario_id} ({scen.starting_phase}) must have thinking enabled")
            self.assertIn("### Thinking Budget\nenabled: true", compiled)

        # 2. `--focus anti-forgetting` dry-run: 100% direct STEM/coding Q&A, 0 thinking-enabled!
        proc_af = subprocess.run(
            [
                sys.executable,
                str(TRAINING_DIR / "generate_synthetic.py"),
                "--dry-run",
                "--focus",
                "anti-forgetting",
                "--count",
                "20",
                "--json",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc_af.returncode, 0, f"stderr: {proc_af.stderr}")
        payload_af = json.loads(proc_af.stdout)
        self.assertEqual(payload_af["focus"], "anti-forgetting")
        self.assertTrue(payload_af["prompt_contracts_valid"])
        self.assertEqual(payload_af["plan"]["total_scenarios"], 20)
        self.assertEqual(payload_af["plan"]["anti_forgetting_scenarios"], 20)
        self.assertEqual(payload_af["plan"]["thinking_enabled_scenarios"], 0)
        self.assertEqual(payload_af["plan"]["slices"], {"anti_forgetting": 20})

        # 3. End-to-end mock anti-forgetting Q&A run: zero tools, enable_thinking=False, passes strict validate_record!
        af_scenario = generate_synthetic.build_scenario_plan(total_count=5, seed=42, focus="anti-forgetting")[0]

        class MockAntiForgettingClient:
            supports_thinking_toggle = True

            def __init__(self) -> None:
                self.calls: List[Dict[str, Any]] = []

            def chat(
                self,
                *,
                model: str,
                messages: List[Dict[str, Any]],
                tools: Any = None,
                enable_thinking: bool = False,
                **kwargs: Any,
            ) -> Dict[str, Any]:
                self.calls.append({"model": model, "tools": tools, "enable_thinking": enable_thinking})
                if model == generate_synthetic.DEFAULT_JUDGE_MODEL:
                    return {
                        "role": "assistant",
                        "content": json.dumps({
                            "technical_accuracy": 5,
                            "conciseness_and_clarity": 5,
                            "plain_text_final_answer": 5,
                            "no_unrequested_scaffolding": 5,
                            "pass": True,
                            "fatal_flaws": [],
                        }),
                    }
                if len(self.calls) == 1:
                    return {"role": "assistant", "content": "Compute 3^12 mod 13 using Fermat's little theorem. State the exact integer."}
                return {"role": "assistant", "content": "By Fermat's little theorem, since 13 is prime and gcd(3, 13) = 1, 3^12 = 1 (mod 13). Final answer: 1."}

        af_client = MockAntiForgettingClient()
        af_record = generate_synthetic.run_roleplay_dialogue(
            af_scenario,
            af_client,
            generator_model=generate_synthetic.DEFAULT_GENERATOR_MODEL,
            judge_model=generate_synthetic.DEFAULT_JUDGE_MODEL,
            verify_code=False,
        )
        self.assertIsNotNone(af_record)
        assert af_record is not None
        self.assertNotIn("tools", af_record)
        self.assertEqual(af_record["metadata"]["slice"], "anti_forgetting")
        self.assertTrue(all(c["tools"] is None and c["enable_thinking"] is False for c in af_client.calls))
        self.assertNotIn("<endymion_turn_context>", af_record["messages"][1]["content"])
        af_issues, *_ = validate_dataset.validate_record(
            validate_dataset.LoadedRecord("train", "mem", 1, af_record),
            strict_provenance=True,
            strict_tools=True,
        )
        self.assertEqual(af_issues, [])

        # 4. Pre-judge gate in `judge_and_finalize_dialogue` rejects BOTH `missing_think_block_when_enabled`
        #    and `unexpected_think_block_when_disabled` BEFORE calling 27B judge!
        class NeverCalledJudge:
            def chat(self, **kwargs: Any) -> Dict[str, Any]:
                raise AssertionError("27B judge must NOT be called when thinking budget contract fails")

        diag_scen = ethink_scenarios[0]  # diagnosePrior -> enabled: true, non-visual
        diag_sys = {"role": "system", "content": generate_synthetic._build_tutor_system_prompt(diag_scen)}
        diag_user = {
            "role": "user",
            "content": generate_synthetic._build_runtime_turn_state(diag_scen, 0, 1, user_message="I have a rough hunch.")[0],
        }
        stats_missing_think: Dict[str, int] = {}
        res_missing = generate_synthetic.judge_and_finalize_dialogue(
            diag_scen,
            [diag_sys, diag_user, {"role": "assistant", "content": "What makes you think that happens first?"}],
            NeverCalledJudge(),
            generator_model=generate_synthetic.DEFAULT_GENERATOR_MODEL,
            judge_model=generate_synthetic.DEFAULT_JUDGE_MODEL,
            verify_code=False,
            rejection_stats=stats_missing_think,
        )
        self.assertIsNone(res_missing)
        self.assertEqual(stats_missing_think.get("missing_think_block_when_enabled"), 1)

        warmup_scen = generate_synthetic.ScenarioSpec(
            scenario_id="prejudge-warmup-nothink",
            slice_name="deep_cs",
            pillar_or_domain="os_and_virtual_memory",
            topic="TLB misses",
            anchor_domains=["Cooking", "Music/Audio"],
            learner_profile=dict(generate_synthetic.LEARNER_PROFILES[0], anchor_domains=["Cooking", "Music/Audio"]),
            target_turns=2,
            scenario_directive="Warm-up.",
            starting_phase="warmUpReview",
        )
        warmup_sys = {"role": "system", "content": generate_synthetic._build_tutor_system_prompt(warmup_scen)}
        warmup_user = {
            "role": "user",
            "content": generate_synthetic._build_runtime_turn_state(warmup_scen, 0, 1, user_message="Ready.")[0],
        }
        stats_unexpected_think: Dict[str, int] = {}
        res_unexpected = generate_synthetic.judge_and_finalize_dialogue(
            warmup_scen,
            [warmup_sys, warmup_user, {"role": "assistant", "content": "<think>Sneaky think.</think>\nWhat does the TLB store?"}],
            NeverCalledJudge(),
            generator_model=generate_synthetic.DEFAULT_GENERATOR_MODEL,
            judge_model=generate_synthetic.DEFAULT_JUDGE_MODEL,
            verify_code=False,
            rejection_stats=stats_unexpected_think,
        )
        self.assertIsNone(res_unexpected)
        self.assertEqual(stats_unexpected_think.get("unexpected_think_block_when_disabled"), 1)


class TestFuseQuantizeVerify(unittest.TestCase):
    """Test high-precision fuse safety guards, --dry-run commands, and Python-vs-Swift parity checks."""

    def test_dry_run_9b_8bit_and_4b_bf16_plans_use_resolved_path_and_temperature_zero(self) -> None:
        proc_9b = subprocess.run(
            [
                sys.executable,
                str(TRAINING_DIR / "fuse_quantize_verify.py"),
                "--model",
                "mlx-community/Qwen3.5-9B-8bit",
                "--adapter-path",
                "runs/qwen35-9b-8bit-lora",
                "--fused-dir",
                "output/qwen35-9b-fused",
                "--quantized-dir",
                "output/qwen35-9b-4bit",
                "--q-bits",
                "4",
                "--dry-run",
                "--json",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc_9b.returncode, 0, f"stderr: {proc_9b.stderr}")
        plan_9b = json.loads(proc_9b.stdout)["plan"]
        self.assertTrue(plan_9b["dequantize_on_fuse"])
        self.assertIn("--dequantize", plan_9b["commands"]["stage1_fuse"])
        self.assertIn("--q-bits", plan_9b["commands"]["stage2_quantize"])
        self.assertIn("4", plan_9b["commands"]["stage2_quantize"])
        self.assertIn("--temp", plan_9b["commands"]["stage3_python_parity"])
        self.assertIn("0.0", plan_9b["commands"]["stage3_python_parity"])

        swift_cmd = plan_9b["commands"]["stage3_swift_parity"]
        self.assertIn("smoke", swift_cmd)
        self.assertIn("--temperature", swift_cmd)
        self.assertIn("0.0", swift_cmd)
        model_flag_idx = swift_cmd.index("--model")
        self.assertTrue(Path(swift_cmd[model_flag_idx + 1]).is_absolute())

        proc_4b = subprocess.run(
            [
                sys.executable,
                str(TRAINING_DIR / "fuse_quantize_verify.py"),
                "--model",
                "Qwen/Qwen3.5-4B",
                "--adapter-path",
                "runs/qwen35-4b-bf16-lora",
                "--fused-dir",
                "output/qwen35-4b-fused",
                "--quantized-dir",
                "output/qwen35-4b-mixed",
                "--quant-predicate",
                "mixed_4_6",
                "--dry-run",
                "--json",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc_4b.returncode, 0, f"stderr: {proc_4b.stderr}")
        plan_4b = json.loads(proc_4b.stdout)["plan"]
        self.assertFalse(plan_4b["dequantize_on_fuse"])
        self.assertNotIn("--dequantize", plan_4b["commands"]["stage1_fuse"])
        self.assertIn("mixed_4_6", plan_4b["commands"]["stage2_quantize"])

    def test_refuses_all_4bit_variants_and_allows_explicit_override(self) -> None:
        # 1. Model ID heuristics including oQ4e, INT4, mxfp4, nf4, 4bit
        for model_name in (
            "mlx-community/Qwen3.5-9B-MLX-4bit",
            "mlx-community/Qwen3.5-9B-oQ4e",
            "org/Qwen3.5-9B-INT4",
            "org/Qwen3.5-9B-mxfp4",
            "org/Qwen3.5-9B-nf4",
        ):
            with contextlib.redirect_stderr(io.StringIO()):
                rc = fuse_quantize_verify.main([
                    "--model",
                    model_name,
                    "--adapter-path",
                    "runs/bad",
                    "--fused-dir",
                    "output/fused",
                    "--quantized-dir",
                    "output/quant",
                    "--dry-run",
                ])
            self.assertNotEqual(rc, 0, f"Expected 4-bit model '{model_name}' to be refused")

        # 2. Local config.json variants: quantization.bits=4, load_in_4bit=True, w_bit=4, and name fallback!
        with tempfile.TemporaryDirectory() as tmp:
            config_cases = [
                ("bits4_dir", {"model_type": "qwen3_5", "quantization": {"bits": 4, "group_size": 64}}),
                ("bnb_load_in_4bit", {"model_type": "qwen3_5", "quantization_config": {"load_in_4bit": True}}),
                ("awq_wbit4", {"model_type": "qwen3_5", "quantization_config": {"w_bit": 4}}),
                ("Qwen3.5-9B-oQ4e", {"model_type": "qwen3_5"}),  # empty quant in config, caught by folder name fallback!
            ]
            for folder_name, cfg_obj in config_cases:
                local_dir = Path(tmp) / folder_name
                local_dir.mkdir()
                (local_dir / "config.json").write_text(json.dumps(cfg_obj), encoding="utf-8")
                with contextlib.redirect_stderr(io.StringIO()):
                    rc_local = fuse_quantize_verify.main([
                        "--model",
                        str(local_dir),
                        "--adapter-path",
                        "runs/test",
                        "--fused-dir",
                        "output/fused",
                        "--quantized-dir",
                        "output/quant",
                        "--dry-run",
                    ])
                self.assertNotEqual(rc_local, 0, f"Expected local 4-bit dir '{folder_name}' to be refused")

            # 3. Explicit --allow-4bit-fuse override succeeds with warning
            override_buf = io.StringIO()
            with contextlib.redirect_stdout(override_buf):
                rc_override = fuse_quantize_verify.main([
                    "--model",
                    str(Path(tmp) / "bnb_load_in_4bit"),
                    "--adapter-path",
                    "runs/test",
                    "--fused-dir",
                    "output/fused",
                    "--quantized-dir",
                    "output/quant",
                    "--allow-4bit-fuse",
                    "--dry-run",
                    "--json",
                ])
            self.assertEqual(rc_override, 0)
            override_payload = json.loads(override_buf.getvalue())
            self.assertTrue(
                any("OVERRIDE ACTIVE" in w for w in override_payload["plan"]["warnings"])
            )

    def test_output_extractors_and_parity_comparator(self) -> None:
        raw_python = (
            "==========\n"
            "CPU cache false sharing happens when two cores modify independent variables on the same 64-byte cache line.\n"
            "Hardware coherence keeps values valid, so it slows execution without corrupting data.\n"
            "==========\n"
            "Prompt: 42 tokens, 512.0 tokens-per-sec\n"
            "Generation: 31 tokens, 44.2 tokens-per-sec\n"
            "Peak memory: 5.512 GB\n"
        )
        raw_swift = (
            "CPU cache false sharing happens when two cores modify independent variables on the same 64-byte cache line.\n"
            "Hardware coherence keeps values valid, so it slows execution without corrupting data.\n\n"
            "=== Endymion Smoke Telemetry ===\n"
            "Model:             output/qwen35-9b-4bit\n"
            "Peak Metal Mem:    5640.0 MiB\n"
        )
        py_clean = fuse_quantize_verify.extract_mlx_lm_generation(raw_python)
        sw_clean = fuse_quantize_verify.extract_endymion_cli_generation(raw_swift)

        parity_ok = fuse_quantize_verify.evaluate_generation_parity(py_clean, sw_clean)
        self.assertTrue(parity_ok.passed)
        self.assertTrue(parity_ok.exact_match)
        self.assertAlmostEqual(parity_ok.sequence_similarity, 1.0)

        garbled = "cache line cache line cache line " * 12
        parity_bad = fuse_quantize_verify.evaluate_generation_parity(py_clean, garbled)
        self.assertFalse(parity_bad.passed)
        self.assertTrue(parity_bad.swift_degenerate)


if __name__ == "__main__":
    unittest.main()
