"""Comprehensive headless unit tests for Endymion's Milestone 6 training toolkit.

Runs with macOS system Python (`/usr/bin/python3 -m unittest discover -s training/tests -v`)
with zero GPU, zero model weights, and zero external network calls.
"""

from __future__ import annotations

import contextlib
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
import unittest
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
            self.assertEqual(cfg["max_seq_length"], 2048, f"{filename}: expected M1 Max safe max_seq_length=2048")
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
        self.assertAlmostEqual(float(cfg_9b["learning_rate"]), 5.0e-5)
        self.assertEqual(cfg_9b["iters"], 1000)

        cfg_lora_bo = yaml.safe_load((CONFIGS_DIR / "qwen35_9b_m1max_lora_bakeoff.yaml").read_text(encoding="utf-8"))
        cfg_dora_bo = yaml.safe_load((CONFIGS_DIR / "qwen35_9b_m1max_dora_bakeoff.yaml").read_text(encoding="utf-8"))
        self.assertEqual(cfg_lora_bo["fine_tune_type"], "lora")
        self.assertEqual(cfg_dora_bo["fine_tune_type"], "dora")
        for shared_key in ("model", "data", "seed", "num_layers", "batch_size", "grad_accumulation_steps", "iters", "steps_per_eval", "learning_rate", "lr_schedule", "lora_parameters"):
            self.assertEqual(cfg_lora_bo[shared_key], cfg_dora_bo[shared_key], f"Bake-off mismatch on {shared_key}")
        self.assertEqual(cfg_dora_bo["iters"], 200)
        self.assertEqual(cfg_dora_bo["lr_schedule"]["warmup"], 10)
        self.assertEqual(cfg_dora_bo["lr_schedule"]["arguments"][1], 190)

        cfg_4b = yaml.safe_load((CONFIGS_DIR / "qwen35_4b_m1max_bf16.yaml").read_text(encoding="utf-8"))
        self.assertEqual(cfg_4b["model"], "Qwen/Qwen3.5-4B")
        self.assertEqual(cfg_4b["fine_tune_type"], "lora")
        self.assertEqual(cfg_4b["batch_size"], 2)
        self.assertEqual(cfg_4b["grad_accumulation_steps"], 2)
        self.assertAlmostEqual(float(cfg_4b["learning_rate"]), 8.0e-5)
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
        self.assertEqual(len(record["tools"]), 8)

        tool_msgs = [m for m in record["messages"] if m.get("role") == "tool" and m.get("name") == "verify_code_snippet"]
        self.assertEqual(len(tool_msgs), 2)
        self.assertEqual(tool_msgs[0]["tool_call_id"], "call_try1")
        self.assertFalse(json.loads(tool_msgs[0]["content"])["succeeded"])
        self.assertEqual(tool_msgs[1]["tool_call_id"], "call_try2")
        self.assertTrue(json.loads(tool_msgs[1]["content"])["succeeded"])
        self.assertEqual(json.loads(tool_msgs[1]["content"])["stdout"].strip(), "7")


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
