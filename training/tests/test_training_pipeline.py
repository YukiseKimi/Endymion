"""Comprehensive headless unit tests for Endymion's Milestone 6 training toolkit.

Runs with macOS system Python (`/usr/bin/python3 -m unittest discover -s training/tests -v`)
with zero GPU, zero model weights, and zero network calls.
"""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from typing import Any, Dict, List

import yaml

TRAINING_DIR = Path(__file__).resolve().parent.parent
CONFIGS_DIR = TRAINING_DIR / "configs"

if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

import fuse_quantize_verify  # noqa: E402
import generate_synthetic  # noqa: E402
import inspect_qwen35_keys  # noqa: E402
import validate_dataset  # noqa: E402


def _make_synthetic_qwen35_weight_map(num_layers: int = 8) -> Dict[str, str]:
    """Create a realistic Qwen 3.5 hybrid 3:1 (Gated DeltaNet + full attention) weight map."""
    weight_map: Dict[str, str] = {
        "language_model.model.embed_tokens.weight": "model-00001-of-00002.safetensors",
        "language_model.model.norm.weight": "model-00002-of-00002.safetensors",
        "language_model.lm_head.weight": "model-00002-of-00002.safetensors",
        # Auxiliary vision & MTP towers that should be ignored by text decoder inspection
        "visual.blocks.0.attn.qkv.weight": "model-00001-of-00002.safetensors",
        "mtp.fc.weight": "model-00002-of-00002.safetensors",
    }

    for idx in range(num_layers):
        prefix = f"language_model.model.layers.{idx}"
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


def _write_synthetic_safetensors(path: Path, tensors: Dict[str, List[int]]) -> None:
    """Write a minimal valid `.safetensors` binary file with real header metadata and tiny payload."""
    header: Dict[str, Any] = {"__metadata__": {"format": "mlx"}}
    offset = 0
    for name, shape in tensors.items():
        # Store 4 bytes per tensor (just a valid header + minimal file length; we never read payloads)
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
    is_gold: bool = False,
    extra_user_suffix: str = "",
    assistant_reply: str | None = None,
    phase: str = "intuition_and_anchor",
    with_visual_tool: bool = True,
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
                "content": json.dumps({"rendered": True}),
            },
        ])
    messages.append({"role": "assistant", "content": reply, "phase": phase})

    rec: Dict[str, Any] = {
        "messages": messages,
        "metadata": {
            "license": "Apache-2.0",
            "source": "endymion_gold_session" if is_gold else "qwen35_selfplay",
            "generator_model": "mlx-community/Qwen3.5-35B-A3B-6bit",
            "judge_model": "mlx-community/Qwen3.5-27B-8bit",
            "is_gold": is_gold,
        },
    }
    return rec


class TestTrainingConfigs(unittest.TestCase):
    """Verify pyproject.toml and all training YAML configs enforce Milestone 6 invariants."""

    def test_pyproject_metadata_and_dependencies(self) -> None:
        pyproject_text = (TRAINING_DIR / "pyproject.toml").read_text(encoding="utf-8")
        self.assertIn('requires-python = ">=3.11"', pyproject_text)
        self.assertIn("Apache-2.0", pyproject_text)
        self.assertIn("mlx-lm", pyproject_text)
        self.assertIn("pyyaml", pyproject_text)

    def test_all_yaml_configs_enforce_qwen35_safety_invariants(self) -> None:
        expected_configs = (
            "qwen35_9b_m1max_8bit.yaml",
            "qwen35_9b_m1max_dora_bakeoff.yaml",
            "qwen35_4b_m1max_bf16.yaml",
        )
        for filename in expected_configs:
            path = CONFIGS_DIR / filename
            self.assertTrue(path.is_file(), f"Missing config file: {path}")
            cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
            self.assertIsInstance(cfg, dict)

            # Universal Milestone 6 safety invariants
            self.assertTrue(cfg["mask_prompt"], f"{filename}: mask_prompt must be true")
            self.assertTrue(cfg["grad_checkpoint"], f"{filename}: grad_checkpoint must be true")
            self.assertEqual(cfg["num_layers"], -1, f"{filename}: must adapt all layers (-1)")
            self.assertEqual(cfg["max_seq_length"], 4096, f"{filename}: expected stage-1 max_seq_length=4096")
            self.assertEqual(cfg["save_every"], 100, f"{filename}: save_every must be 100")

            # Must NOT train on a 4-bit base on M1 Max 64 GB
            precision = fuse_quantize_verify.detect_base_model_precision(cfg["model"])
            self.assertFalse(
                precision.is_low_bit_4_or_less,
                f"{filename}: base model '{cfg['model']}' must not be <=4-bit on M1 Max",
            )

            # LoRA/DoRA hyperparameter guardrails (never unstable default scale: 20.0)
            lora = cfg["lora_parameters"]
            self.assertEqual(lora["rank"], 16, f"{filename}: rank must be 16")
            self.assertEqual(float(lora["scale"]), 16.0, f"{filename}: scale must be 16.0 (never default 20.0)")
            self.assertNotEqual(float(lora["scale"]), 20.0)
            self.assertAlmostEqual(float(lora["dropout"]), 0.05, places=6)

            # Must cover ALL 3 projection families (Gated DeltaNet + full attention + MLP)
            keys = set(lora["keys"])
            self.assertTrue(any(k.startswith("linear_attn.") for k in keys), f"{filename}: missing Gated DeltaNet keys")
            self.assertTrue(any(k.startswith("self_attn.") for k in keys), f"{filename}: missing full-attention keys")
            self.assertTrue(any(k.startswith("mlp.") for k in keys), f"{filename}: missing MLP keys")

            # Cosine LR schedule with 5% warmup
            sched = cfg["lr_schedule"]
            self.assertEqual(sched["name"], "cosine_decay")
            self.assertEqual(sched["warmup"], int(cfg["iters"] * 0.05))
            self.assertAlmostEqual(float(sched["arguments"][0]), float(cfg["learning_rate"]))
            self.assertEqual(int(sched["arguments"][1]), int(cfg["iters"] - sched["warmup"]))

    def test_specific_model_configs_match_plan(self) -> None:
        cfg_9b = yaml.safe_load((CONFIGS_DIR / "qwen35_9b_m1max_8bit.yaml").read_text(encoding="utf-8"))
        self.assertEqual(cfg_9b["model"], "mlx-community/Qwen3.5-9B-8bit")
        self.assertEqual(cfg_9b["fine_tune_type"], "lora")
        self.assertEqual(cfg_9b["batch_size"], 1)
        self.assertEqual(cfg_9b["grad_accumulation_steps"], 4)
        self.assertAlmostEqual(float(cfg_9b["learning_rate"]), 5.0e-5)
        self.assertEqual(cfg_9b["iters"], 1000)

        cfg_dora = yaml.safe_load((CONFIGS_DIR / "qwen35_9b_m1max_dora_bakeoff.yaml").read_text(encoding="utf-8"))
        self.assertEqual(cfg_dora["model"], "mlx-community/Qwen3.5-9B-8bit")
        self.assertEqual(cfg_dora["fine_tune_type"], "dora")
        self.assertEqual(cfg_dora["iters"], 200)
        self.assertEqual(cfg_dora["batch_size"], 1)
        self.assertEqual(cfg_dora["grad_accumulation_steps"], 4)

        cfg_4b = yaml.safe_load((CONFIGS_DIR / "qwen35_4b_m1max_bf16.yaml").read_text(encoding="utf-8"))
        self.assertEqual(cfg_4b["model"], "Qwen/Qwen3.5-4B")
        self.assertEqual(cfg_4b["fine_tune_type"], "lora")
        self.assertEqual(cfg_4b["batch_size"], 2)
        self.assertEqual(cfg_4b["grad_accumulation_steps"], 2)
        self.assertAlmostEqual(float(cfg_4b["learning_rate"]), 8.0e-5)
        self.assertEqual(cfg_4b["iters"], 1000)


class TestInspectQwen35Keys(unittest.TestCase):
    """Test zero-GPU Qwen 3.5 key inspection against synthetic index.json and binary .safetensors."""

    def test_repo_configs_pass_against_synthetic_qwen35_index(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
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
            self.assertEqual(len(report.gated_deltanet_layer_indices), 6)  # 3/4 hybrid ratio
            self.assertEqual(len(report.full_attention_layer_indices), 2)  # 1/4 hybrid ratio
            self.assertEqual(report.quantization_bits, 8)
            self.assertNotIn("linear_attn.conv1d", report.gated_deltanet_keys)
            self.assertNotIn("self_attn.q_norm", report.full_attention_keys)

            for cfg_name in (
                "qwen35_9b_m1max_8bit.yaml",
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

    def test_fails_on_unknown_key_or_default_scale_20(self) -> None:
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


class TestValidateDataset(unittest.TestCase):
    """Test schema, provenance, cognitive load, hint ladder, dual coding, leakage, splits & code sandbox."""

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

    def test_rejects_closed_api_provenance_and_enforces_strict_provenance(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            contaminated = Path(tmp) / "contaminated.jsonl"
            rec_claude = _valid_tutor_record("Raft leader election")
            rec_claude["metadata"]["generator_model"] = "claude-3-5-sonnet-20241022"
            rec_gpt = _valid_tutor_record("B+ tree splits")
            rec_gpt["metadata"]["source"] = "distilled_from_gpt-4o"
            rec_missing = {"messages": _valid_tutor_record("TCP slow start")["messages"]}

            contaminated.write_text(
                "\n".join(json.dumps(r) for r in (rec_claude, rec_gpt, rec_missing)) + "\n",
                encoding="utf-8",
            )

            # Even WITHOUT --strict-provenance, closed-API contamination MUST be rejected.
            summary_relaxed, _ = validate_dataset.validate_dataset(
                [(contaminated, "train", False)],
                strict_provenance=False,
            )
            self.assertFalse(summary_relaxed.passed)
            closed_issues = [i for i in summary_relaxed.issues if i.code == "closed_api_contamination"]
            self.assertEqual(len(closed_issues), 2)

            # WITH --strict-provenance, missing license/source also fails.
            summary_strict, _ = validate_dataset.validate_dataset(
                [(contaminated, "train", False)],
                strict_provenance=True,
            )
            codes = {i.code for i in summary_strict.issues}
            self.assertIn("missing_license", codes)
            self.assertIn("missing_source", codes)

            # Gold export from Swift MemoryStore (messages-only) passes when loaded via force_gold=True.
            gold_path = Path(tmp) / "gold_export.jsonl"
            gold_path.write_text(json.dumps(rec_missing) + "\n", encoding="utf-8")
            summary_gold, valid_gold = validate_dataset.validate_dataset(
                [(gold_path, "gold_0", True)],
                strict_provenance=True,
            )
            self.assertTrue(summary_gold.passed, f"Gold export should pass: {summary_gold.issues}")
            self.assertEqual(summary_gold.gold_records, 1)
            self.assertEqual(len(valid_gold), 1)

    def test_word_ceiling_rejects_infodump_but_ignores_think_and_fenced_code(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # 1. Info-dump prose (150 words) fails max_words=60
            infodump_prose = " ".join(["explanation"] * 150) + "?"
            rec_bad = _valid_tutor_record("WAL recovery", assistant_reply=infodump_prose)

            # 2. Concise prose (~25 words) + huge <think> (200 words) + huge fenced C & ~~~python blocks (200 words)
            #    MUST PASS max_words=60!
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

            p_bad = Path(tmp) / "infodump.jsonl"
            p_ok = Path(tmp) / "concise.jsonl"
            p_bad.write_text(json.dumps(rec_bad) + "\n", encoding="utf-8")
            p_ok.write_text(json.dumps(rec_ok) + "\n", encoding="utf-8")

            s_bad, _ = validate_dataset.validate_dataset([(p_bad, "train", False)], max_words=60)
            self.assertFalse(s_bad.passed)
            self.assertIn("word_ceiling_exceeded", {i.code for i in s_bad.issues})

            s_ok, _ = validate_dataset.validate_dataset([(p_ok, "train", False)], max_words=60)
            self.assertTrue(s_ok.passed, f"Expected think+code to be excluded from word cap: {s_ok.issues}")

    def test_hint_ladder_spoiler_and_dual_coding_gates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # Rung 1 spoiler -> FAIL
            rec_spoiler = {
                "messages": [
                    {"role": "user", "content": "I think offset is 4. [phase: hint_ladder, hint_rung: 1]"},
                    {"role": "assistant", "content": "Not quite — the final answer is 8 because int64_t is 8 bytes."},
                ],
                "metadata": {"license": "Apache-2.0", "source": "qwen35_selfplay"},
            }
            # Rung 4 worked solution WITH transfer check -> PASS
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
            # Core explanation phase without visual artifact -> FAIL
            rec_no_visual = _valid_tutor_record(
                "Virtual memory paging",
                phase="concrete_trace",
                with_visual_tool=False,
                assistant_reply="A page table maps virtual page numbers to physical frames. What happens on a TLB miss?",
            )

            p1 = Path(tmp) / "spoiler.jsonl"
            p2 = Path(tmp) / "rung4.jsonl"
            p3 = Path(tmp) / "novis.jsonl"
            p1.write_text(json.dumps(rec_spoiler) + "\n", encoding="utf-8")
            p2.write_text(json.dumps(rec_rung4_ok) + "\n", encoding="utf-8")
            p3.write_text(json.dumps(rec_no_visual) + "\n", encoding="utf-8")

            s1, _ = validate_dataset.validate_dataset([(p1, "train", False)], strict_provenance=True)
            self.assertIn("hint_ladder_spoiler", {i.code for i in s1.issues})

            s2, _ = validate_dataset.validate_dataset([(p2, "train", False)], strict_provenance=True)
            self.assertTrue(s2.passed, f"Rung 4 with transfer check should pass: {s2.issues}")

            s3, _ = validate_dataset.validate_dataset([(p3, "train", False)], strict_provenance=True)
            self.assertIn("missing_dual_coding_artifact", {i.code for i in s3.issues})

    def test_detects_exact_and_near_duplicate_split_leakage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base_rec = _valid_tutor_record("MESI cache coherence protocol")
            near_dup_rec = _valid_tutor_record(
                "MESI cache coherence protocol",
                assistant_reply=(
                    "Think of a 64-byte cache line like one shared sticky note holding two counters for "
                    "MESI cache coherence protocol. Even when two CPU cores edit different fields, coherence "
                    "ping-pongs the whole line, slowing throughput without corrupting data (unlike a race). "
                    "Where do two adjacent `int64_t` fields land?"
                ),
            )
            distinct_rec = _valid_tutor_record("B+ tree leaf splitting and page fanout")

            train_p = Path(tmp) / "train.jsonl"
            valid_p = Path(tmp) / "valid.jsonl"
            test_p = Path(tmp) / "test.jsonl"

            train_p.write_text(json.dumps(base_rec) + "\n", encoding="utf-8")
            valid_p.write_text(json.dumps(base_rec) + "\n", encoding="utf-8")  # exact leak
            test_p.write_text(json.dumps(near_dup_rec) + "\n" + json.dumps(distinct_rec) + "\n", encoding="utf-8")

            summary, _ = validate_dataset.validate_dataset(
                [(train_p, "train", False), (valid_p, "valid", False), (test_p, "test", False)],
                near_dup_threshold=0.75,
            )
            self.assertFalse(summary.passed)
            self.assertGreaterEqual(summary.exact_leakage_pairs, 1)
            codes = {i.code for i in summary.issues}
            self.assertIn("exact_split_leakage", codes)
            self.assertTrue(
                "prompt_split_leakage" in codes or "near_duplicate_split_leakage" in codes,
                f"Expected near/prompt leakage error in {codes}",
            )

    def test_prepare_splits_2x_gold_upsampling_and_length_bucketing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            raw_syn = Path(tmp) / "synthetic.jsonl"
            raw_gold = Path(tmp) / "gold.jsonl"
            out_dir = Path(tmp) / "prepared"

            # Create 12 synthetic records of varying lengths + 4 distinct Gold sessions
            syn_records: List[Dict[str, Any]] = []
            for i in range(12):
                # Vary code block size so records span multiple token-length buckets while prose stays concise
                code_lines = "\n".join(f"# trace step {j} for topic {i}" for j in range((i % 4) * 35 + 2))
                reply = (
                    f"Concrete trace for topic number {i}: keep each invariant small.\n"
                    f"```python\n{code_lines}\n```\n"
                    f"What changes at step {i + 1}?"
                )
                syn_records.append(_valid_tutor_record(f"Unique CS topic #{i}", assistant_reply=reply))

            # Add one duplicate and one contaminated record to confirm --drop-invalid + dedup
            syn_records.append(syn_records[0])
            bad_rec = _valid_tutor_record("Bad closed record")
            bad_rec["metadata"]["source"] = "openai_gpt4"
            syn_records.append(bad_rec)

            gold_records = [
                {"messages": _valid_tutor_record(f"Gold real study session #{g}", is_gold=True)["messages"]}
                for g in range(5)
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
                    "--output-dir",
                    str(out_dir),
                    "--seed",
                    "42",
                    "--json",
                ])
            self.assertEqual(rc, 0)
            cli_payload = json.loads(out_buf.getvalue())
            # Confirm the contaminated openai_gpt4 record was caught and dropped!
            self.assertEqual(cli_payload["validation"]["invalid_records"], 1)
            self.assertTrue(
                any(i["code"] == "closed_api_contamination" for i in cli_payload["validation"]["issues"])
            )

            manifest = json.loads((out_dir / "dataset_manifest.json").read_text(encoding="utf-8"))
            train_info = manifest["splits"]["train"]
            self.assertGreater(train_info["unique_gold_count"], 0)
            self.assertEqual(train_info["upsampled_gold_count"], train_info["unique_gold_count"] * 2)

            # Verify output JSONL lines contain ONLY clean mlx-lm fields (no metadata leakage)
            train_lines = [
                json.loads(line)
                for line in (out_dir / "train.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(len(train_lines), train_info["count"])
            for obj in train_lines:
                self.assertEqual(set(obj.keys()), {"messages"})

            # Verify ascending length-bucket ordering in train.jsonl
            est_lengths = [validate_dataset.estimate_token_length(obj) for obj in train_lines]
            self.assertEqual(est_lengths, sorted(est_lengths))

            # Verify ZERO cross-split leakage on the prepared directory!
            recheck_summary, _ = validate_dataset.validate_dataset([
                (out_dir / "train.jsonl", "train", False),
                (out_dir / "valid.jsonl", "valid", False),
                (out_dir / "test.jsonl", "test", False),
            ])
            self.assertTrue(recheck_summary.passed, f"Prepared splits failed re-validation: {recheck_summary.issues}")
            self.assertEqual(recheck_summary.exact_leakage_pairs, 0)
            self.assertEqual(recheck_summary.near_dup_leakage_pairs, 0)

    def test_verify_code_sandbox_accepts_good_and_rejects_buggy_snippets(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            good_c_record = {
                "messages": [
                    {"role": "user", "content": "Verify struct offset in C."},
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "type": "function",
                                "function": {
                                    "name": "verify_code_snippet",
                                    "arguments": json.dumps({
                                        "language": "c",
                                        "code": (
                                            "#include <stddef.h>\n"
                                            "#include <stdint.h>\n"
                                            "#include <stdio.h>\n"
                                            "struct Counters { int64_t a; int64_t b; };\n"
                                            "int main(void) { printf(\"%zu\\n\", offsetof(struct Counters, b)); return 0; }\n"
                                        ),
                                        "expected_output": "8",
                                    }),
                                },
                            }
                        ],
                    },
                    {"role": "tool", "name": "verify_code_snippet", "content": '{"succeeded":true,"stdout":"8\\n"}'},
                    {
                        "role": "assistant",
                        "content": "Verified: `b` starts at byte offset 8, inside the same 64-byte cache line. How much padding separates them?",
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

            p_good = Path(tmp) / "good_code.jsonl"
            p_bad = Path(tmp) / "bad_code.jsonl"
            p_good.write_text(json.dumps(good_c_record) + "\n", encoding="utf-8")
            p_bad.write_text(json.dumps(bad_py_record) + "\n", encoding="utf-8")

            s_good, _ = validate_dataset.validate_dataset(
                [(p_good, "train", False)],
                strict_provenance=True,
                strict_tools=True,
                verify_code=True,
            )
            self.assertTrue(s_good.passed, f"Valid C snippet should pass sandbox: {s_good.issues}")
            self.assertEqual(s_good.code_snippets_verified, 1)
            self.assertEqual(s_good.code_snippets_failed, 0)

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
            # Matches exact JSON produced by Swift MemoryStore.exportGoldSessionsJSONL()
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
            # Unresolved empty-content tool call with NO tool response must still FAIL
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
            # 10 distinct topics plus 4 near-duplicate paraphrases of topic 0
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


class TestGenerateSynthetic(unittest.TestCase):
    """Test Apache 2.0 synthetic generator --dry-run and provenance guardrails."""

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

    def test_refuses_closed_api_models_and_endpoints(self) -> None:
        with contextlib.redirect_stderr(io.StringIO()):
            rc_model = generate_synthetic.main([
                "--dry-run",
                "--generator-model",
                "gpt-4o",
            ])
            self.assertNotEqual(rc_model, 0)

            rc_judge = generate_synthetic.main([
                "--dry-run",
                "--judge-model",
                "claude-3-7-sonnet",
            ])
            self.assertNotEqual(rc_judge, 0)

            rc_host = generate_synthetic.main([
                "--dry-run",
                "--base-url",
                "https://api.openai.com/v1",
            ])
            self.assertNotEqual(rc_host, 0)

    def test_roleplay_dialogue_executes_real_sandbox_tool_and_passes_judge_gate(self) -> None:
        scenario = generate_synthetic.build_scenario_plan(total_count=10, seed=42)[0]
        scenario.target_turns = 4

        class MockLocalClient:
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
                # Simulated learner vs Master Tutor
                sys_prompt = messages[0].get("content", "")
                if "realistic human learner" in sys_prompt:
                    self.learner_calls += 1
                    if self.learner_calls == 1:
                        return {"role": "assistant", "content": "Teach me amortized dynamic array resizing."}
                    return {"role": "assistant", "content": "So doubling copies n elements only once every n pushes? Confidence: 2."}

                self.tutor_calls += 1
                if self.tutor_calls == 1:
                    return {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "type": "function",
                                "function": {
                                    "name": "verify_code_snippet",
                                    "arguments": json.dumps({
                                        "language": "python",
                                        "code": "cap = 1\ncopies = 0\nfor n in range(1, 9):\n    if n > cap:\n        copies += cap\n        cap *= 2\nprint(copies)",
                                        "expected_output": "7",
                                    }),
                                },
                            },
                            {
                                "type": "function",
                                "function": {
                                    "name": "emit_visual_artifact",
                                    "arguments": json.dumps({
                                        "kind": "trace_table",
                                        "title": "Doubling copies",
                                        "body": "| n | cap | copies |\n|---|---|---|\n| 1 | 1 | 0 |\n| 2 | 2 | 1 |",
                                    }),
                                },
                            },
                        ],
                    }
                if self.tutor_calls == 2:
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
            MockLocalClient(),
            generator_model=generate_synthetic.DEFAULT_GENERATOR_MODEL,
            judge_model=generate_synthetic.DEFAULT_JUDGE_MODEL,
            verify_code=True,
        )
        self.assertIsNotNone(record)
        assert record is not None
        self.assertEqual(record["metadata"]["license"], "Apache-2.0")
        self.assertEqual(record["metadata"]["source"], "qwen35_selfplay")
        # Confirm real sandbox output ("7\n") was recorded in the tool turn!
        tool_msgs = [m for m in record["messages"] if m.get("role") == "tool" and m.get("name") == "verify_code_snippet"]
        self.assertEqual(len(tool_msgs), 1)
        tool_payload = json.loads(tool_msgs[0]["content"])
        self.assertTrue(tool_payload["succeeded"])
        self.assertEqual(tool_payload["stdout"].strip(), "7")
        self.assertTrue(tool_payload["expected_output_matched"])


class TestFuseQuantizeVerify(unittest.TestCase):
    """Test high-precision fuse safety guards, --dry-run commands, and Python-vs-Swift parity checks."""

    def test_dry_run_9b_8bit_and_4b_bf16_plans(self) -> None:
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
        data_9b = json.loads(proc_9b.stdout)
        plan_9b = data_9b["plan"]
        self.assertTrue(plan_9b["dequantize_on_fuse"])
        self.assertIn("--de-quantize", plan_9b["commands"]["stage1_fuse"])
        self.assertIn("--q-bits", plan_9b["commands"]["stage2_quantize"])
        self.assertIn("4", plan_9b["commands"]["stage2_quantize"])
        self.assertIn("--temp", plan_9b["commands"]["stage3_python_parity"])
        self.assertIn("0.0", plan_9b["commands"]["stage3_python_parity"])
        self.assertIn("smoke", plan_9b["commands"]["stage3_swift_parity"])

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
        self.assertNotIn("--de-quantize", plan_4b["commands"]["stage1_fuse"])
        self.assertIn("mixed_4_6", plan_4b["commands"]["stage2_quantize"])

    def test_refuses_accidental_4bit_base_fuse_by_default_and_allows_explicit_override(self) -> None:
        # 1. Refused via model ID heuristic
        proc_refuse = subprocess.run(
            [
                sys.executable,
                str(TRAINING_DIR / "fuse_quantize_verify.py"),
                "--model",
                "mlx-community/Qwen3.5-9B-MLX-4bit",
                "--adapter-path",
                "runs/bad",
                "--fused-dir",
                "output/fused",
                "--quantized-dir",
                "output/quant",
                "--dry-run",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(proc_refuse.returncode, 0)
        self.assertIn("REFUSING", proc_refuse.stderr)
        self.assertIn("--allow-4bit-fuse", proc_refuse.stderr)

        # 2. Refused via local config.json even with an innocuous folder name
        with tempfile.TemporaryDirectory() as tmp:
            local_4bit = Path(tmp) / "my_custom_base"
            local_4bit.mkdir()
            (local_4bit / "config.json").write_text(
                json.dumps({"model_type": "qwen3_5", "quantization": {"bits": 4, "group_size": 64}}),
                encoding="utf-8",
            )
            with contextlib.redirect_stderr(io.StringIO()):
                rc_local = fuse_quantize_verify.main([
                    "--model",
                    str(local_4bit),
                    "--adapter-path",
                    "runs/test",
                    "--fused-dir",
                    "output/fused",
                    "--quantized-dir",
                    "output/quant",
                    "--dry-run",
                ])
            self.assertNotEqual(rc_local, 0)

            # 3. Explicit --allow-4bit-fuse override succeeds with warning
            override_buf = io.StringIO()
            with contextlib.redirect_stdout(override_buf):
                rc_override = fuse_quantize_verify.main([
                    "--model",
                    str(local_4bit),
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

        # Degenerate corrupted output (repetition loop) MUST FAIL parity
        garbled = "cache line cache line cache line " * 12
        parity_bad = fuse_quantize_verify.evaluate_generation_parity(py_clean, garbled)
        self.assertFalse(parity_bad.passed)
        self.assertTrue(parity_bad.swift_degenerate)


if __name__ == "__main__":
    unittest.main()
