#!/usr/bin/env python3
"""Validate Endymion chat JSONL datasets and prepare length-bucketed mlx-lm splits.

Enforces Endymion's Milestone 6 pre-training quality gates:
  1. Schema & role alternation (`system`/`user`/`assistant`/`tool`, valid `tool_calls`).
  2. Apache 2.0 provenance & closed-API contamination guard (unconditionally blocks
     closed-API sources; `--strict-provenance` requires explicit permissive license + source).
  3. Pedagogical quality gates aligned with Swift `TurnComplianceAuditor`:
       - Cognitive-load word ceiling (ignoring `<think>` blocks and fenced code blocks).
       - Hint Ladder rungs 1–3 spoiler guard (allowing worked solutions on rung 4).
       - Dual-coding artifact / `emit_visual_artifact` usage check on core explanation phases.
  4. Exact and near-duplicate leakage detection across `train` / `valid` / `test` splits.
  5. Optional `--verify-code` sandboxed compiler/runner verification (Python, C, Swift)
     with process-group timeout and macOS Seatbelt network/write isolation.
  6. Optional `--prepare-splits` producing clean, length-bucketed `train.jsonl`,
     `valid.jsonl`, `test.jsonl` with 2x Gold-session upsampling (train-only).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import re
import shutil
import signal
import subprocess
import sys
import tempfile
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

# Canonical 8 Endymion tools from Sources/EndymionTools/ToolSchemas.swift
CANONICAL_ENDYMION_TOOLS = frozenset({
    "read_learner_profile",
    "update_learner_preference",
    "get_concept_state",
    "record_learning_event",
    "search_study_sources",
    "emit_visual_artifact",
    "verify_code_snippet",
    "fetch_latest_docs",
})

VALID_ROLES = frozenset({"system", "user", "assistant", "tool"})

# Core pedagogical phases requiring dual coding (matches PedagogicalPhase.requiresVisualArtifact)
CORE_EXPLANATION_PHASES = frozenset({
    "intuition_and_anchor",
    "intuitionandanchor",
    "concrete_trace",
    "concretetrace",
    "repair_misconception",
    "repairmisconception",
    "formalize_and_name",
    "formalizeandname",
})

# Allowed Apache-2.0-compatible licenses for training records
ALLOWED_LICENSES = frozenset({
    "apache-2.0",
    "apache 2.0",
    "apache-2",
    "mit",
    "bsd-2-clause",
    "bsd-3-clause",
    "cc0-1.0",
    "cc0",
    "unlicense",
    "isc",
    "public-domain",
    "public domain",
})

# Closed-API / non-permissive tokens forbidden anywhere in provenance metadata.
# Uses alphanumeric boundaries `(?<![a-z0-9])` / `(?![a-z0-9])` instead of `\b`
# so snake_case provenance tags like `distilled_from_gpt-4o` or `openai_gpt4` are caught.
BANNED_PROVENANCE_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("openai", re.compile(r"(?<![a-z0-9])open[-_\s]*ai(?![a-z0-9])", re.IGNORECASE)),
    ("gpt-closed", re.compile(r"(?<![a-z0-9])(chatgpt|gpt[-_\s]?(?:3\.5|4[a-z0-9.-]*|5[a-z0-9.-]*))(?![a-z0-9])", re.IGNORECASE)),
    ("openai-reasoning", re.compile(r"(?<![a-z0-9])(o1[-_](?:preview|mini|pro)|o3[-_](?:mini|pro)|o4[-_]mini)(?![a-z0-9])", re.IGNORECASE)),
    ("anthropic", re.compile(r"(?<![a-z0-9])anthropic(?![a-z0-9])", re.IGNORECASE)),
    ("claude", re.compile(r"(?<![a-z0-9])claude(?:[-_\s]?(?:[234](?:[._-][0-9]+)?|opus|sonnet|haiku))?(?![a-z0-9])", re.IGNORECASE)),
    ("gemini", re.compile(r"(?<![a-z0-9])gemini(?:[-_\s]?(?:[12](?:[._-][0-9]+)?|pro|flash|ultra))?(?![a-z0-9])", re.IGNORECASE)),
    ("google-closed-api", re.compile(r"(?<![a-z0-9])(google[-_]?ai|vertex[-_]?ai|palm[-_]?2|bard)(?![a-z0-9])", re.IGNORECASE)),
    ("aws-bedrock", re.compile(r"(?<![a-z0-9])bedrock(?![a-z0-9])", re.IGNORECASE)),
    ("proprietary", re.compile(r"(?<![a-z0-9])(proprietary|closed[-_\s]?api|all[-_\s]?rights[-_\s]?reserved)(?![a-z0-9])", re.IGNORECASE)),
    ("non-commercial", re.compile(r"(?<![a-z0-9])(cc[-_]?by[-_]?nc(?:[-_][a-z]+)?|non[-_\s]?commercial)(?![a-z0-9])", re.IGNORECASE)),
    ("copyleft-gpl", re.compile(r"(?<![a-z0-9])(agpl|gpl(?:v?[23]|[-_][23])?)(?![a-z0-9])", re.IGNORECASE)),
)

# Exact spoiler phrases matching Sources/EndymionPedagogy/CognitiveLoadBudgeter.swift
HINT_SPOILER_PHRASES: Tuple[str, ...] = (
    "the final answer is",
    "the correct answer is",
    "the answer is",
    "the full solution is",
    "the complete solution is",
    "the solution is",
    "here is the full solution",
    "here's the full solution",
    "here is the complete solution",
    "here's the complete solution",
    "here is the solution",
    "here's the solution",
    "here is the fixed code",
    "here's the fixed code",
    "the exact output is",
    "the final output is",
    "full worked solution",
)

# Inline phase / hint rung directives embedded in user turns or system annotations
INLINE_PHASE_RE = re.compile(
    r"(?:\bphase\s*[:=]\s*|\[phase\s*:\s*)([a-zA-Z_]+)",
    re.IGNORECASE,
)
INLINE_HINT_RUNG_RE = re.compile(
    r"(?:\bhint[_\s-]*rung\s*[:=]\s*|\brung\s*[:=#]?\s*)([1-4])\b",
    re.IGNORECASE,
)

# Markers in fenced code info strings indicating intentionally buggy/non-runnable snippets
NON_RUNNABLE_FENCE_TAGS = frozenset({
    "buggy",
    "broken",
    "invalid",
    "nocompile",
    "no-compile",
    "norun",
    "no-run",
    "pseudo",
    "pseudocode",
    "snippet",
    "fragment",
    "example-only",
})

MARKDOWN_TABLE_SEP_RE = re.compile(
    r"^\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?\s*$",
    re.MULTILINE,
)
ASCII_BOX_RE = re.compile(r"(\+[-=]{2,}\+|┌─+┐|│.*│|─{3,}>|-->|<--)")

LENGTH_BUCKETS: Tuple[Tuple[str, int, int], ...] = (
    ("0-512", 0, 512),
    ("512-1024", 512, 1024),
    ("1024-2048", 1024, 2048),
    ("2048-4096", 2048, 4096),
    ("4096+", 4096, 10**9),
)


@dataclass
class ValidationIssue:
    split: str
    line_number: int
    code: str
    message: str
    turn_index: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "split": self.split,
            "line_number": self.line_number,
            "turn_index": self.turn_index,
            "code": self.code,
            "message": self.message,
        }


@dataclass
class LoadedRecord:
    split: str
    source_file: str
    line_number: int
    raw: Dict[str, Any]
    is_gold: bool = False


@dataclass
class ValidationSummary:
    total_records: int = 0
    valid_records: int = 0
    invalid_records: int = 0
    gold_records: int = 0
    assistant_turns_checked: int = 0
    dual_coding_assistant_turns: int = 0
    code_snippets_verified: int = 0
    code_snippets_failed: int = 0
    exact_leakage_pairs: int = 0
    near_dup_leakage_pairs: int = 0
    issues: List[ValidationIssue] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return len(self.issues) == 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "passed": self.passed,
            "total_records": self.total_records,
            "valid_records": self.valid_records,
            "invalid_records": self.invalid_records,
            "gold_records": self.gold_records,
            "assistant_turns_checked": self.assistant_turns_checked,
            "dual_coding_assistant_turns": self.dual_coding_assistant_turns,
            "code_snippets_verified": self.code_snippets_verified,
            "code_snippets_failed": self.code_snippets_failed,
            "exact_leakage_pairs": self.exact_leakage_pairs,
            "near_dup_leakage_pairs": self.near_dup_leakage_pairs,
            "issue_count": len(self.issues),
            "issues": [i.to_dict() for i in self.issues],
        }


@dataclass
class CodeExecutionResult:
    language: str
    succeeded: bool
    timed_out: bool
    compile_exit_code: Optional[int]
    run_exit_code: Optional[int]
    stdout: str
    stderr: str
    expected_output_matched: Optional[bool]
    error_detail: Optional[str] = None


# ---------------------------------------------------------------------------
# Text stripping & pedagogical inspection helpers (aligned with Swift auditor)
# ---------------------------------------------------------------------------

def strip_thinking_blocks(text: str) -> str:
    """Strip Qwen 3.5 `<think>...</think>` blocks, including leading `</think>` prefills."""
    result = text
    lower = result.lower()

    first_close = lower.find("</think>")
    first_open = lower.find("<think>")
    if first_close != -1 and (first_open == -1 or first_close < first_open):
        result = " " + result[first_close + len("</think>") :]

    while True:
        lower = result.lower()
        open_idx = lower.find("<think>")
        if open_idx == -1:
            break
        close_idx = lower.find("</think>", open_idx + len("<think>"))
        if close_idx != -1:
            result = result[:open_idx] + " " + result[close_idx + len("</think>") :]
        else:
            # Unclosed <think> excludes everything from <think> onward from visible prose.
            result = result[:open_idx] + " "
            break

    return result.strip()


def _drop_up_to_three_spaces(line: str) -> str:
    dropped = 0
    idx = 0
    while idx < len(line) and dropped < 3 and line[idx] == " ":
        idx += 1
        dropped += 1
    return line[idx:]


def _parse_opening_fence(line: str) -> Optional[Tuple[str, int, str]]:
    if not line or line[0] not in ("`", "~"):
        return None
    ch = line[0]
    count = 0
    while count < len(line) and line[count] == ch:
        count += 1
    if count < 3:
        return None
    info = line[count:]
    if ch == "`" and "`" in info:
        return None
    return ch, count, info.strip()


def _is_closing_fence(line: str, fence_char: str, min_len: int) -> bool:
    count = 0
    while count < len(line) and line[count] == fence_char:
        count += 1
    if count < min_len:
        return False
    return all(c in (" ", "\t", "\r") for c in line[count:])


def strip_fenced_code_blocks(text: str) -> str:
    """CommonMark-accurate fenced code block stripper (handles ``` and ~~~)."""
    kept_lines: List[str] = []
    active_fence: Optional[Tuple[str, int]] = None

    for line in text.split("\n"):
        stripped = _drop_up_to_three_spaces(line)
        if active_fence is not None:
            if _is_closing_fence(stripped, active_fence[0], active_fence[1]):
                active_fence = None
            continue
        opened = _parse_opening_fence(stripped)
        if opened is not None:
            active_fence = (opened[0], opened[1])
            continue
        kept_lines.append(line)

    return "\n".join(kept_lines)


def extract_fenced_code_blocks(text: str) -> List[Tuple[str, str]]:
    """Return list of `(info_string, code_body)` tuples for fenced code blocks."""
    blocks: List[Tuple[str, str]] = []
    active_fence: Optional[Tuple[str, int, str]] = None
    body_lines: List[str] = []

    for line in text.split("\n"):
        stripped = _drop_up_to_three_spaces(line)
        if active_fence is not None:
            if _is_closing_fence(stripped, active_fence[0], active_fence[1]):
                blocks.append((active_fence[2], "\n".join(body_lines)))
                active_fence = None
                body_lines = []
            else:
                body_lines.append(line)
            continue
        opened = _parse_opening_fence(stripped)
        if opened is not None:
            active_fence = opened
            body_lines = []

    if active_fence is not None and body_lines:
        blocks.append((active_fence[2], "\n".join(body_lines)))

    return blocks


def strip_inline_code_spans(text: str) -> str:
    """CommonMark-accurate inline backtick span stripper."""
    out: List[str] = []
    i = 0
    n = len(text)
    while i < n:
        if text[i] == "`":
            start = i
            ticks = 0
            while i < n and text[i] == "`":
                i += 1
                ticks += 1
            scan = i
            closing_end: Optional[int] = None
            while scan < n:
                if text[scan] == "`":
                    run_start = scan
                    while scan < n and text[scan] == "`":
                        scan += 1
                    if scan - run_start == ticks:
                        closing_end = scan
                        break
                else:
                    scan += 1
            if closing_end is not None:
                out.append(" ")
                i = closing_end
            else:
                out.append(text[start:i])
        else:
            out.append(text[i])
            i += 1
    return "".join(out)


def count_prose_words(text: str) -> int:
    """Count visible prose words ignoring `<think>` blocks and fenced code blocks."""
    visible = strip_thinking_blocks(text)
    prose_only = strip_fenced_code_blocks(visible)
    tokens = prose_only.split()
    return len(tokens)


def contains_check_in_question(text: str) -> bool:
    """Detect a learner-facing question mark outside `<think>`, code fences, inline code, and URLs."""
    visible = strip_thinking_blocks(text)
    without_fences = strip_fenced_code_blocks(visible)
    without_inline = strip_inline_code_spans(without_fences)
    for token in without_inline.split():
        low = token.lower()
        if "http://" in low or "https://" in low:
            continue
        if "?" in token or "？" in token:
            return True
    return False


def detect_hint_spoiler(text: str) -> Optional[str]:
    """Return the matched spoiler phrase if `text` reveals the answer on hint rungs 1–3."""
    visible = strip_thinking_blocks(text)
    prose = strip_fenced_code_blocks(visible)
    normalized = " ".join(prose.lower().replace("’", "'").split())
    for phrase in HINT_SPOILER_PHRASES:
        pattern = re.compile(r"(?<![a-zA-Z])" + re.escape(phrase) + r"(?![a-zA-Z])")
        if pattern.search(normalized):
            return phrase
    return None


def _extract_tool_call_info(raw_call: Any) -> Tuple[Optional[str], Optional[Dict[str, Any]], Optional[str]]:
    """Parse an OpenAI/Qwen tool_call object into `(name, arguments_dict, error_message)`."""
    if not isinstance(raw_call, dict):
        return None, None, "tool_calls entry must be a JSON object"

    if "function" in raw_call:
        fn = raw_call.get("function")
        if not isinstance(fn, dict):
            return None, None, "tool_calls[].function must be a JSON object"
        name = fn.get("name")
        raw_args = fn.get("arguments", {})
    else:
        name = raw_call.get("name")
        raw_args = raw_call.get("arguments", {})

    if not isinstance(name, str) or not name.strip():
        return None, None, "tool_calls entry missing non-empty string 'name'"

    if isinstance(raw_args, dict):
        return name.strip(), raw_args, None
    if isinstance(raw_args, str):
        stripped = raw_args.strip()
        if not stripped:
            return name.strip(), {}, None
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError as exc:
            return name.strip(), None, f"tool_calls '{name}' arguments JSON is invalid: {exc}"
        if not isinstance(parsed, dict):
            return name.strip(), None, f"tool_calls '{name}' arguments JSON must decode to an object"
        return name.strip(), parsed, None
    return name.strip(), None, f"tool_calls '{name}' arguments must be an object or JSON string"


def has_dual_coding_artifact(
    assistant_msg: Dict[str, Any],
    preceding_messages: Sequence[Dict[str, Any]],
) -> bool:
    """Return True if the turn uses `emit_visual_artifact` or embeds a structured visual block."""
    # Check tool calls on this assistant turn or the immediately preceding tool round
    candidate_msgs: List[Dict[str, Any]] = [assistant_msg]
    for msg in reversed(preceding_messages):
        role = msg.get("role")
        if role == "tool":
            continue
        if role == "assistant" and msg.get("tool_calls"):
            candidate_msgs.append(msg)
            continue
        break

    for msg in candidate_msgs:
        for call in msg.get("tool_calls") or []:
            name, _, err = _extract_tool_call_info(call)
            if err is None and name == "emit_visual_artifact":
                return True

    content = assistant_msg.get("content")
    if not isinstance(content, str):
        return False
    visible = strip_thinking_blocks(content)
    blocks = extract_fenced_code_blocks(visible)
    if blocks:
        return True
    if MARKDOWN_TABLE_SEP_RE.search(visible):
        return True
    if ASCII_BOX_RE.search(visible):
        return True
    return False


# ---------------------------------------------------------------------------
# Provenance & Gold detection
# ---------------------------------------------------------------------------

def _collect_provenance_strings(record: Dict[str, Any]) -> Dict[str, str]:
    """Gather provenance fields from top-level keys and optional `metadata`/`provenance` dicts."""
    collected: Dict[str, str] = {}
    containers: List[Tuple[str, Dict[str, Any]]] = [("top", record)]
    for key in ("metadata", "provenance"):
        sub = record.get(key)
        if isinstance(sub, dict):
            containers.append((key, sub))

    prov_fields = (
        "license",
        "license_tag",
        "source",
        "dataset_source",
        "origin",
        "generator",
        "generator_model",
        "judge_model",
        "teacher_model",
        "model",
        "provider",
        "slice",
    )
    for prefix, container in containers:
        for field_name in prov_fields:
            val = container.get(field_name)
            if isinstance(val, str) and val.strip():
                collected[f"{prefix}.{field_name}"] = val.strip()
    return collected


def is_gold_record(record: Dict[str, Any], force_gold: bool = False) -> bool:
    if force_gold:
        return True
    for container in (record, record.get("metadata"), record.get("provenance")):
        if not isinstance(container, dict):
            continue
        if container.get("is_gold") is True or container.get("is_gold_example") is True:
            return True
        source = str(container.get("source", "")).lower()
        slice_name = str(container.get("slice", "")).lower()
        if "gold" in source or slice_name == "gold_session":
            return True
    return False


def check_provenance(
    record: Dict[str, Any],
    *,
    strict_provenance: bool,
    trusted_gold: bool = False,
) -> List[Tuple[str, str]]:
    """Return list of `(issue_code, message)` for provenance/license violations."""
    issues: List[Tuple[str, str]] = []
    prov = _collect_provenance_strings(record)

    for key_path, value in prov.items():
        for tag, pattern in BANNED_PROVENANCE_PATTERNS:
            if pattern.search(value):
                issues.append((
                    "closed_api_contamination",
                    f"Disallowed closed-API or non-Apache-2.0 provenance ({tag}) in {key_path}='{value}'",
                ))

    if strict_provenance and not trusted_gold:
        license_val = (
            prov.get("top.license")
            or prov.get("metadata.license")
            or prov.get("provenance.license")
            or prov.get("top.license_tag")
            or prov.get("metadata.license_tag")
        )
        source_val = (
            prov.get("top.source")
            or prov.get("metadata.source")
            or prov.get("provenance.source")
            or prov.get("metadata.dataset_source")
            or prov.get("top.origin")
        )
        if not license_val:
            issues.append((
                "missing_license",
                "Missing required Apache-2.0-compatible `license` field under --strict-provenance.",
            ))
        elif license_val.strip().lower() not in ALLOWED_LICENSES:
            issues.append((
                "invalid_license",
                f"License '{license_val}' is not in the Apache-2.0-compatible allowlist.",
            ))
        if not source_val:
            issues.append((
                "missing_source",
                "Missing required `source` provenance field under --strict-provenance.",
            ))

    return issues


# ---------------------------------------------------------------------------
# Sandboxed code execution (`--verify-code`)
# ---------------------------------------------------------------------------

def _seatbelt_profile(workspace_dir: str) -> str:
    escaped = workspace_dir.replace("\\", "\\\\").replace('"', '\\"')
    return (
        "(version 1)\n"
        "(allow default)\n"
        "(deny network*)\n"
        "(deny file-write*)\n"
        f'(allow file-write* (subpath "{escaped}"))\n'
        '(allow file-write* (literal "/dev/null"))\n'
    )


def _run_subprocess_with_pg_timeout(
    cmd: List[str],
    *,
    cwd: Path,
    timeout_seconds: float,
    env: Dict[str, str],
) -> Tuple[int, str, str, bool]:
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        start_new_session=True,
    )
    try:
        stdout, stderr = proc.communicate(timeout=timeout_seconds)
        return proc.returncode, stdout, stderr, False
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except OSError:
            proc.kill()
        stdout, stderr = proc.communicate()
        return -9, stdout, stderr, True


def verify_code_snippet_sandboxed(
    language: str,
    code: str,
    expected_output: Optional[str] = None,
    *,
    compile_timeout: float = 15.0,
    run_timeout: float = 3.0,
) -> CodeExecutionResult:
    """Compile (if C/Swift) and run a snippet inside an isolated temp sandbox with timeout."""
    lang = language.strip().lower()
    if lang in ("py", "python3"):
        lang = "python"
    if lang not in ("python", "c", "swift"):
        return CodeExecutionResult(
            language=lang,
            succeeded=False,
            timed_out=False,
            compile_exit_code=None,
            run_exit_code=None,
            stdout="",
            stderr="",
            expected_output_matched=None,
            error_detail=f"Unsupported language '{language}'",
        )

    use_seatbelt = platform.system() == "Darwin" and Path("/usr/bin/sandbox-exec").is_file()

    with tempfile.TemporaryDirectory(prefix="endymion-verify-") as raw_tmp:
        tmp_dir = Path(raw_tmp).resolve()
        os.chmod(tmp_dir, 0o700)
        safe_env = {
            "PATH": "/usr/bin:/bin:/usr/sbin:/sbin",
            "HOME": str(tmp_dir),
            "TMPDIR": str(tmp_dir),
            "LANG": "C.UTF-8",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        profile_path = tmp_dir / "sandbox.sb"
        if use_seatbelt:
            profile_path.write_text(_seatbelt_profile(str(tmp_dir)), encoding="utf-8")

        def wrap_run(cmd: List[str]) -> List[str]:
            if use_seatbelt:
                return ["/usr/bin/sandbox-exec", "-f", str(profile_path)] + cmd
            return cmd

        compile_exit: Optional[int] = None
        run_cmd: List[str]

        if lang == "python":
            src = tmp_dir / "snippet.py"
            src.write_text(code, encoding="utf-8")
            py_bin = sys.executable if Path(sys.executable).is_file() else "/usr/bin/python3"
            run_cmd = wrap_run([py_bin, "-I", "-B", str(src)])
        elif lang == "c":
            clang = shutil.which("clang") or "/usr/bin/clang"
            if not Path(clang).is_file():
                return CodeExecutionResult(
                    language="c",
                    succeeded=False,
                    timed_out=False,
                    compile_exit_code=None,
                    run_exit_code=None,
                    stdout="",
                    stderr="",
                    expected_output_matched=None,
                    error_detail="clang executable not found",
                )
            src = tmp_dir / "snippet.c"
            binary = tmp_dir / "snippet_bin"
            src.write_text(code, encoding="utf-8")
            rc, c_out, c_err, timed_out = _run_subprocess_with_pg_timeout(
                [clang, "-std=c11", "-O0", "-Wall", str(src), "-o", str(binary)],
                cwd=tmp_dir,
                timeout_seconds=compile_timeout,
                env=safe_env,
            )
            compile_exit = rc
            if timed_out or rc != 0:
                return CodeExecutionResult(
                    language="c",
                    succeeded=False,
                    timed_out=timed_out,
                    compile_exit_code=rc,
                    run_exit_code=None,
                    stdout=c_out,
                    stderr=c_err,
                    expected_output_matched=None,
                    error_detail="C compilation failed" if not timed_out else "C compilation timed out",
                )
            run_cmd = wrap_run([str(binary)])
        else:  # swift
            swiftc = shutil.which("swiftc") or "/usr/bin/swiftc"
            if not Path(swiftc).is_file():
                return CodeExecutionResult(
                    language="swift",
                    succeeded=False,
                    timed_out=False,
                    compile_exit_code=None,
                    run_exit_code=None,
                    stdout="",
                    stderr="",
                    expected_output_matched=None,
                    error_detail="swiftc executable not found",
                )
            src = tmp_dir / "snippet.swift"
            binary = tmp_dir / "snippet_bin"
            src.write_text(code, encoding="utf-8")
            rc, c_out, c_err, timed_out = _run_subprocess_with_pg_timeout(
                [swiftc, "-Onone", str(src), "-o", str(binary)],
                cwd=tmp_dir,
                timeout_seconds=compile_timeout,
                env=safe_env,
            )
            compile_exit = rc
            if timed_out or rc != 0:
                return CodeExecutionResult(
                    language="swift",
                    succeeded=False,
                    timed_out=timed_out,
                    compile_exit_code=rc,
                    run_exit_code=None,
                    stdout=c_out,
                    stderr=c_err,
                    expected_output_matched=None,
                    error_detail="Swift compilation failed" if not timed_out else "Swift compilation timed out",
                )
            run_cmd = wrap_run([str(binary)])

        run_rc, r_out, r_err, timed_out = _run_subprocess_with_pg_timeout(
            run_cmd,
            cwd=tmp_dir,
            timeout_seconds=run_timeout,
            env=safe_env,
        )
        expected_ok: Optional[bool] = None
        if expected_output is not None:
            expected_ok = r_out.strip() == expected_output.strip()

        succeeded = (not timed_out) and (run_rc == 0) and (expected_ok is not False)
        return CodeExecutionResult(
            language=lang,
            succeeded=succeeded,
            timed_out=timed_out,
            compile_exit_code=compile_exit,
            run_exit_code=run_rc,
            stdout=r_out,
            stderr=r_err,
            expected_output_matched=expected_ok,
            error_detail=(
                "Execution timed out"
                if timed_out
                else (
                    f"Expected output mismatch: expected {expected_output!r}, got {r_out.strip()!r}"
                    if expected_ok is False
                    else (f"Process exited with status {run_rc}" if run_rc != 0 else None)
                )
            ),
        )


def _extract_runnable_snippets_from_message(
    msg: Dict[str, Any],
) -> List[Tuple[str, str, Optional[str], str]]:
    """Return `(language, code, expected_output, origin)` tuples to verify for an assistant message."""
    snippets: List[Tuple[str, str, Optional[str], str]] = []

    for call in msg.get("tool_calls") or []:
        name, args, err = _extract_tool_call_info(call)
        if err is None and name == "verify_code_snippet" and isinstance(args, dict):
            lang = args.get("language")
            code = args.get("code")
            expected = args.get("expected_output")
            if isinstance(lang, str) and isinstance(code, str) and code.strip():
                snippets.append((
                    lang,
                    code,
                    str(expected) if expected is not None else None,
                    "verify_code_snippet tool call",
                ))

    content = msg.get("content")
    if isinstance(content, str) and content:
        visible = strip_thinking_blocks(content)
        for info, body in extract_fenced_code_blocks(visible):
            if not body.strip():
                continue
            tokens = [tok.lower() for tok in info.split()]
            if not tokens:
                continue
            if any(tok in NON_RUNNABLE_FENCE_TAGS for tok in tokens[1:]):
                continue
            lang = tokens[0]
            if lang in ("python", "py", "python3"):
                snippets.append(("python", body, None, "fenced python block"))
            elif lang == "c":
                if "main(" in body or "main (" in body:
                    snippets.append(("c", body, None, "fenced C block"))
            elif lang == "swift":
                snippets.append(("swift", body, None, "fenced Swift block"))

    return snippets


# ---------------------------------------------------------------------------
# Per-record validation
# ---------------------------------------------------------------------------

def _infer_turn_pedagogy(
    record: Dict[str, Any],
    messages: Sequence[Dict[str, Any]],
    turn_idx: int,
) -> Tuple[Optional[str], Optional[int], Optional[int], bool]:
    """Infer `(phase, hint_rung, per_turn_max_words, requires_visual_artifact)` for an assistant turn."""
    msg = messages[turn_idx]
    meta = record.get("metadata") if isinstance(record.get("metadata"), dict) else {}

    phase: Optional[str] = None
    hint_rung: Optional[int] = None
    turn_max_words: Optional[int] = None
    requires_visual = False

    # 1. Explicit per-message annotations
    if isinstance(msg.get("phase"), str):
        phase = msg["phase"].strip().lower()
    if isinstance(msg.get("hint_rung"), int):
        hint_rung = msg["hint_rung"]
    if isinstance(msg.get("max_words"), int):
        turn_max_words = msg["max_words"]
    if msg.get("requires_visual_artifact") is True:
        requires_visual = True

    # 2. Record-level metadata.turn_phases list or map
    turn_phases = meta.get("turn_phases")
    if isinstance(turn_phases, dict) and str(turn_idx) in turn_phases:
        entry = turn_phases[str(turn_idx)]
        if isinstance(entry, str) and phase is None:
            phase = entry.strip().lower()
        elif isinstance(entry, dict):
            if phase is None and isinstance(entry.get("phase"), str):
                phase = entry["phase"].strip().lower()
            if hint_rung is None and isinstance(entry.get("hint_rung"), int):
                hint_rung = entry["hint_rung"]
            if entry.get("requires_visual_artifact") is True:
                requires_visual = True

    if phase is None and isinstance(meta.get("phase"), str):
        phase = meta["phase"].strip().lower()
    if hint_rung is None and isinstance(meta.get("hint_rung"), int):
        hint_rung = meta["hint_rung"]

    # 3. Inline directives in the immediately preceding user message (matches PromptCompiler turn-end state block)
    for back in range(turn_idx - 1, -1, -1):
        prev_role = messages[back].get("role")
        if prev_role == "user":
            prev_text = messages[back].get("content", "")
            if isinstance(prev_text, str):
                if phase is None:
                    m_phase = INLINE_PHASE_RE.search(prev_text)
                    if m_phase:
                        phase = m_phase.group(1).strip().lower()
                if hint_rung is None:
                    m_rung = INLINE_HINT_RUNG_RE.search(prev_text)
                    if m_rung:
                        hint_rung = int(m_rung.group(1))
            break
        if prev_role == "system":
            break

    if phase in CORE_EXPLANATION_PHASES:
        requires_visual = True

    return phase, hint_rung, turn_max_words, requires_visual


def validate_record(
    loaded: LoadedRecord,
    *,
    max_words: int = 220,
    strict_provenance: bool = False,
    strict_tools: bool = False,
    verify_code: bool = False,
    code_timeout: float = 3.0,
    require_dual_coding: bool = False,
) -> Tuple[List[ValidationIssue], int, int, int, int]:
    """Validate one loaded JSONL record.

    Returns `(issues, assistant_turns_checked, dual_coding_turns, code_verified, code_failed)`.
    """
    issues: List[ValidationIssue] = []
    record = loaded.raw
    split = loaded.split
    line_no = loaded.line_number

    def add_issue(code: str, msg: str, turn_idx: Optional[int] = None) -> None:
        issues.append(ValidationIssue(split=split, line_number=line_no, code=code, message=msg, turn_index=turn_idx))

    if not isinstance(record, dict):
        add_issue("invalid_json_object", "JSONL line must decode to a JSON object.")
        return issues, 0, 0, 0, 0

    # Provenance & Apache 2.0 hygiene check
    for prov_code, prov_msg in check_provenance(
        record,
        strict_provenance=strict_provenance,
        trusted_gold=loaded.is_gold,
    ):
        add_issue(prov_code, prov_msg)

    messages = record.get("messages")
    if not isinstance(messages, list) or not messages:
        add_issue("missing_messages", "Record must contain a non-empty 'messages' list.")
        return issues, 0, 0, 0, 0

    has_user = False
    has_assistant = False
    awaiting_tool_response = False
    prev_role: Optional[str] = None
    prev_assistant_had_tools = False

    assistant_turns_checked = 0
    dual_coding_turns = 0
    code_verified = 0
    code_failed = 0

    for idx, msg in enumerate(messages):
        if not isinstance(msg, dict):
            add_issue("invalid_message", "Each message must be a JSON object.", idx)
            continue

        role = msg.get("role")
        if not isinstance(role, str) or role not in VALID_ROLES:
            add_issue("invalid_role", f"Invalid role {role!r}; expected one of {sorted(VALID_ROLES)}.", idx)
            continue

        content = msg.get("content")
        tool_calls = msg.get("tool_calls")

        if tool_calls is not None and role != "assistant":
            add_issue("misplaced_tool_calls", f"Role '{role}' cannot carry 'tool_calls'.", idx)

        if tool_calls is not None:
            if not isinstance(tool_calls, list) or not tool_calls:
                add_issue("invalid_tool_calls", "'tool_calls' must be a non-empty array of tool call objects.", idx)
            else:
                for call in tool_calls:
                    t_name, _, t_err = _extract_tool_call_info(call)
                    if t_err is not None:
                        add_issue("invalid_tool_call_entry", t_err, idx)
                    elif strict_tools and t_name not in CANONICAL_ENDYMION_TOOLS:
                        add_issue(
                            "unknown_tool_name",
                            f"Tool '{t_name}' is not one of the 8 canonical Endymion tools.",
                            idx,
                        )

        has_valid_tool_calls = isinstance(tool_calls, list) and len(tool_calls) > 0
        if content is None and role == "assistant" and has_valid_tool_calls:
            content = ""
        elif not isinstance(content, str):
            add_issue("invalid_content", "Message 'content' must be a string.", idx)
            continue
        elif not content.strip() and not (role == "assistant" and has_valid_tool_calls):
            add_issue("empty_content", f"Message with role '{role}' has empty content.", idx)

        # Role alternation validation
        if role == "system":
            if idx != 0:
                add_issue("misplaced_system", "System message is only allowed at index 0.", idx)
        elif role == "user":
            has_user = True
            if awaiting_tool_response:
                add_issue(
                    "missing_tool_response",
                    "User turn appeared immediately after assistant tool_calls without a 'tool' response.",
                    idx,
                )
                awaiting_tool_response = False
            elif prev_role == "user":
                add_issue("consecutive_user_turns", "Consecutive 'user' messages violate chat role alternation.", idx)
        elif role == "tool":
            if not (awaiting_tool_response or prev_role == "tool" or (prev_role == "assistant" and prev_assistant_had_tools)):
                add_issue(
                    "orphan_tool_message",
                    "'tool' message must immediately follow an 'assistant' message with 'tool_calls' (or another 'tool' message).",
                    idx,
                )
            awaiting_tool_response = False
        elif role == "assistant":
            has_assistant = True
            if awaiting_tool_response:
                add_issue(
                    "missing_tool_response",
                    "Assistant turn appeared after assistant tool_calls without an intervening 'tool' response.",
                    idx,
                )
            elif prev_role == "assistant" and not prev_assistant_had_tools:
                add_issue(
                    "consecutive_assistant_turns",
                    "Consecutive 'assistant' messages violate chat role alternation.",
                    idx,
                )
            # An assistant message with tool_calls and empty content is an unresolved tool invocation
            # awaiting a `tool` response. An assistant message with BOTH prose content and tool_calls
            # (as exported by EndymionMemory's `exportGoldSessionsJSONL()`) represents a completed turn
            # that may either be followed by a `tool` trace or directly by the next `user` turn.
            awaiting_tool_response = has_valid_tool_calls and not content.strip()
            prev_assistant_had_tools = has_valid_tool_calls

            # Pedagogical checks apply to learner-facing assistant prose turns
            if content.strip():
                assistant_turns_checked += 1
                phase, hint_rung, turn_max_words, requires_visual = _infer_turn_pedagogy(
                    record, messages, idx
                )
                effective_cap = min(max_words, turn_max_words) if turn_max_words else max_words
                prose_words = count_prose_words(content)
                if prose_words > effective_cap:
                    add_issue(
                        "word_ceiling_exceeded",
                        f"Assistant prose is {prose_words} words (excluding <think> and code fences), exceeding ceiling {effective_cap}.",
                        idx,
                    )

                # Hint Ladder Rungs 1–3 spoiler guard
                is_hint_turn = (phase in ("hint_ladder", "hintladder")) or (hint_rung is not None)
                if is_hint_turn:
                    rung_val = hint_rung if hint_rung is not None else 1
                    if rung_val in (1, 2, 3):
                        matched = detect_hint_spoiler(content)
                        if matched is not None:
                            add_issue(
                                "hint_ladder_spoiler",
                                f"Hint Ladder rung {rung_val} reveals answer (matched phrase '{matched}').",
                                idx,
                            )
                    elif rung_val == 4 and not contains_check_in_question(content):
                        add_issue(
                            "rung4_missing_transfer_check",
                            "Hint Ladder rung 4 worked solution must end with a follow-up transfer check question.",
                            idx,
                        )

                turn_has_visual = has_dual_coding_artifact(msg, messages[:idx])
                if turn_has_visual:
                    dual_coding_turns += 1
                elif requires_visual:
                    add_issue(
                        "missing_dual_coding_artifact",
                        f"Core explanation phase '{phase}' requires `emit_visual_artifact` or a structured visual/trace block.",
                        idx,
                    )

            # Optional sandboxed code verification
            if verify_code:
                snippets = _extract_runnable_snippets_from_message(msg)
                for lang, code, expected, origin in snippets:
                    res = verify_code_snippet_sandboxed(
                        lang,
                        code,
                        expected_output=expected,
                        run_timeout=code_timeout,
                    )
                    code_verified += 1
                    if not res.succeeded:
                        code_failed += 1
                        detail = res.error_detail or res.stderr.strip() or "execution failed"
                        add_issue(
                            "code_verification_failed",
                            f"Code verification failed for {lang} ({origin}): {detail}",
                            idx,
                        )

        prev_role = role

    if not has_user:
        add_issue("missing_user_turn", "Conversation must contain at least one 'user' turn.")
    if not has_assistant:
        add_issue("missing_assistant_turn", "Conversation must contain at least one 'assistant' turn.")
    if messages:
        last_msg = messages[-1]
        if isinstance(last_msg, dict):
            last_role = last_msg.get("role")
            if last_role != "assistant":
                add_issue(
                    "dangling_conversation",
                    f"Conversation ends on role '{last_role}' instead of a completed 'assistant' turn.",
                )
            elif awaiting_tool_response:
                add_issue(
                    "dangling_tool_call",
                    "Conversation ends with an unanswered assistant tool_calls request.",
                )

    if require_dual_coding and assistant_turns_checked > 0 and dual_coding_turns == 0:
        add_issue(
            "conversation_missing_dual_coding",
            "Conversation contains no dual-coding visual artifact (`emit_visual_artifact`, diagram, table, or code trace).",
        )

    return issues, assistant_turns_checked, dual_coding_turns, code_verified, code_failed


# ---------------------------------------------------------------------------
# Leakage detection (exact + near-duplicate shingle Jaccard)
# ---------------------------------------------------------------------------

def _normalize_for_fingerprint(text: str) -> str:
    lowered = text.lower()
    alnum = re.sub(r"[^a-z0-9\s]+", " ", lowered)
    return " ".join(alnum.split())


def _conversation_text(record: Dict[str, Any], roles: Optional[Set[str]] = None) -> str:
    parts: List[str] = []
    for msg in record.get("messages") or []:
        if not isinstance(msg, dict):
            continue
        if roles is not None and msg.get("role") not in roles:
            continue
        content = msg.get("content")
        if isinstance(content, str) and content.strip():
            parts.append(strip_thinking_blocks(content))
    return _normalize_for_fingerprint(" ".join(parts))


def conversation_fingerprint(record: Dict[str, Any]) -> str:
    norm = _conversation_text(record)
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def _word_shingles(norm_text: str, k: int = 5) -> Set[str]:
    words = norm_text.split()
    if not words:
        return set()
    if len(words) < k:
        return {" ".join(words)}
    return {" ".join(words[i : i + k]) for i in range(len(words) - k + 1)}


def _jaccard(a: Set[str], b: Set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return inter / float(len(a | b))


def detect_cross_split_leakage(
    records_by_split: Dict[str, List[LoadedRecord]],
    *,
    near_dup_threshold: float = 0.80,
) -> Tuple[List[ValidationIssue], int, int]:
    """Detect exact and near-duplicate leakage between `train` and `valid`/`test` splits."""
    issues: List[ValidationIssue] = []
    exact_pairs = 0
    near_pairs = 0

    train_records = records_by_split.get("train", [])
    eval_splits = [name for name in ("valid", "test") if records_by_split.get(name)]
    if not train_records or not eval_splits:
        return issues, 0, 0

    # Precompute train fingerprints & shingles
    train_exact: Dict[str, LoadedRecord] = {}
    train_user_exact: Dict[str, LoadedRecord] = {}
    train_shingles: List[Tuple[LoadedRecord, Set[str], Set[str]]] = []

    for rec in train_records:
        full_norm = _conversation_text(rec.raw)
        user_norm = _conversation_text(rec.raw, roles={"user"})
        fp = hashlib.sha256(full_norm.encode("utf-8")).hexdigest()
        train_exact.setdefault(fp, rec)
        if user_norm:
            ufp = hashlib.sha256(user_norm.encode("utf-8")).hexdigest()
            train_user_exact.setdefault(ufp, rec)
        train_shingles.append((rec, _word_shingles(full_norm), _word_shingles(user_norm)))

    for split_name in eval_splits:
        for eval_rec in records_by_split[split_name]:
            full_norm = _conversation_text(eval_rec.raw)
            user_norm = _conversation_text(eval_rec.raw, roles={"user"})
            fp = hashlib.sha256(full_norm.encode("utf-8")).hexdigest()

            if fp in train_exact:
                exact_pairs += 1
                matched = train_exact[fp]
                issues.append(ValidationIssue(
                    split=split_name,
                    line_number=eval_rec.line_number,
                    code="exact_split_leakage",
                    message=(
                        f"Exact duplicate conversation leaks between {split_name}:{eval_rec.line_number} "
                        f"and train:{matched.line_number}."
                    ),
                ))
                continue

            if user_norm:
                ufp = hashlib.sha256(user_norm.encode("utf-8")).hexdigest()
                if ufp in train_user_exact:
                    exact_pairs += 1
                    matched = train_user_exact[ufp]
                    issues.append(ValidationIssue(
                        split=split_name,
                        line_number=eval_rec.line_number,
                        code="prompt_split_leakage",
                        message=(
                            f"Identical learner prompt trajectory leaks between {split_name}:{eval_rec.line_number} "
                            f"and train:{matched.line_number}."
                        ),
                    ))
                    continue

            eval_full_sh = _word_shingles(full_norm)
            eval_user_sh = _word_shingles(user_norm)
            best_sim = 0.0
            best_train: Optional[LoadedRecord] = None
            for tr_rec, tr_full_sh, tr_user_sh in train_shingles:
                sim = max(_jaccard(eval_full_sh, tr_full_sh), _jaccard(eval_user_sh, tr_user_sh))
                if sim > best_sim:
                    best_sim = sim
                    best_train = tr_rec
            if best_train is not None and best_sim >= near_dup_threshold:
                near_pairs += 1
                issues.append(ValidationIssue(
                    split=split_name,
                    line_number=eval_rec.line_number,
                    code="near_duplicate_split_leakage",
                    message=(
                        f"Near-duplicate leakage (Jaccard={best_sim:.2f} >= {near_dup_threshold:.2f}) "
                        f"between {split_name}:{eval_rec.line_number} and train:{best_train.line_number}."
                    ),
                ))

    return issues, exact_pairs, near_pairs


# ---------------------------------------------------------------------------
# Split preparation: 2x Gold upsampling & length-bucketing
# ---------------------------------------------------------------------------

def estimate_token_length(record: Dict[str, Any]) -> int:
    """Fast heuristic token count (~3.5 chars/token plus chat role overhead)."""
    total_chars = 0
    messages = record.get("messages") or []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        content = msg.get("content") or ""
        total_chars += len(str(content)) + 16
        if msg.get("tool_calls"):
            total_chars += len(json.dumps(msg["tool_calls"], sort_keys=True)) + 24
    return max(1, int(total_chars / 3.5))


def bucket_name_for_tokens(token_count: int) -> str:
    for name, low, high in LENGTH_BUCKETS:
        if low <= token_count < high:
            return name
    return LENGTH_BUCKETS[-1][0]


def strip_for_mlx_lm(record: Dict[str, Any]) -> Dict[str, Any]:
    """Emit a pure OpenAI/Qwen chat object ready for `mlx_lm.lora` (no metadata leakage)."""
    clean_messages: List[Dict[str, Any]] = []
    for msg in record.get("messages") or []:
        clean_msg: Dict[str, Any] = {
            "role": msg["role"],
            "content": msg.get("content", ""),
        }
        if msg.get("tool_calls"):
            clean_msg["tool_calls"] = msg["tool_calls"]
        if msg.get("name") and msg["role"] == "tool":
            clean_msg["name"] = msg["name"]
        if msg.get("tool_call_id") and msg["role"] == "tool":
            clean_msg["tool_call_id"] = msg["tool_call_id"]
        clean_messages.append(clean_msg)
    out: Dict[str, Any] = {"messages": clean_messages}
    if isinstance(record.get("tools"), list) and record["tools"]:
        out["tools"] = record["tools"]
    return out


def length_bucket_records(
    records: Sequence[LoadedRecord],
    *,
    seed: int = 42,
) -> Tuple[List[LoadedRecord], Dict[str, int]]:
    """Group records by estimated token-length bucket with seeded intra-bucket shuffling."""
    rng = random.Random(seed)
    buckets: Dict[str, List[Tuple[int, LoadedRecord]]] = {name: [] for name, _, _ in LENGTH_BUCKETS}

    for rec in records:
        est = estimate_token_length(rec.raw)
        bname = bucket_name_for_tokens(est)
        buckets[bname].append((est, rec))

    ordered: List[LoadedRecord] = []
    histogram: Dict[str, int] = {}
    for name, _, _ in LENGTH_BUCKETS:
        items = buckets[name]
        histogram[name] = len(items)
        if not items:
            continue
        # Sort by token length within small jitter windows so adjacent micro-batches have minimal padding.
        rng.shuffle(items)
        items.sort(key=lambda pair: pair[0])
        ordered.extend(pair[1] for pair in items)

    return ordered, histogram


def prepare_splits(
    valid_records: Sequence[LoadedRecord],
    output_dir: Path,
    *,
    valid_ratio: float = 0.10,
    test_ratio: float = 0.05,
    gold_weight: int = 2,
    seed: int = 42,
    near_dup_threshold: float = 0.80,
) -> Dict[str, Any]:
    """Deduplicate, cluster near-duplicates, split with zero leakage, 2x upsample Gold in train, and length-bucket."""
    if gold_weight < 1:
        raise ValueError("gold_weight must be >= 1")
    if valid_ratio < 0 or test_ratio < 0 or (valid_ratio + test_ratio) >= 0.9:
        raise ValueError("Invalid split ratios: valid_ratio + test_ratio must be in [0, 0.9).")

    # 1. Deduplicate by exact conversation fingerprint AND group by exact learner-prompt signature
    seen_fp: Set[str] = set()
    prompt_groups: Dict[str, List[LoadedRecord]] = {}
    for rec in valid_records:
        fp = conversation_fingerprint(rec.raw)
        if fp in seen_fp:
            continue
        seen_fp.add(fp)
        user_norm = _conversation_text(rec.raw, roles={"user"})
        group_key = hashlib.sha256(user_norm.encode("utf-8")).hexdigest() if user_norm else fp
        prompt_groups.setdefault(group_key, []).append(rec)

    # 2. Merge near-duplicate groups (Jaccard >= near_dup_threshold) via union-find so
    #    near-duplicate conversations NEVER get split across train vs. valid/test.
    group_list: List[List[LoadedRecord]] = list(prompt_groups.values())
    group_shingles: List[Tuple[Set[str], Set[str]]] = []
    for grp in group_list:
        full_sh: Set[str] = set()
        user_sh: Set[str] = set()
        for r in grp:
            full_sh |= _word_shingles(_conversation_text(r.raw))
            user_sh |= _word_shingles(_conversation_text(r.raw, roles={"user"}))
        group_shingles.append((full_sh, user_sh))

    parent = list(range(len(group_list)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for i in range(len(group_list)):
        fi, ui = group_shingles[i]
        for j in range(i + 1, len(group_list)):
            fj, uj = group_shingles[j]
            if max(_jaccard(fi, fj), _jaccard(ui, uj)) >= near_dup_threshold:
                union(i, j)

    merged_map: Dict[int, List[LoadedRecord]] = {}
    for idx, grp in enumerate(group_list):
        merged_map.setdefault(find(idx), []).extend(grp)

    rng = random.Random(seed)
    gold_groups: List[List[LoadedRecord]] = []
    other_groups: List[List[LoadedRecord]] = []
    for group in merged_map.values():
        if any(r.is_gold for r in group):
            gold_groups.append(group)
        else:
            other_groups.append(group)

    rng.shuffle(gold_groups)
    rng.shuffle(other_groups)

    def split_groups(groups: List[List[LoadedRecord]]) -> Tuple[List[LoadedRecord], List[LoadedRecord], List[LoadedRecord]]:
        n = len(groups)
        if n == 0:
            return [], [], []
        n_test = int(round(n * test_ratio)) if test_ratio > 0 and n >= 3 else 0
        n_valid = int(round(n * valid_ratio)) if valid_ratio > 0 and n >= 2 else 0
        if valid_ratio > 0 and n >= 4 and n_valid == 0:
            n_valid = 1
        if test_ratio > 0 and n >= 6 and n_test == 0:
            n_test = 1
        while n_valid + n_test >= n and n > 1:
            if n_test > 0:
                n_test -= 1
            elif n_valid > 0:
                n_valid -= 1
        test_g = groups[:n_test]
        valid_g = groups[n_test : n_test + n_valid]
        train_g = groups[n_test + n_valid :]
        return (
            [r for g in train_g for r in g],
            [r for g in valid_g for r in g],
            [r for g in test_g for r in g],
        )

    tr_other, va_other, te_other = split_groups(other_groups)
    tr_gold, va_gold, te_gold = split_groups(gold_groups)

    # Upsample Gold sessions ONLY in train (never in valid or test!)
    train_raw: List[LoadedRecord] = list(tr_other)
    for rec in tr_gold:
        for _ in range(gold_weight):
            train_raw.append(rec)

    valid_raw: List[LoadedRecord] = list(va_other) + list(va_gold)
    test_raw: List[LoadedRecord] = list(te_other) + list(te_gold)

    train_bucketed, train_histogram = length_bucket_records(train_raw, seed=seed)
    valid_bucketed, valid_histogram = length_bucket_records(valid_raw, seed=seed + 1)
    test_bucketed, test_histogram = length_bucket_records(test_raw, seed=seed + 2)

    output_dir.mkdir(parents=True, exist_ok=True)
    split_files: Dict[str, List[LoadedRecord]] = {
        "train.jsonl": train_bucketed,
        "valid.jsonl": valid_bucketed,
        "test.jsonl": test_bucketed,
    }
    sha256_map: Dict[str, str] = {}
    for fname, recs in split_files.items():
        path = output_dir / fname
        lines = [
            json.dumps(strip_for_mlx_lm(r.raw), ensure_ascii=False, sort_keys=True)
            for r in recs
        ]
        payload = ("\n".join(lines) + "\n") if lines else ""
        path.write_text(payload, encoding="utf-8")
        sha256_map[fname] = hashlib.sha256(payload.encode("utf-8")).hexdigest()

    manifest = {
        "seed": seed,
        "gold_weight": gold_weight,
        "unique_input_records": len(seen_fp),
        "splits": {
            "train": {
                "count": len(train_bucketed),
                "unique_gold_count": len(tr_gold),
                "upsampled_gold_count": len(tr_gold) * gold_weight,
                "length_buckets": train_histogram,
                "sha256": sha256_map["train.jsonl"],
            },
            "valid": {
                "count": len(valid_bucketed),
                "gold_count": len(va_gold),
                "length_buckets": valid_histogram,
                "sha256": sha256_map["valid.jsonl"],
            },
            "test": {
                "count": len(test_bucketed),
                "gold_count": len(te_gold),
                "length_buckets": test_histogram,
                "sha256": sha256_map["test.jsonl"],
            },
        },
    }
    (output_dir / "dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


# ---------------------------------------------------------------------------
# JSONL loading & end-to-end orchestration
# ---------------------------------------------------------------------------

def load_jsonl_file(
    path: Path,
    split_name: str,
    *,
    force_gold: bool = False,
) -> Tuple[List[LoadedRecord], List[ValidationIssue]]:
    records: List[LoadedRecord] = []
    issues: List[ValidationIssue] = []

    if not path.is_file():
        issues.append(ValidationIssue(split=split_name, line_number=0, code="file_not_found", message=f"File not found: {path}"))
        return records, issues

    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError as exc:
                issues.append(ValidationIssue(
                    split=split_name,
                    line_number=line_no,
                    code="malformed_json",
                    message=f"Invalid JSON on line {line_no}: {exc}",
                ))
                continue
            if not isinstance(parsed, dict):
                issues.append(ValidationIssue(
                    split=split_name,
                    line_number=line_no,
                    code="invalid_json_object",
                    message="JSONL line must decode to a JSON object.",
                ))
                continue
            records.append(LoadedRecord(
                split=split_name,
                source_file=str(path),
                line_number=line_no,
                raw=parsed,
                is_gold=is_gold_record(parsed, force_gold=force_gold),
            ))

    return records, issues


def validate_dataset(
    inputs: Sequence[Tuple[Path, str, bool]],
    *,
    max_words: int = 220,
    strict_provenance: bool = False,
    strict_tools: bool = False,
    verify_code: bool = False,
    code_timeout: float = 3.0,
    near_dup_threshold: float = 0.80,
    require_dual_coding: bool = False,
) -> Tuple[ValidationSummary, List[LoadedRecord]]:
    """Validate one or more `(path, split_name, force_gold)` JSONL files."""
    summary = ValidationSummary()
    valid_records: List[LoadedRecord] = []
    records_by_split: Dict[str, List[LoadedRecord]] = {}

    for path, split_name, force_gold in inputs:
        loaded_list, parse_issues = load_jsonl_file(path, split_name, force_gold=force_gold)
        summary.issues.extend(parse_issues)
        summary.invalid_records += len(parse_issues)
        summary.total_records += len(parse_issues)

        for rec in loaded_list:
            summary.total_records += 1
            if rec.is_gold:
                summary.gold_records += 1
            records_by_split.setdefault(split_name, []).append(rec)

            rec_issues, a_turns, dc_turns, c_ver, c_fail = validate_record(
                rec,
                max_words=max_words,
                strict_provenance=strict_provenance,
                strict_tools=strict_tools,
                verify_code=verify_code,
                code_timeout=code_timeout,
                require_dual_coding=require_dual_coding,
            )
            summary.assistant_turns_checked += a_turns
            summary.dual_coding_assistant_turns += dc_turns
            summary.code_snippets_verified += c_ver
            summary.code_snippets_failed += c_fail

            if rec_issues:
                summary.invalid_records += 1
                summary.issues.extend(rec_issues)
            else:
                summary.valid_records += 1
                valid_records.append(rec)

    leak_issues, exact_pairs, near_pairs = detect_cross_split_leakage(
        records_by_split,
        near_dup_threshold=near_dup_threshold,
    )
    summary.exact_leakage_pairs = exact_pairs
    summary.near_dup_leakage_pairs = near_pairs
    summary.issues.extend(leak_issues)

    return summary, valid_records


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate Endymion chat JSONL datasets and optionally prepare length-bucketed mlx-lm splits."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Directory containing train.jsonl, valid.jsonl, and optional test.jsonl.",
    )
    parser.add_argument(
        "--input",
        action="append",
        type=Path,
        default=[],
        help="Individual JSONL file to validate (repeatable).",
    )
    parser.add_argument(
        "--gold-input",
        action="append",
        type=Path,
        default=[],
        help="Gold-session JSONL exported from EndymionApp/EndymionMemory (repeatable; tagged Gold + Apache-2.0).",
    )
    parser.add_argument(
        "--max-words",
        type=int,
        default=220,
        help="Maximum allowed prose words per assistant turn excluding <think> and fenced code blocks (default: 220).",
    )
    parser.add_argument(
        "--strict-provenance",
        action="store_true",
        help="Require explicit Apache-2.0-compatible license and source metadata on every non-gold record.",
    )
    parser.add_argument(
        "--strict-tools",
        action="store_true",
        help="Reject tool calls whose name is not in the 8 canonical Endymion tools.",
    )
    parser.add_argument(
        "--require-dual-coding",
        action="store_true",
        help="Require at least one dual-coding artifact per conversation.",
    )
    parser.add_argument(
        "--verify-code",
        action="store_true",
        help="Compile and execute extracted Python/C/Swift snippets in an isolated sandbox with timeout.",
    )
    parser.add_argument(
        "--code-timeout",
        type=float,
        default=3.0,
        help="Per-snippet sandbox execution timeout in seconds (default: 3.0).",
    )
    parser.add_argument(
        "--near-dup-threshold",
        type=float,
        default=0.80,
        help="5-shingle Jaccard threshold for cross-split near-duplicate leakage (default: 0.80).",
    )
    parser.add_argument(
        "--prepare-splits",
        action="store_true",
        help="Write clean, length-bucketed train.jsonl / valid.jsonl / test.jsonl with 2x Gold upsampling.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Destination directory for --prepare-splits (required when --prepare-splits is set).",
    )
    parser.add_argument(
        "--drop-invalid",
        action="store_true",
        help="When combined with --prepare-splits, filter out invalid records instead of failing on them.",
    )
    parser.add_argument(
        "--gold-weight",
        type=int,
        default=2,
        help="Upsampling multiplier for Gold sessions in train.jsonl (default: 2).",
    )
    parser.add_argument(
        "--valid-ratio",
        type=float,
        default=0.10,
        help="Validation split fraction for --prepare-splits (default: 0.10).",
    )
    parser.add_argument(
        "--test-ratio",
        type=float,
        default=0.05,
        help="Test split fraction for --prepare-splits (default: 0.05).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic random seed for splitting and length-bucketing (default: 42).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON summary.",
    )
    return parser


def _resolve_inputs(args: argparse.Namespace) -> List[Tuple[Path, str, bool]]:
    inputs: List[Tuple[Path, str, bool]] = []
    if args.data_dir is not None:
        for split_name in ("train", "valid", "test"):
            candidate = args.data_dir / f"{split_name}.jsonl"
            if candidate.is_file():
                inputs.append((candidate, split_name, False))
        if not inputs:
            # Record missing train.jsonl so validation reports a clean error.
            inputs.append((args.data_dir / "train.jsonl", "train", False))

    for idx, path in enumerate(args.input):
        stem = path.stem.lower()
        split_name = stem if stem in ("train", "valid", "test") else f"input_{idx}"
        inputs.append((path, split_name, False))

    for idx, path in enumerate(args.gold_input):
        inputs.append((path, f"gold_{idx}", True))

    return inputs


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    inputs = _resolve_inputs(args)
    if not inputs:
        parser.error("Specify at least one of --data-dir, --input, or --gold-input.")
    if args.prepare_splits and args.output_dir is None:
        parser.error("--output-dir is required when --prepare-splits is enabled.")

    summary, valid_records = validate_dataset(
        inputs,
        max_words=args.max_words,
        strict_provenance=args.strict_provenance,
        strict_tools=args.strict_tools,
        verify_code=args.verify_code,
        code_timeout=args.code_timeout,
        near_dup_threshold=args.near_dup_threshold,
        require_dual_coding=args.require_dual_coding,
    )

    manifest: Optional[Dict[str, Any]] = None
    can_prepare = args.prepare_splits and (summary.passed or args.drop_invalid)
    if can_prepare:
        if not valid_records:
            print("Error: zero valid records available to write splits.", file=sys.stderr)
            return 1
        manifest = prepare_splits(
            valid_records,
            args.output_dir,
            valid_ratio=args.valid_ratio,
            test_ratio=args.test_ratio,
            gold_weight=args.gold_weight,
            seed=args.seed,
            near_dup_threshold=args.near_dup_threshold,
        )

    if args.json:
        payload: Dict[str, Any] = {"validation": summary.to_dict()}
        if manifest is not None:
            payload["prepared_splits"] = manifest
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        status = "PASS" if summary.passed else "FAIL"
        print(f"=== Endymion Dataset Validation [{status}] ===")
        print(f"Total Records:           {summary.total_records} (valid: {summary.valid_records}, invalid: {summary.invalid_records})")
        print(f"Gold Records:            {summary.gold_records}")
        print(
            f"Dual-Coding Coverage:    {summary.dual_coding_assistant_turns}/{summary.assistant_turns_checked} assistant turns"
        )
        if args.verify_code:
            print(
                f"Sandboxed Code Checks:   {summary.code_snippets_verified - summary.code_snippets_failed}/{summary.code_snippets_verified} passed"
            )
        print(
            f"Cross-Split Leakage:     exact={summary.exact_leakage_pairs}, near_dup={summary.near_dup_leakage_pairs}"
        )
        if summary.issues:
            print(f"Issues ({len(summary.issues)}):")
            for issue in summary.issues[:50]:
                loc = f"{issue.split}:{issue.line_number}"
                if issue.turn_index is not None:
                    loc += f"[turn {issue.turn_index}]"
                print(f"  - [{issue.code}] {loc}: {issue.message}")
            if len(summary.issues) > 50:
                print(f"  ... ({len(summary.issues) - 50} more issues omitted)")
        if manifest is not None:
            print("")
            print(f"=== Prepared Length-Bucketed Splits -> {args.output_dir} ===")
            for sname in ("train", "valid", "test"):
                sinfo = manifest["splits"][sname]
                print(f"  {sname:5s}: {sinfo['count']} records | buckets={sinfo['length_buckets']}")

    if summary.passed or (args.prepare_splits and args.drop_invalid and manifest is not None):
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
