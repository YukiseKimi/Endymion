#!/usr/bin/env python3
"""Validate Endymion chat JSONL datasets and prepare length-bucketed mlx-lm splits.

Enforces Endymion's Milestone 6 pre-training quality gates:
  1. Schema & role alternation (`system`/`user`/`assistant`/`tool`, valid `tool_calls`).
  2. Apache 2.0 provenance & closed-API contamination guard (unconditionally blocks
     closed-API sources and invalid licenses; `--strict-provenance` requires explicit
     permissive license + source; only explicit `--gold-input` files receive trusted
     Gold status and train-only Gold upsampling).
  3. Pedagogical quality gates aligned with Swift `TurnComplianceAuditor`:
       - Cognitive-load word ceiling (ignoring `<think>` blocks and fenced code blocks)
         and empty visible prose guard (rejecting `<think>`-only assistant turns).
       - Hint Ladder rungs 1–3 spoiler guard with `1..4` rung clamping (allowing worked
         solutions + mandatory transfer checks on rung 4).
       - Dual-coding artifact / `emit_visual_artifact` usage check on core explanation phases.
  4. Exact and near-duplicate leakage detection across all split pairs:
     `(train, valid)`, `(train, test)`, and `(valid, test)`.
  5. Optional `--verify-code` macOS Seatbelt-sandboxed compiler/runner verification
     (Python, C, Swift) matching Swift `CodeSnippetVerifier` isolation: denies network,
     denies external writes, denies real `$HOME` reads before allowing temp workspace,
     wraps `clang`/`swiftc` compiles in Seatbelt, caps stdout/stderr, reaps entire
     process groups in `finally`, and fails closed if `sandbox-exec` is absent.
  6. Optional `--prepare-splits` producing Qwen 3.5 / `mlx_lm.lora`-ready `train.jsonl`,
     `valid.jsonl`, `test.jsonl`: decodes `tool_calls[].function.arguments` to `dict`
     for Qwen 3.5's `chat_template.jinja`, attaches canonical `tools` schemas, expands
     multi-turn dialogues into cumulative per-assistant-turn prefixes within each split
     so `mask_prompt: true` supervises every turn and tool call, applies train-only 2x
     Gold upsampling, and length-buckets sequences.
"""

from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import re
import selectors
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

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

# Canonical OpenAI/Qwen JSON tool schemas matching Sources/EndymionTools/ToolSchemas.swift.
# Shared with generate_synthetic.py and attached to prepared mlx-lm records containing tool_calls
# so training matches Swift inference's `# Tools` prompt header.
ENDYMION_TOOL_SCHEMAS: Tuple[Dict[str, Any], ...] = (
    {
        "type": "function",
        "function": {
            "name": "read_learner_profile",
            "description": "Fetch the learner's anchor domains, pacing, depth target, cognitive budget, and effective analogies.",
            "parameters": {"type": "object", "properties": {}, "required": [], "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_learner_preference",
            "description": "Update a preference axis on LearnerProfile when explicitly requested or strongly evidenced.",
            "parameters": {
                "type": "object",
                "properties": {
                    "field": {
                        "type": "string",
                        "enum": [
                            "anchor_domains",
                            "abstraction_direction",
                            "pacing_mode",
                            "depth_target",
                            "cognitive_budget",
                            "effective_analogies",
                        ],
                    },
                    "value": {
                        "type": "string",
                        "description": "New value (snake_case for enum fields: bottom_up|top_down, socratic|guided|rapid_review, practical_intuition|engineering_implementation|cs_rigor_and_proofs, short|deep_focus).",
                    },
                    "reason": {"type": "string"},
                },
                "required": ["field", "value", "reason"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_concept_state",
            "description": "Look up mastery, prerequisites, unresolved misconceptions, and due FSRS review cards.",
            "parameters": {
                "type": "object",
                "properties": {"concept_query": {"type": "string"}},
                "required": ["concept_query"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "record_learning_event",
            "description": "Atomically update concept mastery, FSRS stability/difficulty, and misconception logs.",
            "parameters": {
                "type": "object",
                "properties": {
                    "concept_id": {"type": "string"},
                    "phase": {
                        "type": "string",
                        "enum": [
                            "warm_up_review",
                            "diagnose_prior",
                            "intuition_and_anchor",
                            "concrete_trace",
                            "active_check",
                            "hint_ladder",
                            "repair_misconception",
                            "formalize_and_name",
                            "transfer_challenge",
                            "consolidate",
                        ],
                    },
                    "outcome": {
                        "type": "string",
                        "enum": ["correct", "partial", "incorrect", "misconception", "skipped"],
                    },
                    "learner_confidence": {"type": "integer", "minimum": 1, "maximum": 3},
                    "misconception": {"type": "string"},
                    "analogy_that_clicked": {"type": "string"},
                },
                "required": ["concept_id", "phase", "outcome"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_study_sources",
            "description": "Run hybrid FTS5 + Accelerate Int8 RRF search over local indexed PDFs, notes, and cached docs.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "domain": {"type": "string"},
                    "tool_version": {"type": "string"},
                    "top_k": {"type": "integer", "minimum": 1, "maximum": 20, "default": 5},
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "emit_visual_artifact",
            "description": "Emit a structured dual-coding visual artifact rendered in Endymion's side canvas.",
            "parameters": {
                "type": "object",
                "properties": {
                    "kind": {
                        "type": "string",
                        "enum": [
                            "mermaid",
                            "memory_layout",
                            "trace_table",
                            "code_diff",
                            "comparison_table",
                        ],
                    },
                    "title": {"type": "string"},
                    "body": {"type": "string"},
                },
                "required": ["kind", "title", "body"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "verify_code_snippet",
            "description": "Compile and run a Swift, C, or Python snippet in an isolated Seatbelt sandbox.",
            "parameters": {
                "type": "object",
                "properties": {
                    "language": {"type": "string", "enum": ["swift", "c", "python"]},
                    "code": {"type": "string"},
                    "expected_output": {"type": "string"},
                },
                "required": ["language", "code"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_latest_docs",
            "description": "Opt-in tool (disabled in Offline Mode) to fetch and locally cache versioned official docs.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url_or_query": {"type": "string"},
                    "tool_name": {"type": "string"},
                    "tool_version": {"type": "string"},
                },
                "required": ["url_or_query", "tool_name", "tool_version"],
                "additionalProperties": False,
            },
        },
    },
)

# Canonical 7 offline Endymion tool schemas matching Swift's
# `EndymionToolCatalog.schemas(includeOnlineTools: false)` (omits `fetch_latest_docs`).
OFFLINE_ENDYMION_TOOL_SCHEMAS: Tuple[Dict[str, Any], ...] = tuple(
    schema
    for schema in ENDYMION_TOOL_SCHEMAS
    if schema["function"]["name"] != "fetch_latest_docs"
)

OFFLINE_ENDYMION_TOOLS = frozenset(
    schema["function"]["name"] for schema in OFFLINE_ENDYMION_TOOL_SCHEMAS
)

ENDYMION_TOOL_SCHEMA_BY_NAME: Dict[str, Dict[str, Any]] = {
    schema["function"]["name"]: schema for schema in ENDYMION_TOOL_SCHEMAS
}

# Discrete allowed values per `update_learner_preference.field` matching `ToolSchemas.swift`.
LEARNER_PREFERENCE_ALLOWED_VALUES: Dict[str, Tuple[str, ...]] = {
    "abstraction_direction": ("bottom_up", "top_down"),
    "pacing_mode": ("socratic", "guided", "rapid_review"),
    "depth_target": ("practical_intuition", "engineering_implementation", "cs_rigor_and_proofs"),
    "cognitive_budget": ("short", "deep_focus"),
}

# String parameters that are allowed to be empty strings (all others must be non-blank per ToolSchemas.swift).
_OPTIONAL_EMPTY_STRING_TOOL_FIELDS = frozenset({
    ("verify_code_snippet", "expected_output"),
})


def validate_tool_call_arguments(tool_name: str, args: Dict[str, Any]) -> List[str]:
    """Validate a decoded tool_call arguments dict against ENDYMION_TOOL_SCHEMAS constraints."""
    schema = ENDYMION_TOOL_SCHEMA_BY_NAME.get(tool_name)
    if schema is None:
        return [f"Unknown tool '{tool_name}'."]

    params = schema.get("function", {}).get("parameters", {})
    properties = params.get("properties") or {}
    required = params.get("required") or []
    additional_allowed = params.get("additionalProperties", True)
    errors: List[str] = []

    missing_keys = [k for k in required if k not in args or args[k] is None]
    if missing_keys:
        errors.append(
            f"Tool '{tool_name}' missing required argument key(s): {', '.join(sorted(missing_keys))}."
        )

    if additional_allowed is False:
        extra_keys = sorted(k for k in args.keys() if k not in properties)
        if extra_keys:
            errors.append(
                f"Tool '{tool_name}' received disallowed extra key(s): {', '.join(extra_keys)} "
                f"(allowed: {', '.join(sorted(properties.keys()))})."
            )

    for key, val in args.items():
        if key not in properties:
            continue
        if val is None and key not in required:
            continue
        prop = properties[key]
        expected_type = prop.get("type")
        if expected_type == "string":
            if not isinstance(val, str):
                errors.append(f"Tool '{tool_name}' argument '{key}' must be a string (got {type(val).__name__}).")
                continue
            if (tool_name, key) not in _OPTIONAL_EMPTY_STRING_TOOL_FIELDS and not val.strip():
                errors.append(f"Tool '{tool_name}' argument '{key}' must be a non-empty string.")
                continue
        elif expected_type == "integer":
            if not isinstance(val, int) or isinstance(val, bool):
                errors.append(f"Tool '{tool_name}' argument '{key}' must be an integer (got {type(val).__name__}).")
                continue
            min_v = prop.get("minimum")
            max_v = prop.get("maximum")
            if min_v is not None and val < min_v:
                errors.append(f"Tool '{tool_name}' argument '{key}'={val} is below minimum {min_v}.")
            if max_v is not None and val > max_v:
                errors.append(f"Tool '{tool_name}' argument '{key}'={val} exceeds maximum {max_v}.")

        enum_vals = prop.get("enum")
        if isinstance(enum_vals, list) and val not in enum_vals:
            errors.append(
                f"Tool '{tool_name}' argument '{key}'={val!r} must be one of {enum_vals}."
            )

    if tool_name == "update_learner_preference":
        field_name = args.get("field")
        field_val = args.get("value")
        if (
            isinstance(field_name, str)
            and isinstance(field_val, str)
            and field_name in LEARNER_PREFERENCE_ALLOWED_VALUES
            and field_val not in LEARNER_PREFERENCE_ALLOWED_VALUES[field_name]
        ):
            allowed = list(LEARNER_PREFERENCE_ALLOWED_VALUES[field_name])
            errors.append(
                f"Tool 'update_learner_preference' value={field_val!r} for field '{field_name}' "
                f"must be one of {allowed}."
            )

    return errors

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
    r"(?:\bhint[_\s-]*rung\s*[:=]\s*|\brung\s*[:=#]?\s*)(-?\d+)\b",
    re.IGNORECASE,
)
INLINE_TARGET_WORDS_RE = re.compile(
    r"\btarget_words\s*[:=]\s*(\d+)\s*(?:\.\.\.|-|–|to)\s*(\d+)\b",
    re.IGNORECASE,
)
INLINE_REQUIRES_VISUAL_RE = re.compile(
    r"\brequires_visual_artifact\s*[:=]\s*(true|false)\b",
    re.IGNORECASE,
)
INLINE_REQUIRES_CHECK_RE = re.compile(
    r"\brequires_check_in_question\s*[:=]\s*(true|false)\b",
    re.IGNORECASE,
)
INLINE_THINKING_BUDGET_ENABLED_RE = re.compile(
    r"(?:^|\r?\n)[ \t]*###\s*Thinking\s+Budget\b[^\r\n]*\r?\n(?:(?![ \t]*###)[^\r\n]*\r?\n)*?[ \t]*enabled\s*[:=]\s*(true|false)\b",
    re.IGNORECASE,
)
ENDYMION_TURN_CONTEXT_RE = re.compile(
    r"<endymion_turn_context>(.*?)</endymion_turn_context>",
    re.DOTALL | re.IGNORECASE,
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

DEFAULT_MAX_OUTPUT_BYTES = 32 * 1024
DEFAULT_SANDBOX_EXEC_PATH = "/usr/bin/sandbox-exec"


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
    # True ONLY when loaded via explicit `--gold-input` (never self-declared from untrusted `--input`).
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
    stdout_truncated: bool = False
    stderr_truncated: bool = False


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


def contains_think_tags(text: str) -> bool:
    """Return True if `text` contains `<think>` or `</think>` (case-insensitive)."""
    lower = text.lower()
    return "<think>" in lower or "</think>" in lower


def has_closed_nonempty_think_block(text: str) -> bool:
    """Return True iff `text` starts with one exact lowercase, closed, non-empty `<think>...</think>` block."""
    stripped = text.lstrip()
    if not stripped.startswith("<think>"):
        return False
    lower = stripped.lower()
    if lower.count("<think>") != 1 or lower.count("</think>") != 1:
        return False
    close_idx = stripped.find("</think>", len("<think>"))
    if close_idx == -1:
        return False
    inner = stripped[len("<think>") : close_idx].strip()
    return bool(inner)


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
    return len(prose_only.split())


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
# Provenance & Trusted Gold enforcement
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


def check_provenance(
    record: Dict[str, Any],
    *,
    strict_provenance: bool,
    trusted_gold: bool = False,
) -> List[Tuple[str, str]]:
    """Return list of `(issue_code, message)` for provenance/license violations.

    `trusted_gold` MUST ONLY be True for records explicitly passed via `--gold-input`.
    Untrusted `--input` records can NEVER self-declare Gold status to bypass provenance.
    """
    issues: List[Tuple[str, str]] = []
    prov = _collect_provenance_strings(record)

    # 1. Always reject closed-API / non-permissive contamination on every record (including gold).
    for key_path, value in prov.items():
        for tag, pattern in BANNED_PROVENANCE_PATTERNS:
            if pattern.search(value):
                issues.append((
                    "closed_api_contamination",
                    f"Disallowed closed-API or non-Apache-2.0 provenance ({tag}) in {key_path}='{value}'",
                ))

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

    # 2. Whenever a `license` field is present on ANY record (even trusted gold), validate it.
    if license_val is not None and license_val.strip().lower() not in ALLOWED_LICENSES:
        issues.append((
            "invalid_license",
            f"License '{license_val}' is not in the Apache-2.0-compatible allowlist.",
        ))

    # 3. Under --strict-provenance, require explicit license + source on non-trusted-gold records.
    if strict_provenance and not trusted_gold:
        if not license_val:
            issues.append((
                "missing_license",
                "Missing required Apache-2.0-compatible `license` field under --strict-provenance.",
            ))
        if not source_val:
            issues.append((
                "missing_source",
                "Missing required `source` provenance field under --strict-provenance.",
            ))

    return issues


# ---------------------------------------------------------------------------
# Hardened Seatbelt sandboxed code execution (`--verify-code`)
# Matches Sources/EndymionTools/CodeSnippetVerifier.swift security posture.
# ---------------------------------------------------------------------------

@dataclass
class _ToolchainPaths:
    swiftc_path: str
    clang_path: str
    python3_path: str
    sdk_root: Optional[str]


_CACHED_TOOLCHAIN: Optional[_ToolchainPaths] = None


def _xcrun_query(args: Sequence[str]) -> Optional[str]:
    xcrun = "/usr/bin/xcrun"
    if not (os.path.isfile(xcrun) and os.access(xcrun, os.X_OK)):
        return None
    try:
        proc = subprocess.run(
            [xcrun] + list(args),
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0:
        return None
    out = proc.stdout.strip()
    return out or None


def _resolve_host_toolchain() -> _ToolchainPaths:
    """Resolve real Xcode/system binaries via xcrun so Seatbelt skips xcrun shims and $HOME venvs."""
    global _CACHED_TOOLCHAIN
    if _CACHED_TOOLCHAIN is not None:
        return _CACHED_TOOLCHAIN

    swiftc = _xcrun_query(["--find", "swiftc"]) or "/usr/bin/swiftc"
    clang = _xcrun_query(["--find", "clang"]) or "/usr/bin/clang"
    # Explicitly prefer macOS system / Xcode python3 rather than sys.executable (which may live under $HOME/.venv).
    python3 = "/usr/bin/python3"
    if not (os.path.isfile(python3) and os.access(python3, os.X_OK)):
        python3 = _xcrun_query(["--find", "python3"]) or shutil.which("python3") or "/usr/bin/python3"
    else:
        resolved_xcrun_py = _xcrun_query(["--find", "python3"])
        if resolved_xcrun_py and os.path.isfile(resolved_xcrun_py) and os.access(resolved_xcrun_py, os.X_OK):
            # Only use xcrun python3 if it lives outside real $HOME (e.g. inside Xcode.app).
            real_home = os.path.realpath(os.path.expanduser("~"))
            real_py = os.path.realpath(resolved_xcrun_py)
            if not (real_py == real_home or real_py.startswith(real_home + os.sep)):
                python3 = real_py

    sdk_root = _xcrun_query(["--show-sdk-path"])
    _CACHED_TOOLCHAIN = _ToolchainPaths(
        swiftc_path=swiftc,
        clang_path=clang,
        python3_path=python3,
        sdk_root=sdk_root,
    )
    return _CACHED_TOOLCHAIN


def _escape_seatbelt(path: str) -> str:
    return path.replace("\\", "\\\\").replace('"', '\\"')


def _seatbelt_profile(workspace_dir: str, real_home_dir: str) -> str:
    """Build Seatbelt profile denying network, external writes, and real `$HOME` reads."""
    escaped_work = _escape_seatbelt(workspace_dir)
    escaped_home = _escape_seatbelt(real_home_dir)
    return (
        "(version 1)\n"
        "(allow default)\n"
        "(deny network*)\n"
        "(deny file-write*)\n"
        f'(allow file-write* (subpath "{escaped_work}"))\n'
        "(allow file-write-data\n"
        '    (literal "/dev/null")\n'
        '    (literal "/dev/zero")\n'
        '    (literal "/dev/dtracehelper"))\n'
        f'(deny file-read* (subpath "{escaped_home}"))\n'
        f'(allow file-read* (subpath "{escaped_work}"))\n'
    )


def _restore_writable_tree(root: Path) -> None:
    """Restore owner rwx/rw permissions recursively (ignoring symlinks) before temp dir removal."""
    try:
        st = os.lstat(root)
    except OSError:
        return
    if stat.S_ISLNK(st.st_mode):
        return
    if stat.S_ISDIR(st.st_mode):
        try:
            os.chmod(root, 0o700)
        except OSError:
            pass
        try:
            entries = list(root.iterdir())
        except OSError:
            return
        for child in entries:
            _restore_writable_tree(child)
    else:
        try:
            os.chmod(root, 0o600)
        except OSError:
            pass


def _run_subprocess_with_pg_timeout(
    cmd: List[str],
    *,
    cwd: Path,
    timeout_seconds: float,
    env: Dict[str, str],
    max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
) -> Tuple[int, str, str, bool, bool, bool]:
    """Run `cmd` in its own process group with bounded output capture and guaranteed group reaping.

    Returns `(exit_code, stdout, stderr, timed_out, stdout_truncated, stderr_truncated)`.
    """
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
        start_new_session=True,
    )
    assert proc.stdout is not None and proc.stderr is not None

    stdout_chunks: List[bytes] = []
    stderr_chunks: List[bytes] = []
    stdout_bytes = 0
    stderr_bytes = 0
    stdout_truncated = False
    stderr_truncated = False
    timed_out = False

    selector = selectors.DefaultSelector()
    try:
        os.set_blocking(proc.stdout.fileno(), False)
        os.set_blocking(proc.stderr.fileno(), False)
        selector.register(proc.stdout, selectors.EVENT_READ, data="stdout")
        selector.register(proc.stderr, selectors.EVENT_READ, data="stderr")

        deadline = time.monotonic() + max(0.05, float(timeout_seconds))

        while selector.get_map():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                timed_out = True
                break
            events = selector.select(timeout=min(remaining, 0.05))
            if not events:
                if proc.poll() is not None:
                    # Process exited; perform one final non-blocking drain before exiting loop.
                    for key in list(selector.get_map().values()):
                        fd = key.fileobj.fileno()
                        while True:
                            try:
                                chunk = os.read(fd, 4096)
                            except BlockingIOError:
                                break
                            except OSError:
                                chunk = b""
                            if not chunk:
                                selector.unregister(key.fileobj)
                                break
                            if key.data == "stdout":
                                if stdout_bytes < max_output_bytes:
                                    take = chunk[: max_output_bytes - stdout_bytes]
                                    stdout_chunks.append(take)
                                    stdout_bytes += len(take)
                                    if len(take) < len(chunk):
                                        stdout_truncated = True
                                else:
                                    stdout_truncated = True
                            else:
                                if stderr_bytes < max_output_bytes:
                                    take = chunk[: max_output_bytes - stderr_bytes]
                                    stderr_chunks.append(take)
                                    stderr_bytes += len(take)
                                    if len(take) < len(chunk):
                                        stderr_truncated = True
                                else:
                                    stderr_truncated = True
                    break
                continue

            for key, _ in events:
                fd = key.fileobj.fileno()
                try:
                    chunk = os.read(fd, 4096)
                except BlockingIOError:
                    continue
                except OSError:
                    chunk = b""
                if not chunk:
                    selector.unregister(key.fileobj)
                    continue
                if key.data == "stdout":
                    if stdout_bytes < max_output_bytes:
                        take = chunk[: max_output_bytes - stdout_bytes]
                        stdout_chunks.append(take)
                        stdout_bytes += len(take)
                        if len(take) < len(chunk):
                            stdout_truncated = True
                    else:
                        stdout_truncated = True
                else:
                    if stderr_bytes < max_output_bytes:
                        take = chunk[: max_output_bytes - stderr_bytes]
                        stderr_chunks.append(take)
                        stderr_bytes += len(take)
                        if len(take) < len(chunk):
                            stderr_truncated = True
                    else:
                        stderr_truncated = True

        if not timed_out and proc.poll() is None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                timed_out = True
            else:
                try:
                    proc.wait(timeout=remaining)
                except subprocess.TimeoutExpired:
                    timed_out = True

        exit_code = -9 if timed_out else (proc.returncode if proc.returncode is not None else -1)
    finally:
        # Unconditionally kill the entire process group (pgid == proc.pid because start_new_session=True)
        # so orphaned grandchildren are ALWAYS reaped even if proc.pid already exited.
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            pass
        try:
            selector.close()
        except OSError:
            pass
        try:
            proc.stdout.close()
        except OSError:
            pass
        try:
            proc.stderr.close()
        except OSError:
            pass
        try:
            proc.wait(timeout=2.0)
        except (subprocess.TimeoutExpired, OSError):
            pass

    stdout_str = b"".join(stdout_chunks).decode("utf-8", errors="replace")
    stderr_str = b"".join(stderr_chunks).decode("utf-8", errors="replace")
    return exit_code, stdout_str, stderr_str, timed_out, stdout_truncated, stderr_truncated


def verify_code_snippet_sandboxed(
    language: str,
    code: str,
    expected_output: Optional[str] = None,
    *,
    compile_timeout: float = 15.0,
    run_timeout: float = 3.0,
    max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
    allow_unsandboxed: bool = False,
    sandbox_exec_path: str = DEFAULT_SANDBOX_EXEC_PATH,
) -> CodeExecutionResult:
    """Compile (if C/Swift) and run a snippet inside a Seatbelt-isolated workspace with timeout."""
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

    has_seatbelt = (
        platform.system() == "Darwin"
        and os.path.isfile(sandbox_exec_path)
        and os.access(sandbox_exec_path, os.X_OK)
    )
    if not has_seatbelt and not allow_unsandboxed:
        return CodeExecutionResult(
            language=lang,
            succeeded=False,
            timed_out=False,
            compile_exit_code=None,
            run_exit_code=None,
            stdout="",
            stderr="",
            expected_output_matched=False if expected_output is not None else None,
            error_detail=(
                f"Required macOS Seatbelt binary '{sandbox_exec_path}' is unavailable; refusing to execute "
                "untrusted code unsandboxed (pass --allow-unsandboxed-code-verify only in an isolated container)."
            ),
        )

    toolchain = _resolve_host_toolchain()
    real_home = os.path.realpath(os.path.expanduser("~"))
    raw_tmp = tempfile.mkdtemp(prefix="endymion-verify-")
    tmp_dir = Path(os.path.realpath(raw_tmp))
    try:
        os.chmod(tmp_dir, 0o700)
        profile = _seatbelt_profile(str(tmp_dir), real_home)

        base_env: Dict[str, str] = {
            "PATH": "/usr/bin:/bin:/usr/sbin:/sbin",
            "HOME": str(tmp_dir),
            "TMPDIR": str(tmp_dir),
            "LANG": "en_US.UTF-8",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        compile_env = dict(base_env)
        if toolchain.sdk_root:
            compile_env["SDKROOT"] = toolchain.sdk_root

        def wrap_sandbox(cmd: List[str]) -> List[str]:
            if has_seatbelt:
                return [sandbox_exec_path, "-p", profile] + cmd
            return cmd

        compile_exit: Optional[int] = None
        run_cmd: List[str]

        if lang == "python":
            if not (os.path.isfile(toolchain.python3_path) and os.access(toolchain.python3_path, os.X_OK)):
                return CodeExecutionResult(
                    language="python",
                    succeeded=False,
                    timed_out=False,
                    compile_exit_code=None,
                    run_exit_code=None,
                    stdout="",
                    stderr="",
                    expected_output_matched=False if expected_output is not None else None,
                    error_detail=f"python3 executable not found at '{toolchain.python3_path}'",
                )
            src = tmp_dir / "main.py"
            src.write_text(code, encoding="utf-8")
            run_cmd = wrap_sandbox([toolchain.python3_path, "-I", "-B", str(src)])
        elif lang == "c":
            if not (os.path.isfile(toolchain.clang_path) and os.access(toolchain.clang_path, os.X_OK)):
                return CodeExecutionResult(
                    language="c",
                    succeeded=False,
                    timed_out=False,
                    compile_exit_code=None,
                    run_exit_code=None,
                    stdout="",
                    stderr="",
                    expected_output_matched=False if expected_output is not None else None,
                    error_detail=f"clang executable not found at '{toolchain.clang_path}'",
                )
            src = tmp_dir / "main.c"
            binary = tmp_dir / "snippet"
            src.write_text(code, encoding="utf-8")
            rc, c_out, c_err, timed_out, c_out_trunc, c_err_trunc = _run_subprocess_with_pg_timeout(
                wrap_sandbox([toolchain.clang_path, "-std=c17", "-O0", "-Wall", str(src), "-o", str(binary)]),
                cwd=tmp_dir,
                timeout_seconds=compile_timeout,
                env=compile_env,
                max_output_bytes=max_output_bytes,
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
                    expected_output_matched=False if expected_output is not None else None,
                    error_detail="C compilation failed" if not timed_out else "C compilation timed out",
                    stdout_truncated=c_out_trunc,
                    stderr_truncated=c_err_trunc,
                )
            run_cmd = wrap_sandbox([str(binary)])
        else:  # swift
            if not (os.path.isfile(toolchain.swiftc_path) and os.access(toolchain.swiftc_path, os.X_OK)):
                return CodeExecutionResult(
                    language="swift",
                    succeeded=False,
                    timed_out=False,
                    compile_exit_code=None,
                    run_exit_code=None,
                    stdout="",
                    stderr="",
                    expected_output_matched=False if expected_output is not None else None,
                    error_detail=f"swiftc executable not found at '{toolchain.swiftc_path}'",
                )
            src = tmp_dir / "main.swift"
            binary = tmp_dir / "snippet"
            module_cache = tmp_dir / "module-cache"
            src.write_text(code, encoding="utf-8")
            rc, c_out, c_err, timed_out, c_out_trunc, c_err_trunc = _run_subprocess_with_pg_timeout(
                wrap_sandbox([
                    toolchain.swiftc_path,
                    "-Onone",
                    "-module-cache-path",
                    str(module_cache),
                    str(src),
                    "-o",
                    str(binary),
                ]),
                cwd=tmp_dir,
                timeout_seconds=compile_timeout,
                env=compile_env,
                max_output_bytes=max_output_bytes,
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
                    expected_output_matched=False if expected_output is not None else None,
                    error_detail="Swift compilation failed" if not timed_out else "Swift compilation timed out",
                    stdout_truncated=c_out_trunc,
                    stderr_truncated=c_err_trunc,
                )
            run_cmd = wrap_sandbox([str(binary)])

        run_rc, r_out, r_err, timed_out, r_out_trunc, r_err_trunc = _run_subprocess_with_pg_timeout(
            run_cmd,
            cwd=tmp_dir,
            timeout_seconds=run_timeout,
            env=base_env,
            max_output_bytes=max_output_bytes,
        )
        ran_cleanly = (not timed_out) and (run_rc == 0)
        expected_ok: Optional[bool] = None
        if expected_output is not None:
            if not ran_cleanly or r_out_trunc:
                expected_ok = False
            else:
                expected_ok = (
                    r_out.replace("\r\n", "\n").strip()
                    == expected_output.replace("\r\n", "\n").strip()
                )

        succeeded = ran_cleanly and (expected_ok is not False)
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
                    "Output truncated before matching expected_output"
                    if (expected_ok is False and r_out_trunc)
                    else (
                        f"Expected output mismatch: expected {expected_output!r}, got {r_out.strip()!r}"
                        if expected_ok is False
                        else (f"Process exited with status {run_rc}" if run_rc != 0 else None)
                    )
                )
            ),
            stdout_truncated=r_out_trunc,
            stderr_truncated=r_err_trunc,
        )
    finally:
        _restore_writable_tree(tmp_dir)
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _extract_fenced_runnable_snippets(msg: Dict[str, Any]) -> List[Tuple[str, str, Optional[str], str]]:
    """Extract runnable fenced Python/C/Swift blocks from an assistant message's prose."""
    snippets: List[Tuple[str, str, Optional[str], str]] = []
    content = msg.get("content")
    if not isinstance(content, str) or not content:
        return snippets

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


def _collect_verify_tool_calls_with_outcomes(
    messages: Sequence[Dict[str, Any]],
) -> List[Tuple[int, str, str, Optional[str], Optional[bool]]]:
    """Pair each `verify_code_snippet` tool call with its recorded `role: "tool"` outcome.

    Returns `(turn_idx, language, code, expected_output, recorded_succeeded)` tuples.
    """
    paired: List[Tuple[int, str, str, Optional[str], Optional[bool]]] = []

    for idx, msg in enumerate(messages):
        if not isinstance(msg, dict) or msg.get("role") != "assistant":
            continue
        tool_calls = msg.get("tool_calls")
        if not isinstance(tool_calls, list) or not tool_calls:
            continue

        # Gather contiguous following `role: "tool"` responses for this assistant turn
        following_tools: List[Dict[str, Any]] = []
        scan = idx + 1
        while scan < len(messages) and isinstance(messages[scan], dict) and messages[scan].get("role") == "tool":
            following_tools.append(messages[scan])
            scan += 1

        by_call_id: Dict[str, Dict[str, Any]] = {}
        for tmsg in following_tools:
            tid = tmsg.get("tool_call_id")
            if isinstance(tid, str) and tid:
                by_call_id[tid] = tmsg

        # Match verify_code_snippet calls either by tool_call_id or positional tool response order
        for pos, call in enumerate(tool_calls):
            name, args, err = _extract_tool_call_info(call)
            if err is not None or name != "verify_code_snippet" or not isinstance(args, dict):
                continue
            lang = args.get("language")
            code = args.get("code")
            expected = args.get("expected_output")
            if not (isinstance(lang, str) and isinstance(code, str) and code.strip()):
                continue

            matched_tool_msg: Optional[Dict[str, Any]] = None
            call_id = call.get("id") if isinstance(call, dict) else None
            if isinstance(call_id, str) and call_id in by_call_id:
                matched_tool_msg = by_call_id[call_id]
            elif pos < len(following_tools):
                cand = following_tools[pos]
                cand_name = cand.get("name")
                if cand_name in (None, "verify_code_snippet"):
                    matched_tool_msg = cand

            recorded_succeeded: Optional[bool] = None
            if matched_tool_msg is not None and isinstance(matched_tool_msg.get("content"), str):
                try:
                    payload = json.loads(matched_tool_msg["content"])
                    if isinstance(payload, dict) and isinstance(payload.get("succeeded"), bool):
                        recorded_succeeded = payload["succeeded"]
                except json.JSONDecodeError:
                    pass

            paired.append((
                idx,
                lang,
                code,
                str(expected) if expected is not None else None,
                recorded_succeeded,
            ))

    return paired


# ---------------------------------------------------------------------------
# Per-record validation
# ---------------------------------------------------------------------------

def _infer_turn_pedagogy(
    record: Dict[str, Any],
    messages: Sequence[Dict[str, Any]],
    turn_idx: int,
) -> Tuple[Optional[str], Optional[int], Optional[int], bool, Optional[bool], Optional[bool], Optional[bool]]:
    """Infer `(phase, hint_rung, per_turn_max_words, requires_visual_artifact, explicit_requires_visual, explicit_requires_check, explicit_thinking_enabled)`."""
    msg = messages[turn_idx]
    meta = record.get("metadata") if isinstance(record.get("metadata"), dict) else {}

    phase: Optional[str] = None
    hint_rung: Optional[int] = None
    turn_max_words: Optional[int] = None
    requires_visual = False
    explicit_requires_visual: Optional[bool] = None
    explicit_requires_check: Optional[bool] = None
    explicit_thinking_enabled: Optional[bool] = None

    if isinstance(msg.get("phase"), str):
        phase = msg["phase"].strip().lower()
    if isinstance(msg.get("hint_rung"), int) and not isinstance(msg.get("hint_rung"), bool):
        hint_rung = msg["hint_rung"]
    if isinstance(msg.get("max_words"), int) and not isinstance(msg.get("max_words"), bool):
        turn_max_words = msg["max_words"]
    if isinstance(msg.get("requires_visual_artifact"), bool):
        explicit_requires_visual = msg["requires_visual_artifact"]
        requires_visual = explicit_requires_visual
    if isinstance(msg.get("requires_check_in_question"), bool):
        explicit_requires_check = msg["requires_check_in_question"]

    turn_phases = meta.get("turn_phases")
    if isinstance(turn_phases, dict) and str(turn_idx) in turn_phases:
        entry = turn_phases[str(turn_idx)]
        if isinstance(entry, str) and phase is None:
            phase = entry.strip().lower()
        elif isinstance(entry, dict):
            if phase is None and isinstance(entry.get("phase"), str):
                phase = entry["phase"].strip().lower()
            if hint_rung is None and isinstance(entry.get("hint_rung"), int) and not isinstance(entry.get("hint_rung"), bool):
                hint_rung = entry["hint_rung"]
            if explicit_requires_visual is None and isinstance(entry.get("requires_visual_artifact"), bool):
                explicit_requires_visual = entry["requires_visual_artifact"]
                requires_visual = explicit_requires_visual
            if explicit_requires_check is None and isinstance(entry.get("requires_check_in_question"), bool):
                explicit_requires_check = entry["requires_check_in_question"]

    if phase is None and isinstance(meta.get("phase"), str):
        phase = meta["phase"].strip().lower()
    if hint_rung is None and isinstance(meta.get("hint_rung"), int) and not isinstance(meta.get("hint_rung"), bool):
        hint_rung = meta["hint_rung"]

    for back in range(turn_idx - 1, -1, -1):
        prev_role = messages[back].get("role")
        if prev_role == "user":
            prev_text = messages[back].get("content", "")
            if isinstance(prev_text, str):
                # When Swift PromptCompiler's `<endymion_turn_context>` block is present,
                # restrict metadata regexes strictly to that block so learner prose like
                # "phase: prepare" or "rung 2" never corrupts turn pedagogy detection.
                ctx_match = ENDYMION_TURN_CONTEXT_RE.search(prev_text)
                metadata_text = ctx_match.group(1) if ctx_match is not None else prev_text
                if phase is None:
                    m_phase = INLINE_PHASE_RE.search(metadata_text)
                    if m_phase:
                        phase = m_phase.group(1).strip().lower()
                if hint_rung is None:
                    m_rung = INLINE_HINT_RUNG_RE.search(metadata_text)
                    if m_rung:
                        hint_rung = int(m_rung.group(1))
                if (
                    "### Turn Budget" in metadata_text
                    or "target_words:" in metadata_text
                    or "requires_visual_artifact:" in metadata_text
                ):
                    if turn_max_words is None:
                        m_words = INLINE_TARGET_WORDS_RE.search(metadata_text)
                        if m_words:
                            parsed_hi = int(m_words.group(2))
                            if parsed_hi > 0:
                                turn_max_words = parsed_hi
                    if explicit_requires_visual is None:
                        m_vis = INLINE_REQUIRES_VISUAL_RE.search(metadata_text)
                        if m_vis:
                            explicit_requires_visual = m_vis.group(1).lower() == "true"
                            requires_visual = explicit_requires_visual
                    if explicit_requires_check is None:
                        m_chk = INLINE_REQUIRES_CHECK_RE.search(metadata_text)
                        if m_chk:
                            explicit_requires_check = m_chk.group(1).lower() == "true"
                if ctx_match is not None and explicit_thinking_enabled is None:
                    m_think = INLINE_THINKING_BUDGET_ENABLED_RE.search(metadata_text)
                    if m_think:
                        explicit_thinking_enabled = m_think.group(1).lower() == "true"
            break
        if prev_role == "system":
            break

    if explicit_requires_visual is None and phase in CORE_EXPLANATION_PHASES:
        requires_visual = True

    return (
        phase,
        hint_rung,
        turn_max_words,
        requires_visual,
        explicit_requires_visual,
        explicit_requires_check,
        explicit_thinking_enabled,
    )


def validate_record(
    loaded: LoadedRecord,
    *,
    max_words: int = 220,
    strict_provenance: bool = False,
    strict_tools: bool = False,
    verify_code: bool = False,
    code_timeout: float = 3.0,
    allow_unsandboxed_code: bool = False,
    require_dual_coding: bool = False,
    allow_prefix_tool_targets: bool = False,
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

    declared_tool_names: Optional[Set[str]] = None
    raw_tools = record.get("tools")
    if isinstance(raw_tools, list) and raw_tools:
        parsed_declared = {
            t["function"]["name"].strip()
            for t in raw_tools
            if isinstance(t, dict)
            and isinstance(t.get("function"), dict)
            and isinstance(t["function"].get("name"), str)
            and t["function"]["name"].strip()
        }
        if parsed_declared:
            declared_tool_names = parsed_declared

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

        turn_pedagogy: Optional[
            Tuple[Optional[str], Optional[int], Optional[int], bool, Optional[bool], Optional[bool], Optional[bool]]
        ] = None
        if role == "assistant":
            turn_pedagogy = _infer_turn_pedagogy(record, messages, idx)

        if tool_calls is not None:
            if not isinstance(tool_calls, list) or not tool_calls:
                add_issue("invalid_tool_calls", "'tool_calls' must be a non-empty array of tool call objects.", idx)
            else:
                turn_explicit_requires_visual = turn_pedagogy[4] if turn_pedagogy is not None else None
                for call in tool_calls:
                    t_name, t_args, t_err = _extract_tool_call_info(call)
                    if t_err is not None:
                        add_issue("invalid_tool_call_entry", t_err, idx)
                    else:
                        if strict_tools:
                            if t_name not in CANONICAL_ENDYMION_TOOLS:
                                add_issue(
                                    "unknown_tool_name",
                                    f"Tool '{t_name}' is not one of the 8 canonical Endymion tools.",
                                    idx,
                                )
                            else:
                                if declared_tool_names is not None and t_name not in declared_tool_names:
                                    add_issue(
                                        "undeclared_tool_call",
                                        f"Tool '{t_name}' is not declared in this record's `tools` list ({sorted(declared_tool_names)}).",
                                        idx,
                                    )
                                if t_name is not None and isinstance(t_args, dict):
                                    for arg_err in validate_tool_call_arguments(t_name, t_args):
                                        add_issue("invalid_tool_arguments", arg_err, idx)
                        if (
                            role == "assistant"
                            and t_name == "emit_visual_artifact"
                            and turn_explicit_requires_visual is False
                        ):
                            add_issue(
                                "spurious_visual_artifact",
                                "Assistant called `emit_visual_artifact` on a turn with `requires_visual_artifact: false`.",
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
            assert turn_pedagogy is not None
            (
                phase,
                hint_rung,
                turn_max_words,
                requires_visual,
                _,
                explicit_requires_check,
                explicit_thinking_enabled,
            ) = turn_pedagogy

            visible_after_think = strip_thinking_blocks(content) if content.strip() else ""
            awaiting_tool_response = has_valid_tool_calls and not visible_after_think
            prev_assistant_had_tools = has_valid_tool_calls

            next_is_tool = (
                idx + 1 < len(messages)
                and isinstance(messages[idx + 1], dict)
                and messages[idx + 1].get("role") == "tool"
            )
            is_tool_prefix_target = allow_prefix_tool_targets and has_valid_tool_calls and idx == len(messages) - 1
            is_final_prose_turn = bool(visible_after_think) and not (
                has_valid_tool_calls and (next_is_tool or is_tool_prefix_target)
            )

            # Enforce `### Thinking Budget` contract on assistant `tool_calls` turns as well
            # (keeps Qwen 3.5 `<think>\n` BPE alignment identical across tool calls and final prose).
            if has_valid_tool_calls and not is_final_prose_turn:
                if explicit_thinking_enabled is True and not has_closed_nonempty_think_block(content):
                    add_issue(
                        "missing_think_block_when_enabled",
                        "Turn has `### Thinking Budget` with `enabled: true`, but assistant tool-call turn lacks a non-empty closed `<think>...</think>` block.",
                        idx,
                    )
                elif explicit_thinking_enabled is False and contains_think_tags(content):
                    add_issue(
                        "unexpected_think_block_when_disabled",
                        "Turn has `### Thinking Budget` with `enabled: false`, but assistant tool-call turn contains `<think>` tags.",
                        idx,
                    )

            # Pedagogical checks apply to learner-facing assistant prose turns
            if content.strip():
                if not visible_after_think and not has_valid_tool_calls:
                    assistant_turns_checked += 1
                    add_issue(
                        "empty_visible_prose",
                        "Assistant turn has 0 visible words after stripping `<think>` blocks.",
                        idx,
                    )
                elif visible_after_think:
                    effective_cap = turn_max_words if turn_max_words is not None else max_words
                    prose_words = count_prose_words(content)
                    if prose_words > effective_cap:
                        add_issue(
                            "word_ceiling_exceeded",
                            f"Assistant prose is {prose_words} words (excluding <think> and code fences), exceeding ceiling {effective_cap}.",
                            idx,
                        )

                    # Hint Ladder Rungs 1–3 spoiler guard (clamp rung to 1..4 matching Swift TurnComplianceAuditor).
                    # Guard `hint_rung >= 1` so non-hint PromptCompiler turns carrying `hint_rung: 0`
                    # (e.g. `phase: formalizeAndName, hint_rung: 0`) are not misclassified as hint turns.
                    is_hint_turn = (phase in ("hint_ladder", "hintladder")) or (
                        hint_rung is not None and hint_rung >= 1
                    )
                    if is_hint_turn:
                        raw_rung = hint_rung if hint_rung is not None else 1
                        clamped_rung = min(max(raw_rung, 1), 4)
                        if clamped_rung in (1, 2, 3):
                            matched = detect_hint_spoiler(content)
                            if matched is not None:
                                add_issue(
                                    "hint_ladder_spoiler",
                                    f"Hint Ladder rung {clamped_rung} reveals answer (matched phrase '{matched}').",
                                    idx,
                                )
                        elif is_final_prose_turn and clamped_rung == 4 and not contains_check_in_question(content):
                            add_issue(
                                "rung4_missing_transfer_check",
                                "Hint Ladder rung 4 worked solution must end with a follow-up transfer check question.",
                                idx,
                            )

                    if is_final_prose_turn:
                        assistant_turns_checked += 1
                        if explicit_thinking_enabled is True and not has_closed_nonempty_think_block(content):
                            add_issue(
                                "missing_think_block_when_enabled",
                                "Turn has `### Thinking Budget` with `enabled: true`, but final assistant prose lacks a non-empty closed `<think>...</think>` block.",
                                idx,
                            )
                        elif explicit_thinking_enabled is False and contains_think_tags(content):
                            add_issue(
                                "unexpected_think_block_when_disabled",
                                "Turn has `### Thinking Budget` with `enabled: false`, but final assistant prose contains `<think>` tags.",
                                idx,
                            )
                        if explicit_requires_check is True and not contains_check_in_question(content):
                            add_issue(
                                "missing_check_in_question",
                                "Turn budget has `requires_check_in_question: true` but assistant prose lacks a learner-facing question.",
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

            # Verify runnable fenced code blocks in prose
            if verify_code and content.strip():
                for lang, code, expected, origin in _extract_fenced_runnable_snippets(msg):
                    res = verify_code_snippet_sandboxed(
                        lang,
                        code,
                        expected_output=expected,
                        run_timeout=code_timeout,
                        allow_unsandboxed=allow_unsandboxed_code,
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

    # Verify `verify_code_snippet` tool calls paired with their recorded `role: "tool"` outcomes.
    # Earlier failing attempts explicitly recorded as `succeeded: false` are allowed when followed
    # by a later recovery attempt; the final attempt (and any attempt recorded `succeeded: true`)
    # MUST pass live sandbox verification.
    if verify_code:
        paired_calls = _collect_verify_tool_calls_with_outcomes(messages)
        for pos, (turn_idx, lang, code, expected, recorded_succeeded) in enumerate(paired_calls):
            is_last_call = (pos == len(paired_calls) - 1)
            res = verify_code_snippet_sandboxed(
                lang,
                code,
                expected_output=expected,
                run_timeout=code_timeout,
                allow_unsandboxed=allow_unsandboxed_code,
            )
            code_verified += 1
            if recorded_succeeded is False and not is_last_call:
                # Expected failing attempt inside a `code_verifier_recovery` trajectory.
                if res.succeeded:
                    code_failed += 1
                    add_issue(
                        "code_verification_mismatch",
                        f"Earlier recovery attempt for {lang} recorded succeeded=false but actually passed live verification.",
                        turn_idx,
                    )
                continue

            if not res.succeeded:
                code_failed += 1
                detail = res.error_detail or res.stderr.strip() or "execution failed"
                add_issue(
                    "code_verification_failed",
                    f"Code verification failed for {lang} (verify_code_snippet tool call): {detail}",
                    turn_idx,
                )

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
            elif awaiting_tool_response and not allow_prefix_tool_targets:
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
# Leakage detection across ALL split pairs: (train, valid), (train, test), (valid, test)
# ---------------------------------------------------------------------------

def _normalize_for_fingerprint(text: str) -> str:
    lowered = text.lower()
    alnum = re.sub(r"[^a-z0-9\s]+", " ", lowered)
    return " ".join(alnum.split())


def _conversation_text(
    record: Dict[str, Any],
    roles: Optional[Set[str]] = None,
    *,
    strip_turn_context: bool = False,
) -> str:
    parts: List[str] = []
    for msg in record.get("messages") or []:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        if roles is not None and role not in roles:
            continue
        content = msg.get("content")
        if isinstance(content, str) and content.strip():
            cleaned = strip_thinking_blocks(content)
            if strip_turn_context and role == "user":
                cleaned = ENDYMION_TURN_CONTEXT_RE.sub(" ", cleaned).strip()
            if cleaned:
                parts.append(cleaned)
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


def _record_leakage_features(rec: LoadedRecord) -> Tuple[str, Optional[str], Set[str], Set[str]]:
    # Exclude shared static `system` prompt and `<endymion_turn_context>` metadata blocks so distinct
    # dialogues using Endymion's canonical PromptCompiler headers never collapse into one cluster.
    full_norm = _conversation_text(rec.raw, roles={"user", "assistant"}, strip_turn_context=True)
    user_norm = _conversation_text(rec.raw, roles={"user"}, strip_turn_context=True)
    full_fp = hashlib.sha256(full_norm.encode("utf-8")).hexdigest()
    user_fp = hashlib.sha256(user_norm.encode("utf-8")).hexdigest() if user_norm else None
    return full_fp, user_fp, _word_shingles(full_norm), _word_shingles(user_norm)


def _compare_split_pair(
    left_name: str,
    left_records: Sequence[LoadedRecord],
    right_name: str,
    right_records: Sequence[LoadedRecord],
    *,
    near_dup_threshold: float,
) -> Tuple[List[ValidationIssue], int, int]:
    issues: List[ValidationIssue] = []
    exact_pairs = 0
    near_pairs = 0

    if not left_records or not right_records:
        return issues, 0, 0

    left_exact: Dict[str, LoadedRecord] = {}
    left_user_exact: Dict[str, LoadedRecord] = {}
    left_shingles: List[Tuple[LoadedRecord, Set[str], Set[str]]] = []

    for rec in left_records:
        fp, ufp, full_sh, user_sh = _record_leakage_features(rec)
        left_exact.setdefault(fp, rec)
        if ufp is not None:
            left_user_exact.setdefault(ufp, rec)
        left_shingles.append((rec, full_sh, user_sh))

    for r_rec in right_records:
        fp, ufp, r_full_sh, r_user_sh = _record_leakage_features(r_rec)

        if fp in left_exact:
            exact_pairs += 1
            matched = left_exact[fp]
            issues.append(ValidationIssue(
                split=right_name,
                line_number=r_rec.line_number,
                code="exact_split_leakage",
                message=(
                    f"Exact duplicate conversation leaks between {right_name}:{r_rec.line_number} "
                    f"and {left_name}:{matched.line_number}."
                ),
            ))
            continue

        if ufp is not None and ufp in left_user_exact:
            exact_pairs += 1
            matched = left_user_exact[ufp]
            issues.append(ValidationIssue(
                split=right_name,
                line_number=r_rec.line_number,
                code="prompt_split_leakage",
                message=(
                    f"Identical learner prompt trajectory leaks between {right_name}:{r_rec.line_number} "
                    f"and {left_name}:{matched.line_number}."
                ),
            ))
            continue

        best_sim = 0.0
        best_left: Optional[LoadedRecord] = None
        for l_rec, l_full_sh, l_user_sh in left_shingles:
            sim = max(_jaccard(r_full_sh, l_full_sh), _jaccard(r_user_sh, l_user_sh))
            if sim > best_sim:
                best_sim = sim
                best_left = l_rec
        if best_left is not None and best_sim >= near_dup_threshold:
            near_pairs += 1
            issues.append(ValidationIssue(
                split=right_name,
                line_number=r_rec.line_number,
                code="near_duplicate_split_leakage",
                message=(
                    f"Near-duplicate leakage (Jaccard={best_sim:.2f} >= {near_dup_threshold:.2f}) "
                    f"between {right_name}:{r_rec.line_number} and {left_name}:{best_left.line_number}."
                ),
            ))

    return issues, exact_pairs, near_pairs


def detect_cross_split_leakage(
    records_by_split: Dict[str, List[LoadedRecord]],
    *,
    near_dup_threshold: float = 0.80,
) -> Tuple[List[ValidationIssue], int, int]:
    """Detect exact and near-duplicate leakage across `(train, valid)`, `(train, test)`, and `(valid, test)`."""
    all_issues: List[ValidationIssue] = []
    exact_total = 0
    near_total = 0

    for left_name, right_name in (("train", "valid"), ("train", "test"), ("valid", "test")):
        left_recs = records_by_split.get(left_name, [])
        right_recs = records_by_split.get(right_name, [])
        pair_issues, exact_n, near_n = _compare_split_pair(
            left_name,
            left_recs,
            right_name,
            right_recs,
            near_dup_threshold=near_dup_threshold,
        )
        all_issues.extend(pair_issues)
        exact_total += exact_n
        near_total += near_n

    return all_issues, exact_total, near_total


# ---------------------------------------------------------------------------
# Split preparation: Qwen 3.5 format normalization, cumulative prefixes,
# train-only 2x Gold upsampling & length-bucketing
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
    if record.get("tools"):
        total_chars += len(json.dumps(record["tools"], sort_keys=True))
    return max(1, int(total_chars / 3.5))


def estimate_token_length_conservative(record: Dict[str, Any], *, chars_per_token: float = 3.4) -> int:
    """Calibrated char/3.4 estimator for max_seq_length filtering when no tokenizer is loaded."""
    total_chars = 0
    messages = record.get("messages") or []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        content = msg.get("content") or ""
        total_chars += len(str(content)) + 24
        if msg.get("tool_calls"):
            total_chars += len(json.dumps(msg["tool_calls"], sort_keys=True)) + 32
    if record.get("tools"):
        total_chars += len(json.dumps(record["tools"], sort_keys=True)) + 64
    return max(1, int(math.ceil(total_chars / chars_per_token)))


def load_tokenizer_optional(tokenizer_path: Optional[Path]) -> Tuple[Any, str]:
    """Load a local tokenizer via `mlx_lm` or `transformers` (offline only); otherwise fall back."""
    if tokenizer_path is None:
        return None, "conservative_char_3.4"

    resolved_path = Path(tokenizer_path)
    try:
        from mlx_lm.tokenizer_utils import load as mlx_load_tokenizer  # type: ignore

        try:
            tok = mlx_load_tokenizer(resolved_path, tokenizer_config_extra={"local_files_only": True})
        except TypeError:
            tok = mlx_load_tokenizer(resolved_path)
        return tok, f"mlx_lm:{resolved_path}"
    except Exception:
        pass

    try:
        from transformers import AutoTokenizer  # type: ignore

        tok = AutoTokenizer.from_pretrained(str(resolved_path), local_files_only=True)
        return tok, f"transformers:{resolved_path}"
    except Exception as exc:
        print(
            f"Warning: could not load tokenizer from '{resolved_path}' ({exc}); "
            "falling back to conservative char/3.4 token estimator.",
            file=sys.stderr,
        )
        return None, "conservative_char_3.4"


def measure_record_token_length(record: Dict[str, Any], tokenizer: Any = None) -> int:
    """Measure exact chat-templated token count when `tokenizer` is provided, else conservative char/3.4."""
    if tokenizer is None:
        return estimate_token_length_conservative(record)

    messages = record.get("messages") or []
    tools = record.get("tools")
    if hasattr(tokenizer, "apply_chat_template"):
        kwargs: Dict[str, Any] = {"tokenize": True, "add_generation_prompt": False}
        if isinstance(tools, list) and tools:
            kwargs["tools"] = tools
        try:
            rendered = tokenizer.apply_chat_template(messages, **kwargs)
            if isinstance(rendered, list):
                return len(rendered)
            if isinstance(rendered, dict) and isinstance(rendered.get("input_ids"), list):
                return len(rendered["input_ids"])
            if hasattr(rendered, "input_ids"):
                return len(rendered.input_ids)
        except Exception:
            try:
                kwargs["tokenize"] = False
                text = tokenizer.apply_chat_template(messages, **kwargs)
                if isinstance(text, str) and hasattr(tokenizer, "encode"):
                    return len(tokenizer.encode(text))
            except Exception:
                pass
    if hasattr(tokenizer, "encode"):
        try:
            return len(tokenizer.encode(json.dumps(record, ensure_ascii=False)))
        except Exception:
            pass
    return estimate_token_length_conservative(record)


def bucket_name_for_tokens(token_count: int) -> str:
    for name, low, high in LENGTH_BUCKETS:
        if low <= token_count < high:
            return name
    return LENGTH_BUCKETS[-1][0]


def _normalize_tool_call_for_qwen35(raw_call: Dict[str, Any]) -> Dict[str, Any]:
    """Ensure `tool_calls[].function.arguments` is a decoded `dict` for Qwen 3.5's chat_template.jinja."""
    name, parsed_args, err = _extract_tool_call_info(raw_call)
    if err is not None or name is None or parsed_args is None:
        return copy.deepcopy(raw_call)

    normalized_fn: Dict[str, Any] = {
        "name": name,
        "arguments": parsed_args,
    }
    out: Dict[str, Any] = {
        "type": "function",
        "function": normalized_fn,
    }
    if isinstance(raw_call.get("id"), str) and raw_call["id"]:
        out["id"] = raw_call["id"]
    return out


def strip_for_mlx_lm(
    record: Dict[str, Any],
    *,
    always_attach_offline_tools: bool = False,
) -> Dict[str, Any]:
    """Emit a pure OpenAI/Qwen 3.5 chat object ready for `mlx_lm.lora` (no metadata leakage).

    - Decodes `tool_calls[].function.arguments` JSON strings into `dict` objects
      (required by Qwen 3.5's `chat_template.jinja`, which iterates `tool_call.arguments|items`).
    - Always preserves `record["tools"]` whenever present.
    - When `always_attach_offline_tools=True`, attaches the 7 canonical offline tools
      (`OFFLINE_ENDYMION_TOOL_SCHEMAS`, or all 8 if `fetch_latest_docs` was called)
      across ALL records/prefixes — including turns with zero `tool_calls` — so training
      matches runtime `# Tools` prompt headers 100%.
    """
    clean_messages: List[Dict[str, Any]] = []
    has_any_tool_calls = False
    called_online_tool = False
    for msg in record.get("messages") or []:
        clean_msg: Dict[str, Any] = {
            "role": msg["role"],
            "content": msg.get("content", ""),
        }
        if msg.get("tool_calls"):
            has_any_tool_calls = True
            normalized_calls: List[Any] = []
            for call in msg["tool_calls"]:
                if isinstance(call, dict):
                    norm = _normalize_tool_call_for_qwen35(call)
                    fn = norm.get("function")
                    if isinstance(fn, dict) and fn.get("name") == "fetch_latest_docs":
                        called_online_tool = True
                    normalized_calls.append(norm)
                else:
                    normalized_calls.append(call)
            clean_msg["tool_calls"] = normalized_calls
        if msg.get("name") and msg["role"] == "tool":
            clean_msg["name"] = msg["name"]
        if msg.get("tool_call_id") and msg["role"] == "tool":
            clean_msg["tool_call_id"] = msg["tool_call_id"]
        clean_messages.append(clean_msg)

    meta = record.get("metadata") if isinstance(record.get("metadata"), dict) else {}
    disable_tools_for_record = (
        not has_any_tool_calls
        and (
            meta.get("disable_tools") is True
            or str(meta.get("slice") or "").strip().lower() in ("anti_forgetting", "anti_forgetting_direct_qa")
        )
    )

    out: Dict[str, Any] = {"messages": clean_messages}
    if isinstance(record.get("tools"), list) and record["tools"] and not disable_tools_for_record:
        out["tools"] = copy.deepcopy(record["tools"])
    elif always_attach_offline_tools and not disable_tools_for_record:
        out["tools"] = copy.deepcopy(
            list(ENDYMION_TOOL_SCHEMAS if called_online_tool else OFFLINE_ENDYMION_TOOL_SCHEMAS)
        )
    elif has_any_tool_calls:
        out["tools"] = copy.deepcopy(list(ENDYMION_TOOL_SCHEMAS))
    return out


def expand_cumulative_assistant_prefixes(rec: LoadedRecord) -> List[LoadedRecord]:
    """Expand a multi-turn conversation into cumulative prefixes ending at EACH assistant turn.

    Because `mlx_lm`'s `ChatDataset` with `mask_prompt: true` only computes loss on the final
    assistant turn of each JSONL line, expanding multi-turn tutoring dialogues into cumulative
    prefixes guarantees every intermediate assistant explanation AND every `tool_calls` emission
    is supervised during LoRA/DoRA training.
    """
    messages = rec.raw.get("messages") or []
    assistant_indices = [
        idx
        for idx, msg in enumerate(messages)
        if isinstance(msg, dict) and msg.get("role") == "assistant"
    ]
    if len(assistant_indices) <= 1:
        return [rec]

    expanded: List[LoadedRecord] = []
    for end_idx in assistant_indices:
        prefix_raw: Dict[str, Any] = {
            "messages": copy.deepcopy(messages[: end_idx + 1]),
        }
        if isinstance(rec.raw.get("tools"), list) and rec.raw["tools"]:
            prefix_raw["tools"] = copy.deepcopy(rec.raw["tools"])
        if isinstance(rec.raw.get("metadata"), dict) and rec.raw["metadata"]:
            prefix_raw["metadata"] = copy.deepcopy(rec.raw["metadata"])
        expanded.append(LoadedRecord(
            split=rec.split,
            source_file=rec.source_file,
            line_number=rec.line_number,
            raw=prefix_raw,
            is_gold=rec.is_gold,
        ))
    return expanded


def length_bucket_records(
    records: Sequence[LoadedRecord],
    *,
    seed: int = 42,
    tokenizer: Any = None,
    use_conservative_estimator: bool = False,
) -> Tuple[List[LoadedRecord], Dict[str, int]]:
    """Group records by token-length bucket with seeded intra-bucket shuffling."""
    rng = random.Random(seed)
    buckets: Dict[str, List[Tuple[int, LoadedRecord]]] = {name: [] for name, _, _ in LENGTH_BUCKETS}

    for rec in records:
        if tokenizer is not None or use_conservative_estimator:
            est = measure_record_token_length(rec.raw, tokenizer)
        else:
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
    expand_prefixes: bool = True,
    always_attach_offline_tools: bool = False,
    max_seq_length: Optional[int] = None,
    tokenizer_path: Optional[Path] = None,
    tokenizer: Any = None,
) -> Dict[str, Any]:
    """Deduplicate, cluster per-record near-duplicates, split, expand prefixes, filter max_seq_length, upsample Gold in train, and bucket."""
    if gold_weight < 1:
        raise ValueError("gold_weight must be >= 1")
    if valid_ratio < 0 or test_ratio < 0 or (valid_ratio + test_ratio) >= 0.9:
        raise ValueError("Invalid split ratios: valid_ratio + test_ratio must be in [0, 0.9).")
    if max_seq_length is not None and max_seq_length <= 0:
        raise ValueError("max_seq_length must be > 0 when specified.")

    loaded_tokenizer = tokenizer
    token_length_method = "custom_tokenizer" if tokenizer is not None else "conservative_char_3.4"
    if loaded_tokenizer is None and max_seq_length is not None:
        if tokenizer_path is None:
            print(
                f"Warning: --max-seq-length={max_seq_length} is using the conservative char/3.4 heuristic "
                "without --tokenizer-path; pass --tokenizer-path <local-model-dir> for exact Qwen 3.5 token counts.",
                file=sys.stderr,
            )
        loaded_tokenizer, token_length_method = load_tokenizer_optional(tokenizer_path)
    elif loaded_tokenizer is None and tokenizer_path is not None:
        loaded_tokenizer, token_length_method = load_tokenizer_optional(tokenizer_path)

    # 1. Deduplicate exact conversations (preferring trusted Gold record if an identical copy exists).
    dedup_by_fp: Dict[str, LoadedRecord] = {}
    for rec in valid_records:
        fp = conversation_fingerprint(rec.raw)
        existing = dedup_by_fp.get(fp)
        if existing is None or (rec.is_gold and not existing.is_gold):
            dedup_by_fp[fp] = rec
    unique_records = list(dedup_by_fp.values())

    # 2. Build union-find clusters on PER-RECORD features (exact user prompt OR full/user Jaccard >= threshold)
    #    so split preparation strictly agrees with `detect_cross_split_leakage`.
    n = len(unique_records)
    features = [_record_leakage_features(rec) for rec in unique_records]
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    # Index identical user prompts in O(N)
    user_fp_first: Dict[str, int] = {}
    for idx, (_, ufp, _, _) in enumerate(features):
        if ufp is not None:
            if ufp in user_fp_first:
                union(user_fp_first[ufp], idx)
            else:
                user_fp_first[ufp] = idx

    # Pairwise per-record near-duplicate union-find
    for i in range(n):
        _, _, fi, ui = features[i]
        for j in range(i + 1, n):
            if find(i) == find(j):
                continue
            _, _, fj, uj = features[j]
            if max(_jaccard(fi, fj), _jaccard(ui, uj)) >= near_dup_threshold:
                union(i, j)

    clusters_map: Dict[int, List[LoadedRecord]] = {}
    for idx, rec in enumerate(unique_records):
        clusters_map.setdefault(find(idx), []).append(rec)

    rng = random.Random(seed)
    gold_clusters: List[List[LoadedRecord]] = []
    other_clusters: List[List[LoadedRecord]] = []
    for cluster in clusters_map.values():
        if any(r.is_gold for r in cluster):
            gold_clusters.append(cluster)
        else:
            other_clusters.append(cluster)

    rng.shuffle(gold_clusters)
    rng.shuffle(other_clusters)

    def split_clusters(
        clusters: List[List[LoadedRecord]],
    ) -> Tuple[List[LoadedRecord], List[LoadedRecord], List[LoadedRecord]]:
        count = len(clusters)
        if count == 0:
            return [], [], []
        n_test = int(round(count * test_ratio)) if test_ratio > 0 and count >= 3 else 0
        n_valid = int(round(count * valid_ratio)) if valid_ratio > 0 and count >= 2 else 0
        if valid_ratio > 0 and count >= 4 and n_valid == 0:
            n_valid = 1
        if test_ratio > 0 and count >= 6 and n_test == 0:
            n_test = 1
        while n_valid + n_test >= count and count > 1:
            if n_test > 0:
                n_test -= 1
            elif n_valid > 0:
                n_valid -= 1
        test_c = clusters[:n_test]
        valid_c = clusters[n_test : n_test + n_valid]
        train_c = clusters[n_test + n_valid :]
        return (
            [r for c in train_c for r in c],
            [r for c in valid_c for r in c],
            [r for c in test_c for r in c],
        )

    tr_other, va_other, te_other = split_clusters(other_clusters)
    tr_gold_cluster_recs, va_gold_cluster_recs, te_gold_cluster_recs = split_clusters(gold_clusters)

    # Combine splits cleanly at the dialogue level FIRST (all prefixes of a dialogue stay inside its split!)
    train_dialogues: List[LoadedRecord] = list(tr_other) + list(tr_gold_cluster_recs)
    valid_dialogues: List[LoadedRecord] = list(va_other) + list(va_gold_cluster_recs)
    test_dialogues: List[LoadedRecord] = list(te_other) + list(te_gold_cluster_recs)

    def expand_list(dialogues: Sequence[LoadedRecord]) -> List[LoadedRecord]:
        if not expand_prefixes:
            return list(dialogues)
        out: List[LoadedRecord] = []
        for dlg in dialogues:
            out.extend(expand_cumulative_assistant_prefixes(dlg))
        return out

    # Normalize records to their final Qwen 3.5 / mlx-lm payload (decoded tool dict args + tools header)
    # BEFORE max_seq_length filtering and length-bucketing so measurements reflect exact written payloads.
    def normalize_and_filter(records: Sequence[LoadedRecord]) -> Tuple[List[LoadedRecord], int]:
        kept: List[LoadedRecord] = []
        dropped = 0
        for r in records:
            normalized = LoadedRecord(
                split=r.split,
                source_file=r.source_file,
                line_number=r.line_number,
                raw=strip_for_mlx_lm(
                    r.raw,
                    always_attach_offline_tools=always_attach_offline_tools,
                ),
                is_gold=r.is_gold,
            )
            if max_seq_length is not None:
                tok_len = measure_record_token_length(normalized.raw, loaded_tokenizer)
                if tok_len > max_seq_length:
                    dropped += 1
                    continue
            kept.append(normalized)
        return kept, dropped

    train_expanded_base, train_dropped = normalize_and_filter(expand_list(train_dialogues))
    valid_expanded, valid_dropped = normalize_and_filter(expand_list(valid_dialogues))
    test_expanded, test_dropped = normalize_and_filter(expand_list(test_dialogues))
    total_dropped_over_max_seq = train_dropped + valid_dropped + test_dropped

    empty_splits: List[str] = []
    if len(train_expanded_base) == 0:
        empty_splits.append(
            f"train (0 surviving records from {len(train_dialogues)} source dialogue(s), "
            f"dropped {train_dropped} over max_seq_length={max_seq_length})"
        )
    if valid_dialogues and len(valid_expanded) == 0:
        empty_splits.append(
            f"valid (0 surviving records from {len(valid_dialogues)} source dialogue(s), "
            f"dropped {valid_dropped} over max_seq_length={max_seq_length})"
        )
    if test_dialogues and len(test_expanded) == 0:
        empty_splits.append(
            f"test (0 surviving records from {len(test_dialogues)} source dialogue(s), "
            f"dropped {test_dropped} over max_seq_length={max_seq_length})"
        )
    if empty_splits:
        raise ValueError(
            "Split preparation failed because filtering left empty split(s): "
            + "; ".join(empty_splits)
            + ". Increase --max-seq-length or pass --tokenizer-path for exact Qwen 3.5 token counts."
        )

    # Upsample `gold_weight`x ONLY in train AND ONLY for surviving records where `rec.is_gold is True`!
    train_final: List[LoadedRecord] = []
    train_unique_gold_records = 0
    train_upsampled_gold_records = 0
    for rec in train_expanded_base:
        if rec.is_gold:
            train_unique_gold_records += 1
            train_upsampled_gold_records += gold_weight
            for _ in range(gold_weight):
                train_final.append(rec)
        else:
            train_final.append(rec)

    use_conservative_for_buckets = max_seq_length is not None and loaded_tokenizer is None
    train_bucketed, train_histogram = length_bucket_records(
        train_final,
        seed=seed,
        tokenizer=loaded_tokenizer,
        use_conservative_estimator=use_conservative_for_buckets,
    )
    valid_bucketed, valid_histogram = length_bucket_records(
        valid_expanded,
        seed=seed + 1,
        tokenizer=loaded_tokenizer,
        use_conservative_estimator=use_conservative_for_buckets,
    )
    test_bucketed, test_histogram = length_bucket_records(
        test_expanded,
        seed=seed + 2,
        tokenizer=loaded_tokenizer,
        use_conservative_estimator=use_conservative_for_buckets,
    )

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
            json.dumps(r.raw, ensure_ascii=False, sort_keys=True)
            for r in recs
        ]
        payload = ("\n".join(lines) + "\n") if lines else ""
        path.write_text(payload, encoding="utf-8")
        sha256_map[fname] = hashlib.sha256(payload.encode("utf-8")).hexdigest()

    manifest = {
        "seed": seed,
        "gold_weight": gold_weight,
        "cumulative_prefix_expanded": bool(expand_prefixes),
        "always_attach_offline_tools": bool(always_attach_offline_tools),
        "max_seq_length": max_seq_length,
        "token_length_method": token_length_method if max_seq_length is not None else None,
        "dropped_over_max_seq_length": total_dropped_over_max_seq,
        "unique_input_records": len(unique_records),
        "splits": {
            "train": {
                "count": len(train_bucketed),
                "source_dialogue_count": len(train_dialogues),
                "unique_gold_dialogues": sum(1 for r in train_dialogues if r.is_gold),
                "unique_gold_count": train_unique_gold_records,
                "upsampled_gold_count": train_upsampled_gold_records,
                "dropped_over_max_seq_length": train_dropped,
                "length_buckets": train_histogram,
                "sha256": sha256_map["train.jsonl"],
            },
            "valid": {
                "count": len(valid_bucketed),
                "source_dialogue_count": len(valid_dialogues),
                "gold_dialogues": sum(1 for r in valid_dialogues if r.is_gold),
                "gold_count": sum(1 for r in valid_expanded if r.is_gold),
                "dropped_over_max_seq_length": valid_dropped,
                "length_buckets": valid_histogram,
                "sha256": sha256_map["valid.jsonl"],
            },
            "test": {
                "count": len(test_bucketed),
                "source_dialogue_count": len(test_dialogues),
                "gold_dialogues": sum(1 for r in test_dialogues if r.is_gold),
                "gold_count": sum(1 for r in test_expanded if r.is_gold),
                "dropped_over_max_seq_length": test_dropped,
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

def _is_prepared_prefix_dir(path: Path) -> bool:
    manifest_path = path.parent / "dataset_manifest.json"
    if not manifest_path.is_file():
        return False
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        return isinstance(data, dict) and data.get("cumulative_prefix_expanded") is True
    except (OSError, json.JSONDecodeError):
        return False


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
            # Trust Gold status ONLY from explicit `--gold-input` (`force_gold=True`), never self-declared metadata.
            records.append(LoadedRecord(
                split=split_name,
                source_file=str(path),
                line_number=line_no,
                raw=parsed,
                is_gold=bool(force_gold),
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
    allow_unsandboxed_code: bool = False,
    near_dup_threshold: float = 0.80,
    require_dual_coding: bool = False,
    allow_prefix_tool_targets: Optional[bool] = None,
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

        allow_prefixes_for_file = (
            allow_prefix_tool_targets
            if allow_prefix_tool_targets is not None
            else _is_prepared_prefix_dir(path)
        )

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
                allow_unsandboxed_code=allow_unsandboxed_code,
                require_dual_coding=require_dual_coding,
                allow_prefix_tool_targets=allow_prefixes_for_file,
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
        help="Trusted Gold-session JSONL exported from EndymionApp/EndymionMemory (repeatable).",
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
        help="Compile and execute extracted Python/C/Swift snippets inside a macOS Seatbelt sandbox with timeout.",
    )
    parser.add_argument(
        "--allow-unsandboxed-code-verify",
        action="store_true",
        help="Explicit opt-in override allowing --verify-code when /usr/bin/sandbox-exec is unavailable.",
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
        "--allow-prefix-tool-targets",
        action="store_true",
        help="Allow cumulative prefix records ending at an assistant tool_calls turn.",
    )
    parser.add_argument(
        "--prepare-splits",
        action="store_true",
        help="Write Qwen 3.5 / mlx-lm-ready length-bucketed train.jsonl / valid.jsonl / test.jsonl with 2x Gold upsampling.",
    )
    parser.add_argument(
        "--no-expand-prefixes",
        action="store_true",
        help="Disable cumulative per-assistant-turn prefix expansion during --prepare-splits.",
    )
    parser.add_argument(
        "--always-attach-offline-tools",
        action="store_true",
        help="Attach all 7 canonical offline Endymion tool schemas to every prepared record/prefix (including no-tool turns).",
    )
    parser.add_argument(
        "--max-seq-length",
        type=int,
        default=None,
        help="Drop any prepared prefix whose token length exceeds this limit (guarantees zero silent truncation).",
    )
    parser.add_argument(
        "--tokenizer-path",
        type=Path,
        default=None,
        help="Optional local HuggingFace/MLX model directory for exact token counting with --max-seq-length.",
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
        help="Upsampling multiplier for trusted Gold sessions in train.jsonl (default: 2).",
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
        allow_unsandboxed_code=args.allow_unsandboxed_code_verify,
        near_dup_threshold=args.near_dup_threshold,
        require_dual_coding=args.require_dual_coding,
        allow_prefix_tool_targets=True if args.allow_prefix_tool_targets else None,
    )

    manifest: Optional[Dict[str, Any]] = None
    can_prepare = args.prepare_splits and (summary.passed or args.drop_invalid)
    if can_prepare:
        if not valid_records:
            print("Error: zero valid records available to write splits.", file=sys.stderr)
            return 1
        try:
            manifest = prepare_splits(
                valid_records,
                args.output_dir,
                valid_ratio=args.valid_ratio,
                test_ratio=args.test_ratio,
                gold_weight=args.gold_weight,
                seed=args.seed,
                near_dup_threshold=args.near_dup_threshold,
                expand_prefixes=not args.no_expand_prefixes,
                always_attach_offline_tools=args.always_attach_offline_tools,
                max_seq_length=args.max_seq_length,
                tokenizer_path=args.tokenizer_path,
            )
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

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
