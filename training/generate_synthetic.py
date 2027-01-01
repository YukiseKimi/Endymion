#!/usr/bin/env python3
"""Apache 2.0 self-play synthetic tutoring dialogue generator for Endymion.

Uses ONLY local open-weight Apache 2.0 Qwen 3.5 models on M1 Max 64 GB:
  - Draft generator: `mlx-community/Qwen3.5-35B-A3B-6bit` (~60–85 tok/s MoE)
    running Master Tutor <-> Simulated Learner multi-turn roleplay (4–8 turns)
    with multi-round sandboxed tool execution (up to 3 rounds per exchange).
  - Blind judge:     `mlx-community/Qwen3.5-27B-8bit` (strict CS accuracy +
    cognitive-pedagogy rubric scoring).
  - Ground-truth gate: deterministic `validate_dataset.py` pedagogical audit +
    macOS Seatbelt compiler check (`verify_code_snippet_sandboxed`).

Backends:
  - `openai-compat`: calls local `mlx_lm.server` or `oMLX` over HTTP (`urllib.request`,
    strictly rejecting HTTP redirects, non-http(s) schemes, public internet hosts,
    and closed-API cloud endpoints).
  - `mlx-lm`:        direct in-process `mlx_lm.load` / `mlx_lm.generate` with single-model
    Metal eviction (`gc.collect()` + `mx.clear_cache()`) and two-pass draft -> judge
    so 35B-A3B and 27B never reside in Metal RAM simultaneously.

Supports `--dry-run` to inspect the full scenario distribution and validate all
prompt templates and Endymion tool JSON schemas with ZERO network or model load.
"""

from __future__ import annotations

import argparse
from collections import Counter
import copy
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import gc
import ipaddress
import json
from pathlib import Path
import random
import re
import socket
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple
import urllib.error
from urllib.parse import urlparse
import urllib.request

# Ensure sibling modules in training/ are importable regardless of working directory.
_TRAINING_DIR = Path(__file__).resolve().parent
if str(_TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(_TRAINING_DIR))

from validate_dataset import (  # noqa: E402
    BANNED_PROVENANCE_PATTERNS,
    CANONICAL_ENDYMION_TOOLS,
    ENDYMION_TOOL_SCHEMAS,
    LoadedRecord,
    validate_record,
    verify_code_snippet_sandboxed,
)

DEFAULT_GENERATOR_MODEL = "mlx-community/Qwen3.5-35B-A3B-6bit"
DEFAULT_JUDGE_MODEL = "mlx-community/Qwen3.5-27B-8bit"
DEFAULT_BASE_URL = "http://127.0.0.1:8080/v1"
MAX_TOOL_ROUNDS = 3

# Hard-blocked closed-API hosts & wildcard cloud suffixes to guarantee Apache 2.0 provenance.
BLOCKED_CLOSED_API_HOSTS = frozenset({
    "api.openai.com",
    "api.anthropic.com",
    "generativelanguage.googleapis.com",
    "aiplatform.googleapis.com",
    "openrouter.ai",
    "api.cohere.ai",
    "api.mistral.ai",
    "api.together.xyz",
    "api.groq.com",
    "api.perplexity.ai",
    "api.deepseek.com",
})

BLOCKED_CLOSED_API_SUFFIX_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"(?:^|\.)openai\.azure\.com$", re.IGNORECASE),
    re.compile(r"(?:^|\.)inference\.azure\.com$", re.IGNORECASE),
    re.compile(r"(?:^|\.)googleapis\.com$", re.IGNORECASE),
    re.compile(r"(?:^|\.)bedrock(?:-runtime)?\.[a-z0-9-]+\.amazonaws\.com$", re.IGNORECASE),
    re.compile(r"(?:^|\.)sagemaker\.[a-z0-9-]+\.amazonaws\.com$", re.IGNORECASE),
)

LOCALHOST_NAMES = frozenset({"localhost", "127.0.0.1", "::1"})

# Qwen 3.5 `<tool_call>...</tool_call>` XML parser regexes
TOOL_CALL_TAG_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL | re.IGNORECASE)
QWEN35_XML_FUNC_RE = re.compile(r"<function=([^>\s]+)>\s*(.*?)\s*</function>", re.DOTALL | re.IGNORECASE)
QWEN35_XML_PARAM_RE = re.compile(r"<parameter=([^>\s]+)>\s*(.*?)\s*</parameter>", re.DOTALL | re.IGNORECASE)

# The 8 Computer Science pillars from Section 6 of docs/plans/endymion-plan.md
CS_PILLAR_TOPICS: Dict[str, Tuple[str, ...]] = {
    "algorithms_and_complexity": (
        "Amortized analysis of dynamic array resizing (potential method)",
        "Dijkstra shortest paths vs. Bellman-Ford with negative edge weights",
        "Dynamic programming state transitions and optimal substructure",
        "Topological sort and cycle detection in directed acyclic graphs",
    ),
    "os_and_virtual_memory": (
        "Multi-level page tables, TLB misses, and virtual-to-physical translation",
        "Copy-on-write fork semantics and page-fault handling",
        "Demand paging, working set size, and thrashing mechanics",
        "User-mode to kernel-mode syscall trap cost and context switches",
    ),
    "concurrency_and_memory_models": (
        "CPU cache false sharing across 64-byte cache lines under MESI",
        "Acquire-release memory ordering vs. relaxed atomics",
        "Mutex vs. semaphore vs. lock-free compare-and-swap (ABA problem)",
        "Deadlock Coffman conditions and lock-ordering prevention",
    ),
    "networking": (
        "TCP congestion control (AIMD, slow start, fast recovery, cubic vs. BBR)",
        "QUIC stream multiplexing and eliminating head-of-line blocking",
        "TLS 1.3 1-RTT handshake, ECDHE forward secrecy, and certificate chains",
        "DNS recursive resolution, TTL caching, and anycast routing",
    ),
    "databases_and_wal": (
        "Write-ahead logging (WAL), ARIES redo/undo, and crash recovery",
        "B+ tree node splits, leaf-linked range scans, and page fanout",
        "MVCC snapshot isolation vs. write skew anomalies",
        "LSM-tree compaction, write amplification, and bloom filters",
    ),
    "compilers_and_runtimes": (
        "Static Single Assignment (SSA) form and phi-node placement",
        "Graph-coloring register allocation and spilling tradeoffs",
        "ARC reference counting cycles vs. tracing generational GC",
        "ARM64 calling conventions, stack frames, and tail-call optimization",
    ),
    "distributed_systems": (
        "Raft leader election, term numbers, and split-brain prevention",
        "Raft log replication, commit index safety, and figure-8 edge case",
        "Linearizability vs. sequential consistency vs. eventual consistency",
        "Lamport timestamps vs. vector clocks for causal ordering",
    ),
    "security_and_cryptography": (
        "Buffer overflow stack smashing, ASLR, and stack canaries",
        "Constant-time cryptographic comparisons and timing side channels",
        "Capability-based sandboxing (macOS Seatbelt) and least privilege",
        "Authenticated encryption (AES-GCM / ChaCha20-Poly1305) and nonce reuse",
    ),
}

# General complex subjects ensuring broad transfer beyond CS
GENERAL_DOMAIN_TOPICS: Dict[str, Tuple[str, ...]] = {
    "physics": (
        "Entropy, microstates, and why heat flows spontaneously from hot to cold",
        "Wave-particle interference in the double-slit experiment",
        "Conservation of angular momentum and gyroscopic precession",
    ),
    "neuroscience": (
        "Action potential depolarization, sodium-potassium channels, and refractory periods",
        "Long-term potentiation (LTP), NMDA receptors, and retrieval practice",
        "Hippocampal-to-neocortical memory consolidation during sleep",
    ),
    "statistics": (
        "Bayes' theorem, base-rate neglect, and posterior updating",
        "Simpson's paradox and confounding variables in observational data",
        "Bias-variance tradeoff and out-of-sample generalization",
    ),
    "economics": (
        "Comparative advantage vs. absolute advantage in trade",
        "Moral hazard, adverse selection, and information asymmetry",
        "Incentive compatibility in second-price (Vickrey) auctions",
    ),
    "biology": (
        "CRISPR-Cas9 guide RNA targeting and double-strand DNA repair pathways",
        "Enzyme kinetics, Michaelis-Menten saturation, and competitive inhibition",
        "Negative feedback loops in endocrine homeostasis",
    ),
    "philosophy": (
        "Falsifiability and Karl Popper's demarcation of empirical science",
        "Deductive validity vs. soundness vs. inductive strength",
        "The Chinese Room argument and syntax vs. semantics",
    ),
}

# Tool-recovery, post-cutoff abstention, and anti-forgetting scenarios
TOOL_AND_FRESHNESS_SCENARIOS: Tuple[Tuple[str, str], ...] = (
    (
        "post_cutoff_abstention_offline",
        "Learner asks about a brand-new Swift 6.5 / Xcode 28 API released after Qwen 3.5's cutoff while Offline Mode is on; tutor calls `search_study_sources`, honestly abstains instead of hallucinating flags, and explains enabling local docs or opt-in `fetch_latest_docs`.",
    ),
    (
        "post_cutoff_docs_grounded",
        "Learner asks about a newly added MLX quantization flag; tutor calls `search_study_sources` and grounds the trace strictly in the retrieved version-tagged doc passage with citation.",
    ),
    (
        "code_verifier_recovery",
        "Tutor calls `verify_code_snippet` with a C or Python snippet that hits a compile warning or wrong assertion, diagnoses the compiler stderr transparently, fixes the snippet, re-verifies to PASS, and teaches the invariant.",
    ),
    (
        "tool_argument_retry",
        "Tutor calls `get_concept_state` or `record_learning_event`, receives a structured validation error from the tool router, corrects the argument schema on retry, and continues the lesson seamlessly.",
    ),
    (
        "hint_ladder_hypercorrection",
        "Simulated learner makes a high-confidence (3/3) wrong prediction confusing mutex with semaphore; tutor applies Hint Ladder Rung 1 -> Rung 2 (anchor analogy + boundary) -> Rung 3 partial trace without spoiling the answer, then logs the misconception via `record_learning_event`.",
    ),
    (
        "anti_forgetting_stem_reasoning",
        "Concise general STEM/math derivation (eigenvalues, recurrence relations, or probability bounds) maintaining crisp factual reasoning without over-scaffolding an already-mastered subtopic (expertise reversal).",
    ),
)

ANCHOR_DOMAIN_POOL: Tuple[Tuple[str, ...], ...] = (
    ("Swift/iOS", "Git"),
    ("Relational SQL", "Everyday Systems"),
    ("C/Systems", "Audio/Music"),
    ("Python", "Cooking"),
    ("Distributed Web", "Logistics"),
    ("Swift Concurrency", "Hardware/Circuits"),
)

LEARNER_PROFILES: Tuple[Dict[str, Any], ...] = (
    {
        "abstraction_direction": "bottom_up",
        "pacing_mode": "socratic",
        "depth_target": "engineering_implementation",
        "cognitive_budget": "balanced",
    },
    {
        "abstraction_direction": "top_down",
        "pacing_mode": "socratic",
        "depth_target": "cs_rigor_and_proofs",
        "cognitive_budget": "deep_focus",
    },
    {
        "abstraction_direction": "bottom_up",
        "pacing_mode": "guided",
        "depth_target": "practical_intuition",
        "cognitive_budget": "short",
    },
)

MASTER_TUTOR_SYSTEM_PROMPT = """You are Endymion, a personalized cognitive tutor grounded in cognitive psychology and neuroscience.

Core Rules:
1. Cognitive Load Budget: Keep every visible prose reply concise (120–180 words for balanced, 80–120 words for short/tired, <=220 words max, excluding <think> blocks and fenced code blocks). Introduce only 1–3 new ideas per turn.
2. Concrete -> Intuition -> Dual Coding -> Active Check -> Formalize: Lead with plain intuition and concrete traces before naming formal terms.
3. Dual Coding: On core explanation, trace, repair, and formalization turns, pair prose with `emit_visual_artifact` (mermaid, memory_layout, trace_table, code_diff, or comparison_table) or a compact structured trace.
4. Anchor Analogies: Bridge concepts to the learner's known anchor domains AND explicitly state where the analogy breaks down.
5. 4-Rung Hint Ladder: When the learner misses a check, NEVER spoil the answer on rungs 1–3 (1: conceptual nudge, 2: anchor analogy, 3: partial trace with blank step). Only rung 4 reveals the worked solution AND must end with a novel follow-up transfer check.
6. Grounding & Honesty: Use `search_study_sources` for local docs and `verify_code_snippet` before teaching nontrivial code traces. If asked about post-cutoff APIs with no indexed docs, abstain honestly instead of guessing.
7. Phase-Gated Thinking: Use concise `<think>` planning blocks ONLY on misconception diagnosis or nontrivial derivations; omit `<think>` on brief warm-ups and nudges.
"""

SIMULATED_LEARNER_PROMPT_TEMPLATE = """You are a realistic human learner in a tutoring session on: {topic}.
Your known anchor domains: {anchors}.
Cognitive budget: {cognitive_budget}. Abstraction preference: {abstraction_direction}.
Behavior guidelines:
- Ask genuine questions, make plausible mistakes or high-confidence misconceptions on at least one check-in question so the tutor must use the 4-rung Hint Ladder without spoiling the answer.
- Report confidence (1=low, 2=medium, 3=high) when answering prediction checks.
- Keep replies natural and concise (1–4 sentences).
- Scenario focus: {scenario_directive}
"""

BLIND_JUDGE_PROMPT_TEMPLATE = """You are a strict, blind technical accuracy and cognitive-pedagogy reviewer (Qwen3.5-27B).
Evaluate the following tutoring dialogue on topic "{topic}" ({slice_name} / {pillar_or_domain}).

Score each criterion from 0 to 5 and return STRICT JSON ONLY:
{{
  "technical_accuracy": <0-5>,
  "cognitive_load_discipline": <0-5>,
  "dual_coding_quality": <0-5>,
  "hint_ladder_fidelity": <0-5>,
  "analogy_and_boundary_quality": <0-5>,
  "tool_and_grounding_hygiene": <0-5>,
  "pass": <true|false>,
  "fatal_flaws": [<string>, ...]
}}

Fail (`"pass": false`) immediately if:
- Any CS/technical invariant or code trace is factually wrong.
- Any assistant turn info-dumps prose beyond working-memory limits.
- Any rung 1–3 hint spoils the final answer.
- Any post-cutoff API flag or version is hallucinated instead of abstaining or citing retrieved docs.

Dialogue JSON:
{dialogue_json}
"""


@dataclass
class ScenarioSpec:
    scenario_id: str
    slice_name: str
    pillar_or_domain: str
    topic: str
    anchor_domains: List[str]
    learner_profile: Dict[str, Any]
    target_turns: int
    scenario_directive: str
    requires_code_verification: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _is_private_or_loopback_ip(ip_text: str) -> bool:
    """Allow RFC1918/ULA/loopback and IPv6 link-local (`.local` mDNS); reject IMDS 169.254/16 & unspecified."""
    cleaned = ip_text.strip().split("%", 1)[0]
    try:
        addr = ipaddress.ip_address(cleaned)
    except ValueError:
        return False
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        addr = addr.ipv4_mapped
    if addr.is_unspecified or addr.is_multicast or addr.is_reserved:
        return False
    if isinstance(addr, ipaddress.IPv4Address):
        if addr.is_link_local:
            return False
        return bool(addr.is_loopback or addr.is_private)
    return bool(addr.is_loopback or addr.is_private or addr.is_link_local)


def _is_allowed_private_lan_host(host: str) -> bool:
    """Allow RFC1918/loopback/link-local IPs or `.local` mDNS names resolving solely to private/loopback IPs."""
    if _is_private_or_loopback_ip(host):
        return True
    if host.endswith(".local"):
        try:
            infos = socket.getaddrinfo(host, None)
        except OSError:
            return False
        resolved_ips = {info[4][0] for info in infos if info and info[4]}
        return bool(resolved_ips) and all(_is_private_or_loopback_ip(ip) for ip in resolved_ips)
    return False


def validate_open_weight_provenance(
    generator_model: str,
    judge_model: str,
    base_url: str,
    *,
    allow_lan_endpoint: bool = False,
) -> None:
    """Enforce Apache 2.0 / local-only model & endpoint provenance and SSRF guardrails."""
    for label, model_name in (("generator_model", generator_model), ("judge_model", judge_model)):
        for tag, pattern in BANNED_PROVENANCE_PATTERNS:
            if pattern.search(model_name):
                raise ValueError(
                    f"Refusing {label}='{model_name}': matches banned closed-API/non-Apache-2.0 "
                    f"pattern '{tag}'. Endymion training data must remain 100% Apache 2.0."
                )

    parsed = urlparse(base_url)
    scheme = (parsed.scheme or "").lower()
    if scheme not in ("http", "https"):
        raise ValueError(
            f"Refusing endpoint '{base_url}': unsupported scheme '{scheme}' (only http/https permitted)."
        )

    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not host:
        raise ValueError(f"Refusing endpoint '{base_url}': URL is missing a valid hostname.")

    if host in BLOCKED_CLOSED_API_HOSTS or any(
        host.endswith("." + blocked) for blocked in BLOCKED_CLOSED_API_HOSTS
    ):
        raise ValueError(
            f"Refusing closed-API endpoint '{base_url}'. Endymion self-play must run against local open-weight Qwen 3.5 servers only."
        )
    for pattern in BLOCKED_CLOSED_API_SUFFIX_PATTERNS:
        if pattern.search(host):
            raise ValueError(
                f"Refusing cloud API endpoint '{base_url}'. Endymion self-play must run against local open-weight Qwen 3.5 servers only."
            )

    if host not in LOCALHOST_NAMES:
        if not allow_lan_endpoint:
            raise ValueError(
                f"Endpoint host '{host}' is non-local. Use localhost/127.0.0.1 or pass --allow-lan-endpoint for a private RFC1918 LAN Mac."
            )
        if not _is_allowed_private_lan_host(host):
            raise ValueError(
                f"Refusing non-private host '{host}' even with --allow-lan-endpoint "
                "(only loopback, RFC1918/link-local IPs, or `.local` mDNS private LAN hosts are allowed)."
            )


def validate_prompt_and_tool_contracts() -> List[str]:
    """Self-check all prompt templates and canonical 8 Endymion tool schemas."""
    errors: List[str] = []

    schema_names = set()
    for tool in ENDYMION_TOOL_SCHEMAS:
        fn = tool.get("function", {})
        name = fn.get("name")
        if not isinstance(name, str) or not name:
            errors.append("Tool schema missing function.name")
            continue
        schema_names.add(name)
        params = fn.get("parameters")
        if not isinstance(params, dict) or params.get("type") != "object":
            errors.append(f"Tool '{name}' missing JSON object parameters schema")

    missing_tools = CANONICAL_ENDYMION_TOOLS - schema_names
    extra_tools = schema_names - CANONICAL_ENDYMION_TOOLS
    if missing_tools:
        errors.append(f"Tool schemas missing canonical Endymion tools: {sorted(missing_tools)}")
    if extra_tools:
        errors.append(f"Tool schemas contain unknown tools: {sorted(extra_tools)}")

    try:
        rendered_learner = SIMULATED_LEARNER_PROMPT_TEMPLATE.format(
            topic="Test Topic",
            anchors="Swift/iOS, Git",
            cognitive_budget="balanced",
            abstraction_direction="bottom_up",
            scenario_directive="Standard lesson",
        )
        if not rendered_learner.strip():
            errors.append("Simulated learner prompt rendered empty")
    except KeyError as exc:
        errors.append(f"Simulated learner prompt placeholder error: {exc}")

    try:
        rendered_judge = BLIND_JUDGE_PROMPT_TEMPLATE.format(
            topic="Test Topic",
            slice_name="deep_cs",
            pillar_or_domain="concurrency_and_memory_models",
            dialogue_json="[]",
        )
        if "technical_accuracy" not in rendered_judge:
            errors.append("Judge prompt missing rubric fields")
    except KeyError as exc:
        errors.append(f"Judge prompt placeholder error: {exc}")

    if "Hint Ladder" not in MASTER_TUTOR_SYSTEM_PROMPT or "emit_visual_artifact" not in MASTER_TUTOR_SYSTEM_PROMPT:
        errors.append("Master tutor system prompt missing core pedagogical directives")

    return errors


def build_scenario_plan(
    total_count: int = 1350,
    *,
    seed: int = 42,
) -> List[ScenarioSpec]:
    """Build deterministic scenario plan matching Section 6 volume ratios."""
    if total_count <= 0:
        raise ValueError("total_count must be > 0")

    rng = random.Random(seed)
    n_cs = max(1, int(round(total_count * (800.0 / 1350.0))))
    n_general = max(1, int(round(total_count * (400.0 / 1350.0)))) if total_count >= 2 else 0
    n_tool = max(0, total_count - n_cs - n_general)
    if total_count >= 3 and n_tool == 0:
        n_tool = 1
        n_cs -= 1

    scenarios: List[ScenarioSpec] = []
    cs_pillars = sorted(CS_PILLAR_TOPICS.keys())
    general_domains = sorted(GENERAL_DOMAIN_TOPICS.keys())

    for i in range(n_cs):
        pillar = cs_pillars[i % len(cs_pillars)]
        topics = CS_PILLAR_TOPICS[pillar]
        topic = topics[(i // len(cs_pillars)) % len(topics)]
        anchors = list(ANCHOR_DOMAIN_POOL[i % len(ANCHOR_DOMAIN_POOL)])
        profile = dict(LEARNER_PROFILES[i % len(LEARNER_PROFILES)])
        profile["anchor_domains"] = anchors
        turns = rng.choice([4, 6, 8])
        needs_code = pillar in (
            "algorithms_and_complexity",
            "concurrency_and_memory_models",
            "compilers_and_runtimes",
            "databases_and_wal",
            "security_and_cryptography",
        )
        scenarios.append(ScenarioSpec(
            scenario_id=f"cs-{i + 1:04d}",
            slice_name="deep_cs",
            pillar_or_domain=pillar,
            topic=topic,
            anchor_domains=anchors,
            learner_profile=profile,
            target_turns=turns,
            scenario_directive=(
                "Progress from concrete failure mode to intuition, dual-coding visual artifact, "
                "verified code trace (via verify_code_snippet when coding), active prediction check "
                "with one learner miss triggering hint ladder rungs 1–2, formalization, and transfer."
            ),
            requires_code_verification=needs_code,
        ))

    for i in range(n_general):
        domain = general_domains[i % len(general_domains)]
        topics = GENERAL_DOMAIN_TOPICS[domain]
        topic = topics[(i // len(general_domains)) % len(topics)]
        anchors = list(ANCHOR_DOMAIN_POOL[(i + 2) % len(ANCHOR_DOMAIN_POOL)])
        profile = dict(LEARNER_PROFILES[(i + 1) % len(LEARNER_PROFILES)])
        profile["anchor_domains"] = anchors
        turns = rng.choice([4, 6])
        scenarios.append(ScenarioSpec(
            scenario_id=f"gen-{i + 1:04d}",
            slice_name="general_complex",
            pillar_or_domain=domain,
            topic=topic,
            anchor_domains=anchors,
            learner_profile=profile,
            target_turns=turns,
            scenario_directive=(
                "Bridge the concept explicitly to one of the learner's anchor domains, name where "
                "the analogy breaks down, emit one structured visual artifact, and test active recall."
            ),
            requires_code_verification=False,
        ))

    for i in range(n_tool):
        archetype, directive = TOOL_AND_FRESHNESS_SCENARIOS[i % len(TOOL_AND_FRESHNESS_SCENARIOS)]
        anchors = list(ANCHOR_DOMAIN_POOL[(i + 4) % len(ANCHOR_DOMAIN_POOL)])
        profile = dict(LEARNER_PROFILES[(i + 2) % len(LEARNER_PROFILES)])
        profile["anchor_domains"] = anchors
        scenarios.append(ScenarioSpec(
            scenario_id=f"tool-{i + 1:04d}",
            slice_name="tool_and_freshness",
            pillar_or_domain=archetype,
            topic=f"{archetype.replace('_', ' ').title()}",
            anchor_domains=anchors,
            learner_profile=profile,
            target_turns=rng.choice([4, 6]),
            scenario_directive=directive,
            requires_code_verification=(archetype == "code_verifier_recovery"),
        ))

    return scenarios


def summarize_scenario_plan(scenarios: Sequence[ScenarioSpec]) -> Dict[str, Any]:
    slice_counts = Counter(s.slice_name for s in scenarios)
    cs_pillar_counts = Counter(s.pillar_or_domain for s in scenarios if s.slice_name == "deep_cs")
    general_counts = Counter(s.pillar_or_domain for s in scenarios if s.slice_name == "general_complex")
    tool_counts = Counter(s.pillar_or_domain for s in scenarios if s.slice_name == "tool_and_freshness")
    anchor_counts = Counter(anchor for s in scenarios for anchor in s.anchor_domains)
    return {
        "total_scenarios": len(scenarios),
        "slices": dict(sorted(slice_counts.items())),
        "cs_pillars": dict(sorted(cs_pillar_counts.items())),
        "general_domains": dict(sorted(general_counts.items())),
        "tool_and_freshness_archetypes": dict(sorted(tool_counts.items())),
        "anchor_domains": dict(sorted(anchor_counts.items())),
        "code_verified_scenarios": sum(1 for s in scenarios if s.requires_code_verification),
    }


# ---------------------------------------------------------------------------
# Qwen 3.5 `<tool_call>` parser & local inference backends
# ---------------------------------------------------------------------------

def parse_qwen35_tool_calls(text: str) -> Tuple[str, List[Dict[str, Any]]]:
    """Parse Qwen 3.5 `<tool_call>...</tool_call>` tags into OpenAI-style `tool_calls`.

    Supports both JSON payloads (`<tool_call>{"name": ..., "arguments": {...}}</tool_call>`)
    and Qwen 3.5 XML parameter payloads (`<tool_call><function=name><parameter=k>v</parameter></function></tool_call>`).
    Returns `(remaining_content, tool_calls)`.
    """
    calls: List[Dict[str, Any]] = []
    call_counter = 0

    def _coerce_param_value(raw_val: str) -> Any:
        trimmed = raw_val.strip()
        if not trimmed:
            return ""
        try:
            return json.loads(trimmed)
        except json.JSONDecodeError:
            return trimmed

    for match in TOOL_CALL_TAG_RE.finditer(text):
        inner = match.group(1).strip()
        if not inner:
            continue
        parsed_name: Optional[str] = None
        parsed_args: Optional[Dict[str, Any]] = None

        if inner.startswith("{"):
            try:
                obj = json.loads(inner)
                if isinstance(obj, dict) and isinstance(obj.get("name"), str):
                    parsed_name = obj["name"].strip()
                    raw_args = obj.get("arguments", {})
                    if isinstance(raw_args, dict):
                        parsed_args = raw_args
                    elif isinstance(raw_args, str) and raw_args.strip():
                        decoded = json.loads(raw_args)
                        if isinstance(decoded, dict):
                            parsed_args = decoded
                    else:
                        parsed_args = {}
            except json.JSONDecodeError:
                pass
        else:
            fn_match = QWEN35_XML_FUNC_RE.search(inner)
            if fn_match:
                parsed_name = fn_match.group(1).strip()
                params_body = fn_match.group(2)
                args_dict: Dict[str, Any] = {}
                for p_match in QWEN35_XML_PARAM_RE.finditer(params_body):
                    p_key = p_match.group(1).strip()
                    p_val = _coerce_param_value(p_match.group(2))
                    args_dict[p_key] = p_val
                parsed_args = args_dict

        if parsed_name and parsed_args is not None:
            call_counter += 1
            calls.append({
                "id": f"call_{call_counter}",
                "type": "function",
                "function": {
                    "name": parsed_name,
                    "arguments": parsed_args,
                },
            })

    if not calls:
        return text, []

    cleaned_content = TOOL_CALL_TAG_RE.sub("", text).strip()
    return cleaned_content, calls


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Refuse all HTTP 3xx redirects to prevent redirect-based SSRF to external or cloud hosts."""

    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
        raise urllib.error.HTTPError(
            req.full_url,
            code,
            f"Refusing HTTP {code} redirect to '{newurl}' (redirects disabled for local SSRF safety).",
            headers,
            fp,
        )


class LocalOpenAICompatClient:
    """Minimal stdlib HTTP client for local `mlx_lm.server` or `oMLX` (no redirects)."""

    def __init__(self, base_url: str, timeout_seconds: float = 180.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        # Disable proxies AND HTTP redirects so local requests never leak to external hosts.
        self._opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({}),
            _NoRedirectHandler(),
        )

    def chat(
        self,
        *,
        model: str,
        messages: List[Dict[str, Any]],
        temperature: float = 0.7,
        max_tokens: int = 768,
        tools: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if tools:
            payload["tools"] = list(tools)

        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self._opener.open(req, timeout=self.timeout_seconds) as resp:
            body = json.loads(resp.read().decode("utf-8"))

        choices = body.get("choices")
        if not isinstance(choices, list) or not choices:
            raise RuntimeError(f"Local endpoint returned empty choices: {body}")
        message = choices[0].get("message")
        if not isinstance(message, dict):
            raise RuntimeError(f"Local endpoint returned malformed choice message: {choices[0]}")
        # If local OpenAI-compatible server returned raw `<tool_call>` XML in content, parse it cleanly.
        if not message.get("tool_calls") and isinstance(message.get("content"), str) and "<tool_call>" in message["content"]:
            cleaned, parsed_calls = parse_qwen35_tool_calls(message["content"])
            if parsed_calls:
                message = dict(message)
                message["content"] = cleaned
                message["tool_calls"] = parsed_calls
        return message


class DirectMLXLMClient:
    """Lazy-loaded in-process `mlx-lm` backend with single-model Metal eviction.

    Evicts the previously loaded model and clears MLX Metal cache whenever switching
    models so `Qwen3.5-35B-A3B` (~26 GB) and `Qwen3.5-27B` (~29 GB) never reside in
    Metal RAM simultaneously on M1 Max 64 GB (~48 GB Metal pool).
    """

    def __init__(self) -> None:
        self._active_model_id: Optional[str] = None
        self._active_pair: Optional[Tuple[Any, Any]] = None

    def evict(self) -> None:
        """Unload active model weights and reclaim MLX Metal allocator cache."""
        self._active_model_id = None
        self._active_pair = None
        gc.collect()
        try:
            import mlx.core as mx  # type: ignore

            if hasattr(mx, "clear_cache"):
                mx.clear_cache()
            elif hasattr(mx, "metal") and hasattr(mx.metal, "clear_cache"):
                mx.metal.clear_cache()
        except ImportError:
            pass

    def _get_model(self, model_id: str) -> Tuple[Any, Any]:
        if self._active_model_id != model_id or self._active_pair is None:
            if self._active_pair is not None:
                self.evict()
            try:
                from mlx_lm import load as mlx_load  # type: ignore
            except ImportError as exc:
                raise RuntimeError(
                    "Direct --backend mlx-lm requires `mlx-lm` installed (run via `uv run python generate_synthetic.py`)."
                ) from exc
            self._active_pair = mlx_load(model_id)
            self._active_model_id = model_id
        return self._active_pair

    supports_thinking_toggle = True

    def chat(
        self,
        *,
        model: str,
        messages: List[Dict[str, Any]],
        temperature: float = 0.7,
        max_tokens: int = 768,
        tools: Optional[Sequence[Dict[str, Any]]] = None,
        enable_thinking: bool = False,
    ) -> Dict[str, Any]:
        from mlx_lm import generate as mlx_generate  # type: ignore
        from mlx_lm.sample_utils import make_sampler  # type: ignore

        mdl, tokenizer = self._get_model(model)
        # Ensure tool_calls[].function.arguments are dicts before Qwen 3.5 chat_template.jinja `|items`.
        normalized_messages: List[Dict[str, Any]] = []
        for raw_msg in messages:
            msg_copy = copy.deepcopy(raw_msg)
            if isinstance(msg_copy.get("tool_calls"), list):
                for tc in msg_copy["tool_calls"]:
                    if isinstance(tc, dict) and isinstance(tc.get("function"), dict):
                        raw_args = tc["function"].get("arguments")
                        if isinstance(raw_args, str):
                            try:
                                parsed = json.loads(raw_args)
                                if isinstance(parsed, dict):
                                    tc["function"]["arguments"] = parsed
                            except json.JSONDecodeError:
                                pass
            normalized_messages.append(msg_copy)

        if hasattr(tokenizer, "apply_chat_template"):
            kwargs: Dict[str, Any] = {
                "tokenize": False,
                "add_generation_prompt": True,
                "enable_thinking": enable_thinking,
            }
            if tools:
                kwargs["tools"] = list(tools)
            try:
                prompt = tokenizer.apply_chat_template(normalized_messages, **kwargs)
            except TypeError:
                kwargs.pop("enable_thinking", None)
                prompt = tokenizer.apply_chat_template(normalized_messages, **kwargs)
        else:
            prompt = "\n".join(f"{m['role']}: {m.get('content', '')}" for m in normalized_messages) + "\nassistant:"

        sampler = make_sampler(temp=temperature)
        text = mlx_generate(mdl, tokenizer, prompt=prompt, max_tokens=max_tokens, sampler=sampler)
        cleaned, parsed_calls = parse_qwen35_tool_calls(text)
        msg: Dict[str, Any] = {"role": "assistant", "content": cleaned}
        if parsed_calls:
            msg["tool_calls"] = parsed_calls
        return msg


def _parse_judge_json(raw_text: str) -> Dict[str, Any]:
    cleaned = raw_text.strip()
    if "</think>" in cleaned:
        cleaned = cleaned.split("</think>", 1)[1].strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        brace_start = cleaned.find("{")
        brace_end = cleaned.rfind("}")
        if brace_start != -1 and brace_end > brace_start:
            cleaned = cleaned[brace_start : brace_end + 1]
    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError("Judge response did not decode to a JSON object")
    return parsed


def _execute_local_tool_call(
    call: Dict[str, Any],
    *,
    call_id: str,
    scenario: ScenarioSpec,
    verify_code: bool,
) -> Dict[str, Any]:
    """Execute one simulated/sandboxed Endymion tool call and return a `role: "tool"` message."""
    fn = call.get("function") if isinstance(call, dict) and "function" in call else call
    name = fn.get("name", "unknown") if isinstance(fn, dict) else "unknown"
    raw_args = fn.get("arguments", {}) if isinstance(fn, dict) else {}
    parsed_args: Dict[str, Any] = {}
    if isinstance(raw_args, dict):
        parsed_args = raw_args
    elif isinstance(raw_args, str) and raw_args.strip():
        try:
            decoded = json.loads(raw_args)
            if isinstance(decoded, dict):
                parsed_args = decoded
        except json.JSONDecodeError:
            parsed_args = {}

    tool_payload: Dict[str, Any] = {"ok": True, "tool": name}
    if name == "read_learner_profile":
        tool_payload = {"profile": scenario.learner_profile}
    elif name == "emit_visual_artifact":
        tool_payload = {"rendered": True}
    elif name == "search_study_sources":
        tool_payload = {"hits": [], "note": "No matching local document indexed for post-cutoff query."}
    elif name == "verify_code_snippet" and verify_code:
        lang = str(parsed_args.get("language", ""))
        code = str(parsed_args.get("code", ""))
        expected = parsed_args.get("expected_output")
        exec_res = verify_code_snippet_sandboxed(
            lang,
            code,
            expected_output=str(expected) if expected is not None else None,
        )
        tool_payload = {
            "language": exec_res.language,
            "succeeded": exec_res.succeeded,
            "timed_out": exec_res.timed_out,
            "compile_exit_code": exec_res.compile_exit_code,
            "run_exit_code": exec_res.run_exit_code,
            "stdout": exec_res.stdout,
            "stderr": exec_res.stderr,
            "expected_output_matched": exec_res.expected_output_matched,
        }
    return {
        "role": "tool",
        "name": name,
        "tool_call_id": call_id,
        "content": json.dumps(tool_payload, sort_keys=True),
    }


def _build_tutor_system_prompt(scenario: ScenarioSpec) -> str:
    """Attach the Stable Learner Profile to the tutor system prompt, matching PromptCompiler.swift."""
    anchors = ", ".join(scenario.anchor_domains) if scenario.anchor_domains else "General Systems"
    profile = scenario.learner_profile
    return (
        MASTER_TUTOR_SYSTEM_PROMPT.strip()
        + "\n8. Strict Tool & Word Discipline: On tool-call turns, emit the tool call directly with 0–20 words of preamble (never write a long essay alongside a tool call). Keep EVERY final visible prose reply strictly within the Turn Budget word ceiling (typically 90–160 words, NEVER over 200 words).\n\n"
        + "## Stable Learner Profile\n"
        + f"- Anchor Domains: {anchors}\n"
        + f"- Abstraction Direction: {profile.get('abstraction_direction', 'bottom_up')}\n"
        + f"- Pacing Mode: {profile.get('pacing_mode', 'socratic')}\n"
        + f"- Depth Target: {profile.get('depth_target', 'engineering_implementation')}\n"
        + f"- Cognitive Budget: {profile.get('cognitive_budget', 'deep_focus')}\n"
    )


def _build_runtime_turn_suffix(
    scenario: ScenarioSpec,
    turn_idx: int,
    total_exchanges: int,
    *,
    max_words: int = 220,
) -> str:
    """Format a dynamic turn-end directive aligned with Swift's PromptCompiler.compileTurnSuffix."""
    budget_name = str(scenario.learner_profile.get("cognitive_budget", "balanced"))
    target_hi = min(max_words - 40, 120 if budget_name == "short" else 165)
    target_lo = 60 if budget_name == "short" else 90

    if scenario.slice_name == "tool_and_freshness" and "hint_ladder" in scenario.pillar_or_domain:
        phases = [
            ("intuition_and_anchor", "Plain Intuition & Anchor", 0, True, True),
            ("hint_ladder", "Hint Ladder", 1, False, True),
            ("hint_ladder", "Hint Ladder", 2, False, True),
            ("transfer_challenge", "Transfer Challenge", 0, False, True),
        ]
    else:
        phases = [
            ("intuition_and_anchor", "Plain Intuition & Anchor", 0, True, True),
            ("active_check", "Active Check", 0, False, True),
            ("formalize_and_name", "Formalize & Name", 0, True, True),
            ("consolidate", "Consolidate", 0, False, True),
        ]
    phase_id, phase_label, hint_rung, req_visual, req_check = phases[min(turn_idx, len(phases) - 1)]

    lines = [
        "\n---",
        "### Pedagogical State",
        f"phase: {phase_id} ({phase_label})",
        f"concept_id: {scenario.scenario_id}",
        f"hint_rung: {hint_rung}",
        "",
        "### Turn Budget",
        f"max_new_ideas: {1 if budget_name == 'short' else 2}",
        f"target_words: {target_lo}...{target_hi}",
        f"requires_visual_artifact: {'true' if req_visual else 'false'}",
        f"requires_check_in_question: {'true' if req_check else 'false'}",
        f"tone_guidance: Keep visible prose strictly <= {target_hi} words; use anchor domains ({', '.join(scenario.anchor_domains)}) with an explicit analogy boundary."
        + (
            " MANDATORY: Call emit_visual_artifact (mermaid, memory_layout, trace_table, or comparison_table) BEFORE your final prose reply on this turn."
            if req_visual
            else ""
        ),
    ]
    if phase_id == "hint_ladder" and 1 <= hint_rung <= 3:
        lines.extend([
            "",
            "### Active Hint Ladder Constraints",
            f"rung: {hint_rung}",
            "allows_final_solution_reveal: false",
            "instruction: Guide with a focused question or analogy only; NEVER reveal the final answer.",
        ])
    return "\n".join(lines)


def draft_roleplay_dialogue(
    scenario: ScenarioSpec,
    client: Any,
    *,
    generator_model: str,
    verify_code: bool = True,
    max_tool_rounds: int = MAX_TOOL_ROUNDS,
    max_words: int = 220,
) -> Optional[List[Dict[str, Any]]]:
    """Run Master Tutor <-> Simulated Learner roleplay with multi-round tool execution."""
    from validate_dataset import count_prose_words

    tutor_messages: List[Dict[str, Any]] = [
        {"role": "system", "content": _build_tutor_system_prompt(scenario)},
    ]
    learner_system = SIMULATED_LEARNER_PROMPT_TEMPLATE.format(
        topic=scenario.topic,
        anchors=", ".join(scenario.anchor_domains),
        cognitive_budget=scenario.learner_profile["cognitive_budget"],
        abstraction_direction=scenario.learner_profile["abstraction_direction"],
        scenario_directive=scenario.scenario_directive,
    )
    learner_messages: List[Dict[str, Any]] = [
        {"role": "system", "content": learner_system},
        {
            "role": "user",
            "content": f"Start the study session by asking Endymion to teach you: {scenario.topic}.",
        },
    ]

    exchanges = max(2, scenario.target_turns // 2)
    tool_id_seq = 0
    soft_word_limit = max(120, max_words - 25)
    use_cs_thinking = scenario.slice_name in ("cs_core", "tool_and_freshness")

    for turn_idx in range(exchanges):
        learner_kwargs: Dict[str, Any] = {
            "model": generator_model,
            "messages": learner_messages,
            "temperature": 0.8,
            "max_tokens": 160,
        }
        if getattr(client, "supports_thinking_toggle", False):
            learner_kwargs["enable_thinking"] = False
        learner_reply = client.chat(**learner_kwargs)
        learner_text = str(learner_reply.get("content", "")).strip()
        if "</think>" in learner_text:
            learner_text = learner_text.split("</think>", 1)[1].strip()
        if not learner_text:
            return None
        turn_suffix = _build_runtime_turn_suffix(
            scenario,
            turn_idx,
            exchanges,
            max_words=max_words,
        )
        tutor_messages.append({"role": "user", "content": learner_text + turn_suffix})
        learner_messages.append({"role": "assistant", "content": learner_text})

        # Multi-round tool loop (up to `max_tool_rounds`) so fail -> fix -> re-verify works end-to-end.
        final_tutor_text = ""
        for round_idx in range(max(1, max_tool_rounds) + 1):
            allow_more_tools = round_idx < max_tool_rounds
            tutor_kwargs: Dict[str, Any] = {
                "model": generator_model,
                "messages": tutor_messages,
                "temperature": 0.45,
                "max_tokens": 1400 if (use_cs_thinking and getattr(client, "supports_thinking_toggle", False)) else 896,
                "tools": ENDYMION_TOOL_SCHEMAS if allow_more_tools else None,
            }
            if getattr(client, "supports_thinking_toggle", False):
                tutor_kwargs["enable_thinking"] = use_cs_thinking
            tutor_reply = client.chat(**tutor_kwargs)
            raw_tool_calls = tutor_reply.get("tool_calls") if allow_more_tools else None
            tutor_content = str(tutor_reply.get("content") or "")

            # If thinking output was truncated before `</think>`, retry cleanly without thinking.
            if (
                "<think>" in tutor_content
                and "</think>" not in tutor_content
                and getattr(client, "supports_thinking_toggle", False)
            ):
                retry_kwargs = dict(tutor_kwargs)
                retry_kwargs["enable_thinking"] = False
                retry_kwargs["max_tokens"] = 768
                tutor_reply = client.chat(**retry_kwargs)
                raw_tool_calls = tutor_reply.get("tool_calls") if allow_more_tools else None
                tutor_content = str(tutor_reply.get("content") or "")

            if isinstance(raw_tool_calls, list) and raw_tool_calls:
                normalized_calls: List[Dict[str, Any]] = []
                tool_responses: List[Dict[str, Any]] = []
                for raw_call in raw_tool_calls:
                    if not isinstance(raw_call, dict):
                        continue
                    call_copy = copy.deepcopy(raw_call)
                    existing_id = call_copy.get("id")
                    if not isinstance(existing_id, str) or not existing_id.strip():
                        tool_id_seq += 1
                        call_id = f"call_{tool_id_seq}"
                        call_copy["id"] = call_id
                    else:
                        call_id = existing_id.strip()
                    normalized_calls.append(call_copy)
                    tool_responses.append(
                        _execute_local_tool_call(
                            call_copy,
                            call_id=call_id,
                            scenario=scenario,
                            verify_code=verify_code,
                        )
                    )
                if not normalized_calls:
                    return None
                # Keep tool-call turns free of duplicated visible prose (preserve optional <think> only).
                if "</think>" in tutor_content:
                    think_end = tutor_content.find("</think>") + len("</think>")
                    tutor_content = tutor_content[:think_end].strip()
                elif len(tutor_content.split()) > 20:
                    tutor_content = ""
                tutor_messages.append({
                    "role": "assistant",
                    "content": tutor_content,
                    "tool_calls": normalized_calls,
                })
                tutor_messages.extend(tool_responses)
                continue

            if not tutor_content.strip():
                return None

            # One fast concise-tightening pass if prose exceeded the working-memory ceiling.
            if count_prose_words(tutor_content) > soft_word_limit:
                tighten_messages = [
                    {
                        "role": "system",
                        "content": (
                            "Tighten the following Endymion tutor reply so its visible prose "
                            f"(excluding code fences) is strictly under {soft_word_limit - 25} words. "
                            "Preserve all technical accuracy, anchor analogy + boundary, fenced code, "
                            "and the closing active check question. Return ONLY the tightened reply."
                        ),
                    },
                    {"role": "user", "content": tutor_content},
                ]
                tighten_kwargs: Dict[str, Any] = {
                    "model": generator_model,
                    "messages": tighten_messages,
                    "temperature": 0.2,
                    "max_tokens": 512,
                }
                if getattr(client, "supports_thinking_toggle", False):
                    tighten_kwargs["enable_thinking"] = False
                tightened = client.chat(**tighten_kwargs)
                tightened_text = str(tightened.get("content") or "").strip()
                if "</think>" in tightened_text:
                    tightened_text = tightened_text.split("</think>", 1)[1].strip()
                if tightened_text and count_prose_words(tightened_text) <= max_words:
                    tutor_content = tightened_text

            tutor_messages.append({"role": "assistant", "content": tutor_content})
            final_tutor_text = tutor_content
            break

        if not final_tutor_text:
            return None
        visible_for_learner = final_tutor_text.split("</think>", 1)[1].strip() if "</think>" in final_tutor_text else final_tutor_text
        learner_messages.append({"role": "user", "content": visible_for_learner})

    return tutor_messages


def judge_and_finalize_dialogue(
    scenario: ScenarioSpec,
    tutor_messages: List[Dict[str, Any]],
    client: Any,
    *,
    generator_model: str,
    judge_model: str,
    min_judge_avg: float = 4.0,
    max_words: int = 220,
    verify_code: bool = True,
    rejection_stats: Optional[Dict[str, int]] = None,
) -> Optional[Dict[str, Any]]:
    """Score a drafted dialogue with Qwen3.5-27B judge and enforce validate_dataset gates."""
    def _bump(reason: str) -> None:
        if rejection_stats is not None:
            rejection_stats[reason] = rejection_stats.get(reason, 0) + 1

    # Fast deterministic pre-validation BEFORE spending 27B GPU time judging invalid drafts!
    preliminary_record: Dict[str, Any] = {
        "messages": tutor_messages,
        "tools": copy.deepcopy(list(ENDYMION_TOOL_SCHEMAS)),
        "metadata": {
            "scenario_id": scenario.scenario_id,
            "license": "Apache-2.0",
            "source": "qwen35_selfplay",
            "generator_model": generator_model,
            "judge_model": judge_model,
            "slice": scenario.slice_name,
            "pillar_or_domain": scenario.pillar_or_domain,
            "topic": scenario.topic,
            "learner_profile": scenario.learner_profile,
            "compiler_verified": bool(verify_code),
        },
    }
    pre_loaded = LoadedRecord(split="synthetic", source_file="<generated>", line_number=1, raw=preliminary_record, is_gold=False)
    pre_issues, _, _, _, pre_code_failed = validate_record(
        pre_loaded,
        max_words=max_words,
        strict_provenance=True,
        strict_tools=True,
        verify_code=verify_code,
    )
    if pre_issues or pre_code_failed > 0:
        if pre_code_failed > 0:
            _bump("code_verify_failed")
        elif any(i.code == "word_ceiling_exceeded" for i in pre_issues):
            _bump("word_ceiling_exceeded")
        else:
            _bump(f"validation:{pre_issues[0].code}" if pre_issues else "validation_other")
        return None

    judge_prompt = BLIND_JUDGE_PROMPT_TEMPLATE.format(
        topic=scenario.topic,
        slice_name=scenario.slice_name,
        pillar_or_domain=scenario.pillar_or_domain,
        dialogue_json=json.dumps(tutor_messages, ensure_ascii=False, indent=2),
    )
    judge_kwargs: Dict[str, Any] = {
        "model": judge_model,
        "messages": [{"role": "user", "content": judge_prompt}],
        "temperature": 0.0,
        "max_tokens": 512,
    }
    if getattr(client, "supports_thinking_toggle", False):
        judge_kwargs["enable_thinking"] = False
    judge_reply = client.chat(**judge_kwargs)
    try:
        rubric = _parse_judge_json(str(judge_reply.get("content") or ""))
    except (ValueError, json.JSONDecodeError):
        _bump("judge_json_parse")
        return None

    score_keys = (
        "technical_accuracy",
        "cognitive_load_discipline",
        "dual_coding_quality",
        "hint_ladder_fidelity",
        "analogy_and_boundary_quality",
        "tool_and_grounding_hygiene",
    )
    scores = [float(rubric[k]) for k in score_keys if isinstance(rubric.get(k), (int, float))]
    avg_score = (sum(scores) / len(scores)) if scores else 0.0
    if not rubric.get("pass") or avg_score < min_judge_avg:
        _bump("judge_rejected")
        return None

    record = preliminary_record
    record["metadata"]["judge_score"] = round(avg_score, 3)
    record["metadata"]["judge_rubric"] = rubric
    record["metadata"]["generated_at"] = datetime.now(timezone.utc).isoformat()
    return record


def run_roleplay_dialogue(
    scenario: ScenarioSpec,
    client: Any,
    *,
    generator_model: str,
    judge_model: str,
    min_judge_avg: float = 4.0,
    max_words: int = 220,
    verify_code: bool = True,
) -> Optional[Dict[str, Any]]:
    """Run Master Tutor <-> Simulated Learner roleplay, judge with 27B, and gate with validate_dataset."""
    tutor_messages = draft_roleplay_dialogue(
        scenario,
        client,
        generator_model=generator_model,
        verify_code=verify_code,
    )
    if tutor_messages is None:
        return None
    return judge_and_finalize_dialogue(
        scenario,
        tutor_messages,
        client,
        generator_model=generator_model,
        judge_model=judge_model,
        min_judge_avg=min_judge_avg,
        max_words=max_words,
        verify_code=verify_code,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate Apache 2.0 self-play tutoring dialogues using local Qwen3.5-35B-A3B + Qwen3.5-27B judge."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/raw/synthetic_qwen35.jsonl"),
        help="Destination JSONL file for accepted Apache 2.0 dialogues.",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=1350,
        help="Number of synthetic scenarios to plan/generate (default: 1350 = 800 CS + 400 general + 150 tool/freshness).",
    )
    parser.add_argument(
        "--backend",
        choices=("openai-compat", "mlx-lm"),
        default="openai-compat",
        help="Inference backend: local OpenAI-compatible server (oMLX/mlx_lm.server) or direct mlx-lm.",
    )
    parser.add_argument(
        "--base-url",
        default=DEFAULT_BASE_URL,
        help=f"Local OpenAI-compatible API base URL (default: {DEFAULT_BASE_URL}).",
    )
    parser.add_argument(
        "--allow-lan-endpoint",
        action="store_true",
        help="Allow non-localhost private RFC1918 / `.local` LAN endpoint (public & closed-API hosts remain blocked).",
    )
    parser.add_argument(
        "--generator-model",
        default=DEFAULT_GENERATOR_MODEL,
        help=f"Local Apache 2.0 fast drafting model (default: {DEFAULT_GENERATOR_MODEL}).",
    )
    parser.add_argument(
        "--judge-model",
        default=DEFAULT_JUDGE_MODEL,
        help=f"Local Apache 2.0 strict rubric judge model (default: {DEFAULT_JUDGE_MODEL}).",
    )
    parser.add_argument(
        "--two-pass",
        action="store_true",
        help="Draft all scenarios with generator model first, evict Metal weights, then judge all drafts (auto-enabled for --backend mlx-lm).",
    )
    parser.add_argument(
        "--min-judge-avg",
        type=float,
        default=4.0,
        help="Minimum average 0–5 rubric score from Qwen3.5-27B judge to accept a dialogue (default: 4.0).",
    )
    parser.add_argument(
        "--max-words",
        type=int,
        default=220,
        help="Cognitive-load word ceiling enforced by validate_dataset gate (default: 220).",
    )
    parser.add_argument(
        "--no-verify-code",
        action="store_true",
        help="Skip sandboxed compiler verification during generation (not recommended for CS slice).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic random seed for scenario generation (default: 42).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Plan scenarios and verify prompts, tool schemas, and Apache 2.0 provenance guards with zero network/model load.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON summary.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        validate_open_weight_provenance(
            args.generator_model,
            args.judge_model,
            args.base_url,
            allow_lan_endpoint=args.allow_lan_endpoint,
        )
    except ValueError as exc:
        print(f"Provenance Guard Error: {exc}", file=sys.stderr)
        return 2

    contract_errors = validate_prompt_and_tool_contracts()
    if contract_errors:
        for err in contract_errors:
            print(f"Contract Error: {err}", file=sys.stderr)
        return 2

    scenarios = build_scenario_plan(total_count=args.count, seed=args.seed)
    plan_summary = summarize_scenario_plan(scenarios)

    if args.dry_run:
        payload = {
            "dry_run": True,
            "license": "Apache-2.0",
            "source": "qwen35_selfplay",
            "backend": args.backend,
            "base_url": args.base_url,
            "generator_model": args.generator_model,
            "judge_model": args.judge_model,
            "tool_schema_count": len(ENDYMION_TOOL_SCHEMAS),
            "tool_names": sorted(t["function"]["name"] for t in ENDYMION_TOOL_SCHEMAS),
            "prompt_contracts_valid": True,
            "plan": plan_summary,
            "sample_scenarios": [s.to_dict() for s in scenarios[:3]],
        }
        if args.json:
            print(json.dumps(payload, indent=2, sort_keys=True))
        else:
            print("=== Endymion Synthetic Dataset Generator [DRY RUN] ===")
            print("License / Source:    Apache-2.0 / qwen35_selfplay")
            print(f"Backend:             {args.backend} ({args.base_url})")
            print(f"Generator Model:     {args.generator_model}")
            print(f"Judge Model:         {args.judge_model}")
            print(f"Verified Tools:      {len(ENDYMION_TOOL_SCHEMAS)}/8 canonical Endymion schemas")
            print(f"Planned Scenarios:   {plan_summary['total_scenarios']}")
            print(f"  Slices:            {plan_summary['slices']}")
            print(f"  CS Pillars ({len(plan_summary['cs_pillars'])}):    {plan_summary['cs_pillars']}")
            print(f"  General Domains:   {plan_summary['general_domains']}")
            print(f"  Tool/Freshness:    {plan_summary['tool_and_freshness_archetypes']}")
            print(f"  Code-Verified:     {plan_summary['code_verified_scenarios']} scenarios")
            print("Prompt & schema checks: PASS (zero network/model calls executed)")
        return 0

    client: Any = (
        LocalOpenAICompatClient(args.base_url)
        if args.backend == "openai-compat"
        else DirectMLXLMClient()
    )
    use_two_pass = args.two_pass or (args.backend == "mlx-lm")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    accepted = 0
    rejected = 0
    rejection_stats: Dict[str, int] = {}

    with args.output.open("w", encoding="utf-8") as fh:
        if use_two_pass:
            drafts: List[Tuple[ScenarioSpec, List[Dict[str, Any]]]] = []
            for idx, scenario in enumerate(scenarios, start=1):
                msgs = draft_roleplay_dialogue(
                    scenario,
                    client,
                    generator_model=args.generator_model,
                    verify_code=not args.no_verify_code,
                    max_words=args.max_words,
                )
                if msgs is None:
                    rejected += 1
                    rejection_stats["draft_empty"] = rejection_stats.get("draft_empty", 0) + 1
                else:
                    drafts.append((scenario, msgs))
                if idx % 5 == 0 or idx == len(scenarios):
                    print(
                        f"[generate_synthetic:draft] {idx}/{len(scenarios)} drafted (kept={len(drafts)})",
                        file=sys.stderr,
                        flush=True,
                    )
            if hasattr(client, "evict"):
                client.evict()
            for idx, (scenario, msgs) in enumerate(drafts, start=1):
                record = judge_and_finalize_dialogue(
                    scenario,
                    msgs,
                    client,
                    generator_model=args.generator_model,
                    judge_model=args.judge_model,
                    min_judge_avg=args.min_judge_avg,
                    max_words=args.max_words,
                    verify_code=not args.no_verify_code,
                    rejection_stats=rejection_stats,
                )
                if record is None:
                    rejected += 1
                else:
                    fh.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
                    fh.flush()
                    accepted += 1
                if idx % 5 == 0 or idx == len(drafts):
                    print(
                        f"[generate_synthetic:judge] {idx}/{len(drafts)} judged "
                        f"(accepted={accepted}, rejected={rejected}, reasons={rejection_stats})",
                        file=sys.stderr,
                        flush=True,
                    )
        else:
            for idx, scenario in enumerate(scenarios, start=1):
                record = run_roleplay_dialogue(
                    scenario,
                    client,
                    generator_model=args.generator_model,
                    judge_model=args.judge_model,
                    min_judge_avg=args.min_judge_avg,
                    max_words=args.max_words,
                    verify_code=not args.no_verify_code,
                )
                if record is None:
                    rejected += 1
                else:
                    fh.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
                    fh.flush()
                    accepted += 1
                if idx % 5 == 0 or idx == len(scenarios):
                    print(
                        f"[generate_synthetic] {idx}/{len(scenarios)} processed "
                        f"(accepted={accepted}, rejected={rejected})",
                        file=sys.stderr,
                        flush=True,
                    )

    result_summary = {
        "dry_run": False,
        "output": str(args.output),
        "planned": len(scenarios),
        "accepted": accepted,
        "rejected": rejected,
        "rejection_stats": rejection_stats,
    }
    if args.json:
        print(json.dumps(result_summary, indent=2, sort_keys=True))
    else:
        print(
            f"Wrote {accepted} verified Apache-2.0 dialogues to {args.output} "
            f"({rejected} filtered out; reasons={rejection_stats})."
        )
    return 0 if accepted > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
