# Cognitive Science & Neuroscience Tutor Upgrades (v2 — All 12 Theories, Layer-Matched & A/B Gated)

Status: approved (queued strictly after Milestone 6 completion)

> **Execution Gate:** Do **not** alter `Sources/EndymionPedagogy/PromptCompiler.swift`, `Sources/EndymionEval/`, or `training/` until Milestone 6 (`v2` `9B` + `4B` training, fuse, 4-bit export, parity check, and `endymion-eval --compare` against saved baselines) finishes cleanly. Keeping runtime prompts and `EndymionEval` frozen preserves apples-to-apples Milestone 6 verification.
>
> **A/B Ship-or-Drop Rule:** Every code and model-training step below lands on an isolated git worktree branch, passes independent `code-reviewer` approval, and clears its objective A/B gate against the Milestone 6 `v2` baseline before merging to `main` (zero degradation on original Milestone 6 pedagogy, CS accuracy, personalization, or anti-forgetting suites).

## Goal

Integrate all **12 peer-reviewed neuroscience and cognitive psychology principles** into Endymion at their exact right architectural layer — putting conversational teaching habits in `EndymionPedagogy` + v3 LoRA training data, putting memory-card modality rotation & threshold-concept tagging in `EndymionMemory`, and putting distraction-free waking-replay micro-breaks in `EndymionUI` — so learners achieve deeper conceptual change, stronger long-term transfer, and zero unnecessary prompt or weight bloat.

## Approach (Layer Mapping & Rejected Alternative)

Each theory lives only where it produces durable gains without hurting working memory, latency, or prefix-cache reuse:

| # | Theory / Mechanism | Primary Layer | Guardrail Against Backfire |
| :-: | :--- | :--- | :--- |
| **1** | **Productive Failure / Pretesting** *(Sinha & Kapur 2021; `g ≈ 0.54–0.66`)* | `EndymionPedagogy` + v3 LoRA | Gated strictly to `balanced` / `deepFocus` (never `shortTired` or high-error overload) |
| **2** | **Contrasting Cases & Discriminative Interleaving** *(Alfieri 2013 `d=0.50`; Brunmair & Richter 2019 `g=0.42`)* | `EndymionMemory` + `EndymionPedagogy` + v3 LoRA | Pairs confusable sibling concepts (`mastery > 0.30`) via `comparison_table` / `code_diff` and interleaved FSRS warm-ups |
| **3** | **Structured Self-Explanation & Elaborative Interrogation** *(Bisra 2018 `g=0.55`)* | `EndymionPedagogy` + v3 LoRA | Anchored strictly to a specific line/step in a worked trace (never vague open-ended "why?" on novices) |
| **4** | **3-Beat Refutation Text & Memory Reconsolidation** *(Schroeder & Kucera 2022; Nader)* | `EndymionPedagogy` + v3 LoRA | Upgrades `repairMisconception` to neutral *Reactivate → Falsify → Replace* sequence |
| **5** | **Backward-Faded Worked Examples (Completion Problems)** *(Sweller / Renkl CLT)* | `EndymionPedagogy` + v3 LoRA | Proactively blanks final pivotal step ONLY when `mastery < 0.65` (prevents expertise reversal) |
| **6** | **Protégé Effect ("Teach It Back" / Teachable Agent)** *(Kobayashi `g ≈ 0.48`)* | `EndymionPedagogy` + v3 LoRA | Triggered on `consolidate` / `transferChallenge` for key concepts (and foreshadowed upfront) |
| **7** | **Curiosity Priming & Dopaminergic Information-Gap (PACE / STC)** *(Gruber & Ranganath; Morris & Frey)* | `EndymionPedagogy` + v3 LoRA | Dry, concrete 1-sentence technical paradox opening `intuitionAndAnchor` (no clickbait) |
| **8** | **ICAP Engagement Ladder** *(Chi & Wylie: Passive → Active → Constructive → Interactive)* | `EndymionPedagogy` + v3 LoRA | Bans passive yes/no check-ins; pushes to Constructive/Interactive and steps down automatically on `shortTired` |
| **9** | **Threshold Concepts & Liminality / Anti-Mimicry** *(Meyer & Land)* | `EndymionMemory` (`ConceptNode`) + `EndymionPedagogy` + v3 LoRA | Opt-in `isThresholdConcept` tag normalizes foggy middle & requires anti-mimicry probe before mastery |
| **10** | **SDT Micro-Autonomy & Specific Competence Feedback** *(Deci & Ryan)* | `EndymionPedagogy` + v3 LoRA | At most 2 clean choices at phase transitions + names specifically what the learner reasoned right |
| **11** | **Waking Neural Replay Micro-Breaks** *(Buch, Cohen et al. 2021 NIH *Cell Reports*)* | **`EndymionUI` (`EndymionApp`) ONLY** *(never model weights)* | Opt-in 20-second quiet consolidation pause card after completing `consolidate` / heavy concepts, with 1-click Skip |
| **12** | **Transfer-Appropriate Processing & Modality-Rotated Reviews** *(Morris, Bransford & Franks; Bjork)* | **`EndymionMemory` (FSRS) + `PromptCompiler` + v3 LoRA** | Deterministically rotates `ReviewModality` (`explainIntuition → debugSnippet → contrastTradeoff → teachBack`) per FSRS rep |

- **Main alternative rejected:** Stuffing all 12 theories—including micro-break reminders and FSRS modality tracking—into the system prompt and LoRA weights alone. That would bloat the static prefix (hurting 16 GB RAM and training sequence headroom), make the tutor nag users to take breaks mid-chat, and fail to track which review modality or confusable sibling concept was actually tested last week.

---

## Steps

### Step 1 — `EndymionMemory`: Threshold Concept Tag, Modality-Rotated FSRS Reviews & Interleaved Confusable Pairs (`#2`, `#9`, `#12`)
- **Build:**
  - Add GRDB migration `v2_cognitive_science_metadata` in [EndymionMigrations.swift](../../Sources/EndymionMemory/EndymionMigrations.swift):
    - `concept_node.is_threshold_concept` (`BOOLEAN NOT NULL DEFAULT 0`) and optional `confusable_group` (`TEXT`) on `ConceptNode` ([Models.swift](../../Sources/EndymionMemory/Models.swift)).
    - `review_card.last_review_modality` (`TEXT`) on `ReviewCard` with pure-Swift `ReviewModality` enum (`explainIntuition`, `debugSnippet`, `contrastTradeoff`, `teachBack`) + deterministic `nextModality(after:reps:)` rotation.
  - Extend `MemoryStore` to fetch interleaved due-review pairs (pairing confusable siblings when `mastery > 0.30`) and persist `lastReviewModality` on FSRS updates without breaking existing v1 migrations or databases.
- **Done when:** `swift test --build-system native --filter EndymionMemoryTests` passes (including v1 → v2 migration round-trip, deterministic modality rotation across 4+ reps, threshold-concept CRUD, and interleaved confusable-neighbor queries).

### Step 2 — `EndymionPedagogy` & `EndymionCore`: Compact PromptCompiler Directives & Budget Gates (`#1`–`#10`, `#12`)
- **Build:**
  - Extend `DueReviewContext` with optional `recommendedModality: String?` and `interleaveContrastTitle: String?`, and extend `PedagogicalState` / `PromptCompiler.compileTurnSuffix` with compact, gated cognitive-strategy hints inside `<endymion_turn_context>` (keeping `StaticPrefix` byte-immutable and adding `<= 45` tokens to the static prefix!):
    - `#1` Productive Failure micro-puzzle directive on `diagnosePrior` ONLY when `cognitiveBudget != .shortTired && consecutiveErrors == 0`.
    - `#2` Contrasting-case directive on `formalizeAndName` / `repairMisconception` / interleaved `warmUpReview` (`mastery > 0.30`).
    - `#3` Step-anchored causal Self-Explanation directive on `concreteTrace` / `activeCheck`.
    - `#4` 3-Beat Refutation (`Reactivate → Falsify → Replace`) directive on `repairMisconception`.
    - `#5` Backward-Faded Completion directive on `concreteTrace` ONLY when `mastery < 0.65`.
    - `#6` Protégé Teach-Back directive on `consolidate` / `transferChallenge` (foreshadowed cleanly).
    - `#7` Dry 1-sentence technical paradox hook directive on `intuitionAndAnchor`.
    - `#8` ICAP engagement level (`constructive` / `interactive`, automatically stepping down to `active` / `constructive` under `shortTired`) banning yes/no check-ins.
    - `#9` Liminality normalization & anti-mimicry check when `isThresholdConcept == true`.
    - `#10` Specific competence acknowledgment + optional 2-option micro-autonomy fork at phase transitions.
  - Wire `TutorOrchestrator` to pass `isThresholdConcept`, `recommendedModality`, and `interleaveContrastTitle` from `EndymionMemory` into `PromptCompiler`.
- **Done when:** `swift test --build-system native --filter "EndymionPedagogyTests|EndymionCoreTests"` passes (including static-prefix immutability, token-budget invariance, `shortTired` downshift, `mastery >= 0.65` guidance-fading cutoff, and anti-mimicry trigger tests).

### Step 3 — `EndymionUI`: Waking Neural Replay 20-Second Consolidation Pause Card (`#11`)
- **Build:**
  - Add a subtle, opt-in `ConsolidationPauseCardView` in `Sources/EndymionUI/` + state/timer controller in `TutorWorkspaceModel` (default enabled, toggleable in `LearnerSettingsView`).
  - Triggers ONLY after completing a `consolidate` turn or crossing a mastery threshold on a heavy/threshold concept: invites a distraction-free **20-second quiet waking-replay pause** (minimal visual breathing/countdown ring, zero notifications/prompts, 1-click **Skip** or **Done**), and logs pause completion cleanly without blocking or spamming chat turns.
- **Done when:** `swift test --build-system native --filter EndymionUITests` passes (covering trigger gating, 1-click skip, setting toggle off = never triggers, and timer cancellation on session switch/shutdown).

### Step 4 — `EndymionEval`: Additive Cognitive-Science Evaluation Suite (`--suite cogsci`)
- **Build:**
  - Add an opt-in `cogsci` evaluation suite (12 targeted scenarios — 1 per cognitive-science strategy `#1`–`#10` + `#12` modality rotation, plus deterministic checks for banned passive yes/no check-ins, 3-beat refutation structure, backward-faded blank step, and SDT `<= 2` option cap) WITHOUT modifying the original 30-scenario `pedagogy`, 40-probe `cs`, `personalization`, or `antiforgetting` suites!
- **Done when:** `swift test --build-system native --filter EndymionEvalTests` and `swift run --build-system native endymion-eval --mode mock --suite cogsci` pass cleanly.

### Step 5 — `training/` v3 Synthetic Dataset Extension, Training & Objective A/B Ship-or-Drop Gate
- **Build:**
  - Mirror Step 2's exact compact `PromptCompiler` directives in [generate_synthetic.py](../../training/generate_synthetic.py) and add dedicated scenario archetypes covering `#1`–`#10` + `#12` modality rotation (preserving all 10 phases, all 7 offline tools, `<= 2560`-token envelope, and Apache 2.0 `35B-A3B` + `27B` provenance).
  - Add deterministic audit checks in [validate_dataset.py](../../training/validate_dataset.py) rejecting passive `"Does that make sense?"` check-ins and validating backward-faded / refutation / teach-back scenarios.
  - Generate an aligned v3 Apache 2.0 dataset (~180–220 dialogues), train calibrated `9B-8bit` and `4B-BF16` LoRA adapters (combining with ORPO from `post-v1-mlx-optimizations.md` if ORPO passes its gate), fuse at high precision → clean export.
- **Objective A/B Gate:**
  - **Control (A):** Winning Milestone 6 `v2` fused checkpoint (`9B` & `4B`).
  - **Treatment (B):** Cognitive-Science `v3` fused checkpoint (`9B` & `4B`), evaluated via `endymion-eval --compare` on BOTH the original 4 suites AND `--suite cogsci` under the identical `Qwen3.5-27B-6bit` blind judge.
  - **Ship-or-Drop Rule:** Adopt `v3` weights **only if** `--suite cogsci` improves by **`>= +5.0%`** AND original `pedagogy` / `cs` / `personalization` / `antiForgetting` show **zero regression** (`<= 1.0%` noise tolerance, `antiForgetting` drop `<= 1.0%`).
- **Done when:** `cd training && uv run python -m unittest discover -s tests -v` passes AND the controlled A/B `v2` vs. `v3` scorecard is recorded below with a Keep/Drop verdict.

---

## Tests

- **Headless Swift (`EndymionMemoryTests`, `EndymionPedagogyTests`, `EndymionCoreTests`, `EndymionUITests`, `EndymionEvalTests`):** SQLite v1→v2 migration & modality rotation, `shortTired`/`mastery` cognitive-strategy gates, static-prefix byte immutability, waking-replay pause card lifecycle, and deterministic `cogsci` mock eval.
- **Python Training Toolkit (`training/tests/test_training_pipeline.py`):** Exact Swift↔Python parity for upgraded `PromptCompiler` turn context, passive-check-in rejection, and `<= 2560`-token envelope verification.
- **Live GPU A/B Benchmark (`endymion-eval --compare`):** Head-to-head `v2` vs. `v3` comparison on original suites + `--suite cogsci` using identical `Qwen3.5-27B-6bit` judge and hardware telemetry budget (`< 11,264 MiB` for 16 GB mini).

## Risks & Unknowns

- **Prompt & Token Budget Creep:** Adding too many verbose directives could push single-exchange turns over M1 Max's `2560`-token Metal training window. *Mitigation:* Keep `StaticPrefix` additions `<= 45` tokens and inject only the 1–2 active strategy tags relevant to the current phase inside `<endymion_turn_context>`.
- **Cognitive Friction / Over-Scaffolding:** Stacking Productive Failure, Self-Explanation, and Protégé Teach-Back simultaneously on every turn would exhaust learners. *Mitigation:* Each strategy fires only on its designated phase (`diagnosePrior`, `concreteTrace`, `repairMisconception`, `consolidate`) and automatically softens on `shortTired` or high mastery (`>= 0.65`).
- **Baseline Contamination:** Editing `PromptCompiler` before Milestone 6 completes would skew v2 comparisons. *Mitigation:* Strictly blocked behind the Milestone 6 completion gate.

## Progress

- [ ] Step 1 — `EndymionMemory`: Threshold Concept Tag, Modality-Rotated FSRS Reviews & Interleaved Confusable Pairs (`#2`, `#9`, `#12`)
- [ ] Step 2 — `EndymionPedagogy` & `EndymionCore`: Compact PromptCompiler Directives & Budget Gates (`#1`–`#10`, `#12`)
- [ ] Step 3 — `EndymionUI`: Waking Neural Replay 20-Second Consolidation Pause Card (`#11`)
- [ ] Step 4 — `EndymionEval`: Additive Cognitive-Science Evaluation Suite (`--suite cogsci`)
- [ ] Step 5 — `training/` v3 Synthetic Dataset Extension, Training & Objective A/B Ship-or-Drop Gate
