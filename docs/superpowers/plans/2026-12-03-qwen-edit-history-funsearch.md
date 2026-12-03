# Qwen Edit-History FunSearch Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Measure Qwen's current program-editing behavior, then test whether a compact history of prior edits and outcomes reduces repeated/invalid edits and increases distinct Lean-verified results without changing the search action, prover, or reward.

**Architecture:** Keep the existing FunSearch-like tree in `program_search.search`: Qwen still emits one SEARCH/REPLACE diff against the selected parent, and the existing archive still selects parents and scores children. Add a structured proposal ledger that records every generated diff—including invalid and duplicate proposals—and a deterministic, bounded renderer that can append prior programs/diffs and their outcomes to later prompts. A single manifest-tracked configuration switch selects the unchanged control prompt or the feedback prompt; read-only evaluation code compares matched runs and produces the one-problem diagnostic needed to decide whether later prompts need more information.

**Tech Stack:** Python 3, Qwen3-8B through the existing `Live` adapter, MLX/MLX-LM, Lean 4.24.0/Mathlib v4.24.0, pytest, JSON run traces.

**Spec:** `docs/funsearch-handoff.md`

## Current Baseline Evidence

The saved cloud traces already identify the first diagnostic problem. On `lean_workbook_plus_28319`, episode `0002` produced 18 proposals, only 1 unique compilable program, 17 duplicates, no invalid diffs, and 1 Lean-verified result. Its second pass (`0010`) produced 18 proposals, 5 unique compilable programs, 13 duplicates, and another verified result. This is the best first theorem for prompt-history inspection because the failure is repeated valid edits, not diff syntax. Across other saved episodes, duplicates also reach 14/18 and 16/18 proposals, while invalid diffs are rare (three total in the completed traces). Therefore the first feedback condition should include tried canonical programs and outcomes; it should not add more general editing instructions.

The historical schema stores rejected diffs in a flat list, so it cannot reconstruct their exact interleaving with scored children or associate every rejection with its selected parent. Task 1 adds that missing evidence prospectively. Task 4 must report this limitation explicitly when reading historical traces rather than inventing chronology.

## Global Constraints

- Start both experimental conditions from `runs/steering-program-diff-cloud/checkpoints/12/adapters/`.
- Reuse the saved theorem panel and unsteered attempts from `runs/steering-program-diff-cloud/`.
- Hold the frozen prover, reward, theorem order, random seeds, proposal/scoring budgets, generation temperature `0.55`, and proof-token limit `384` fixed across conditions.
- Qwen's action remains a SEARCH/REPLACE diff against exactly one selected parent; do not add a separate edit planner or ask Qwen to rewrite the complete program.
- Feedback is observational only: it may describe previous proposals and outcomes, but it must not alter parent ranking, reward calculation, program validation, or training coefficients.
- Keep feedback deterministic and bounded so an episode cannot grow the prompt without limit.
- Preserve the current trace fields and dashboard behavior so historical runs remain readable.
- Use separate output directories for control and feedback runs; never resume one condition from the other's output directory.
- Treat distinct Lean-verified proofs and theorems solved as primary outcomes; mean reward is secondary because it includes proof-change credit.

## Review Focus

- A duplicate of the current parent and a duplicate of another branch must both be recorded as duplicates and shown without another Lean check.
- An invalid diff has no child program; history must show the rejected diff and the validation reason without pretending it was scored.
- A valid program that fails during rollout must remain in the proposal ledger even though it is excluded from searchable `nodes`.
- Feedback truncation must retain complete entries, never cut through a program/diff block, and produce identical text for identical history.
- With feedback disabled, prompt token IDs, proposal selection, trace compatibility, and training items must remain unchanged from the current control behavior.

---

### Task 1: Record Every Program Proposal as a Search Event

**Files:**
- Modify: `telepathy/finetune/program_search.py:152-218`
- Modify: `tests/test_program_search.py`

**Interfaces:**
- Consumes: the existing generated `(text, token_count, token_ids)` tuples, selected `parent`, canonicalized child `code`, rollout `result`, and reward fields.
- Produces: each `record["rounds"][i]` keeps its existing `parent` and `trials` keys and adds `proposals: list[dict]`; every proposal dictionary has `edit`, `status`, and optional `source`, `result`, and `net_reward`. `status` is exactly one of `invalid`, `duplicate`, `scored`, or `rollout_error`.

- [ ] **Step 1: Write failing tests for a complete proposal ledger**

Add tests that generate, in one or more batches, an invalid diff, a duplicate of the selected parent, a duplicate of a different known node, a scored child, and a child whose rollout returns `error`. Assert that proposal order matches generation order, all five proposals appear, only the scored/rollout children consume the Lean execution path, and existing `rounds[*].trials` remains limited to executed children.

- [ ] **Step 2: Run the focused tests and verify failure**

Run: `python3 -m pytest tests/test_program_search.py -q`

Expected: FAIL because rounds do not yet contain `proposals`, rejected diffs lose their parent/source association, and rollout errors are not classified in the trace.

- [ ] **Step 3: Add the proposal event dictionaries in `search`**

Build an event alongside every `candidates` entry, finalize executed events after `execute(batch_codes)`, and store the ordered events on the round. Keep `rejected_diffs` populated for backward compatibility. Do not change the existing candidate rewards, checked/attempted counters, node admission rule, `trials`, or `groups` used for policy training.

- [ ] **Step 4: Add compatibility assertions to the existing search test**

Extend `test_search_scores_the_patched_program_and_trains_on_diff_tokens` to assert that its prompt IDs, sampled completion tokens, training coefficient sign, archive result, and legacy trace fields are unchanged while the new scored proposal is present.

- [ ] **Step 5: Run the focused tests**

Run: `python3 -m pytest tests/test_program_search.py -q`

Expected: PASS (with the MLX-only vector test skipped when MLX is unavailable).

- [ ] **Step 6: Commit**

```bash
git add telepathy/finetune/program_search.py tests/test_program_search.py
git commit -m "feat: record every program search proposal"
```

### Task 2: Render a Small, Deterministic Edit History for Qwen

**Files:**
- Modify: `telepathy/finetune/program_search.py:15-149`
- Modify: `tests/test_program_search.py`

**Interfaces:**
- Consumes: `rounds: list[dict]` from Task 1 and the currently selected `parent: str`.
- Produces: `render_feedback(rounds: list[dict], parent: str, max_chars: int = 6000) -> str`.
- Produces: `prompt_for(..., feedback: str = "") -> list[int]`; an empty string follows the existing control path exactly.

- [ ] **Step 1: Write failing renderer tests**

Cover these assertions:

- valid proposals render the canonical full program, outcome label, pass/fail state, and a truncated Lean/runtime diagnostic;
- invalid proposals render the attempted diff and `invalid` label because no program exists;
- duplicate proposals render the canonical program and `duplicate` label, including programs reached from a different parent;
- the selected parent is identified as such when it appears in prior history;
- newest complete entries are retained when the `6000`-character budget is exceeded, and no partial entry is emitted;
- the same input produces byte-identical output.

- [ ] **Step 2: Run the renderer tests and verify failure**

Run: `python3 -m pytest tests/test_program_search.py -q`

Expected: FAIL because `render_feedback` does not exist.

- [ ] **Step 3: Implement the compact renderer**

Use a plain text format with one numbered entry per proposal:

```text
Previously tried programs and outcomes (do not repeat them):
Attempt 4 [duplicate]
Program:
<canonical program>
Outcome: already tried; no new rollout
```

For `scored` and `rollout_error`, include `Lean: passed|failed`, the proof prefix, and the relevant Lean/runtime diagnostic. For `invalid`, substitute `Diff:` for `Program:`. Render from newest to oldest until adding the next whole entry would exceed `max_chars`. Do not summarize programs into hashes: Qwen needs the actual program/diff to recognize a repeated edit.

- [ ] **Step 4: Append feedback at one prompt boundary**

Add `feedback` after the selected parent's proof/Lean result and before the diff-format instructions. Keep the theorem, current program, feature list, example diff, optional verified reference, chat history, and `DIFF_PREFIX` unchanged. When `feedback == ""`, do not add a heading, newline, or token.

- [ ] **Step 5: Test exact control equivalence**

Freeze the current control prompt text/IDs in a test fixture and assert that calling `prompt_for` with empty feedback yields the same IDs. Assert separately that nonempty feedback occurs exactly once and before the SEARCH/REPLACE instructions.

- [ ] **Step 6: Run the focused tests**

Run: `python3 -m pytest tests/test_program_search.py -q`

Expected: PASS.

- [ ] **Step 7: Commit**

```bash
git add telepathy/finetune/program_search.py tests/test_program_search.py
git commit -m "feat: render prior edit outcomes for qwen"
```

### Task 3: Add a Manifest-Tracked Control/Feedback Switch

**Files:**
- Modify: `telepathy/finetune/rl.yaml:1-30`
- Modify: `telepathy/finetune/rl.py` (`run_manifest` and configuration validation)
- Modify: `telepathy/finetune/program_search.py:152-218`
- Modify: `tests/test_program_search.py`
- Modify: `tests/test_behavior_training.py`

**Interfaces:**
- Consumes: `cfg["edit_feedback"]` with exact allowed values `control` or `history`.
- Produces: `manifest["behavior_training"]["archive"]["edit_feedback"]` and `record["edit_feedback"]`.

- [ ] **Step 1: Write failing configuration and search-mode tests**

Assert that `control` supplies `""` to `prompt_for`, `history` supplies `render_feedback(record["rounds"], parent)`, unknown values fail before model loading, and the selected value is stored in both manifest and episode trace.

- [ ] **Step 2: Run the focused tests and verify failure**

Run: `python3 -m pytest tests/test_program_search.py tests/test_behavior_training.py -q`

Expected: FAIL because `edit_feedback` is not a known setting or manifest field.

- [ ] **Step 3: Add the setting without creating additional knobs**

Set the default in `rl.yaml` to `control`. Validate the two exact strings in `rl.main`, add the field to the archive section of `run_manifest`, and set `record["edit_feedback"]` at search start. In `search`, compute feedback immediately before `prompt_for`; the first search round naturally receives an empty history.

- [ ] **Step 4: Preserve matched random behavior**

Ensure feedback rendering makes no RNG calls and does not affect parent selection, batch size, proposal cap, generation temperature, or rollout order. The conditions may generate different completions because their prompt tokens differ; everything outside that intended difference must remain matched.

- [ ] **Step 5: Run the focused tests**

Run: `python3 -m pytest tests/test_program_search.py tests/test_behavior_training.py -q`

Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add telepathy/finetune/rl.yaml telepathy/finetune/rl.py telepathy/finetune/program_search.py tests/test_program_search.py tests/test_behavior_training.py
git commit -m "feat: configure edit-history feedback condition"
```

### Task 4: Establish the One-Problem Baseline and Diagnose Missing Context

**Files:**
- Create: `telepathy/eval/program_search_report.py`
- Create: `tests/test_program_search_report.py`
- Modify: `telepathy/eval/__init__.py`

**Interfaces:**
- Consumes: one or more episode trace JSON objects in either the historical schema (`trials` plus flat `rejected_diffs`) or the new proposal-ledger schema.
- Produces: `episode_metrics(record: dict) -> dict` and a CLI table with `proposals`, `unique_compilable`, `duplicate`, `invalid`, `rollout_error`, `lean_checks`, `verified_proofs`, `distinct_verified_proofs`, `theorem_solved`, and `mean_reward`.
- Produces: `diagnose(record: dict) -> list[dict]`, grouping failures into `diff_format`, `repeated_program`, `no_output_change`, `rollout_error`, `lean_rejection`, and `verified` with representative edit/program/outcome evidence.

- [ ] **Step 1: Write failing metric tests for old and new traces**

Use small JSON fixtures to assert that historical traces remain analyzable, the new schema counts all proposal outcomes, duplicate programs do not count as Lean checks, verified proof text is deduplicated, and mean reward uses only scored trials.

- [ ] **Step 2: Run the report tests and verify failure**

Run: `python3 -m pytest tests/test_program_search_report.py -q`

Expected: FAIL because the report module does not exist.

- [ ] **Step 3: Implement read-only metrics and diagnostic grouping**

Keep the evaluator independent of MLX and Lean. For the historical schema, derive invalid/duplicate counts from `rejected_diffs` and scored outcomes from `rounds[*].trials`; mark fields that cannot be reconstructed (such as the canonical program for an old rejected diff) as unavailable rather than guessing.

- [ ] **Step 4: Add a CLI for a single theorem before comparison**

Support:

```bash
python3 -m telepathy.eval.program_search_report runs/steering-program-diff-cloud/0001-*.json
```

Print the aggregate counts first. For new traces, then print the chronological edit history with the selected parent, generated diff, resulting canonical program when available, and exact outcome. For historical traces, print scored trials chronologically and rejected diffs as a separate ordered list, clearly labeling that their parent association and interleaving are unavailable. Use `0002-lean_workbook_plus_28319.json` as the first baseline inspection: its 17 duplicates in 18 proposals test whether history needs only tried programs/outcomes or also a later, separately tested context field.

- [ ] **Step 5: Pin the decision rule**

Document in the module help text: only add another prompt field after the history-only experiment if failures concentrate in a category that the omitted field directly explains. Examples: add validation syntax help only if invalid diffs dominate; add fuller Lean diagnostics only if truncation hides the distinguishing error; do not add general instructions merely because solve rate is low.

- [ ] **Step 6: Run evaluator tests**

Run: `python3 -m pytest tests/test_program_search_report.py -q`

Expected: PASS.

- [ ] **Step 7: Commit**

```bash
git add telepathy/eval/program_search_report.py telepathy/eval/__init__.py tests/test_program_search_report.py
git commit -m "feat: report qwen program edit behavior"
```

### Task 5: Compare Matched Control and Feedback Runs

**Files:**
- Modify: `telepathy/eval/program_search_report.py`
- Modify: `tests/test_program_search_report.py`
- Modify: `docs/funsearch-handoff.md`

**Interfaces:**
- Consumes: `compare_runs(control_dir: Path, feedback_dir: Path) -> dict` where both manifests have the same model/prover/data/split/reward settings and differ only in `edit_feedback` and output path.
- Produces: per-condition totals and feedback-minus-control deltas for the primary and secondary metrics.

- [ ] **Step 1: Write failing matched-run comparison tests**

Assert that comparison refuses mismatched prover digests, theorem panels, seeds, temperatures, proposal budgets, proof-token limits, or starting-writer digests. Assert exact deltas for unique-compilable rate, duplicate rate, invalid rate, Lean checks, distinct verified proofs, theorems solved, verification cost per distinct verified proof, and mean reward.

- [ ] **Step 2: Run the comparison tests and verify failure**

Run: `python3 -m pytest tests/test_program_search_report.py -q`

Expected: FAIL because matched-run comparison is not implemented.

- [ ] **Step 3: Implement manifest validation and comparison**

Treat `distinct_verified_proofs`, `theorems_solved`, and `unique_compilable / proposals` as primary. Report `duplicate / proposals`, `invalid / proposals`, and Lean checks as efficiency measures. Report mean reward separately and label it secondary. When there are no verified proofs, report verification cost as undefined instead of dividing by zero.

- [ ] **Step 4: Add the two-condition CLI**

Support:

```bash
python3 -m telepathy.eval.program_search_report \
  --control runs/steering-funsearch-control \
  --feedback runs/steering-funsearch-feedback
```

Print overall results and a theorem-by-theorem table so a gain on one repeated theorem cannot masquerade as broad improvement.

- [ ] **Step 5: Update the launch documentation**

Add exact commands to `docs/funsearch-handoff.md` using separate directories and explicit overrides:

```bash
telepathy/run.sh steering --set out=runs/steering-funsearch-control --set edit_feedback=control
telepathy/run.sh steering --set out=runs/steering-funsearch-feedback --set edit_feedback=history
```

Keep the existing checkpoint, panel, and baseline-source settings. State that the first run is a matched replay on the duplicate-heavy panel, not a held-out or prover-training experiment.

- [ ] **Step 6: Run evaluator and documentation-adjacent tests**

Run: `python3 -m pytest tests/test_program_search_report.py tests/test_run_dashboard.py -q`

Expected: PASS.

- [ ] **Step 7: Commit**

```bash
git add telepathy/eval/program_search_report.py tests/test_program_search_report.py docs/funsearch-handoff.md
git commit -m "feat: compare matched funsearch feedback runs"
```

### Task 6: Verify the Full Change Before a GPU Run

**Files:**
- Verify only; no planned source changes.

**Interfaces:**
- Consumes: all prior task outputs.
- Produces: a clean CPU test run plus a recorded one-problem control/feedback smoke result on the target GPU environment.

- [ ] **Step 1: Run the complete CPU suite**

Run: `python3 -m pytest -q`

Expected: PASS, with only environment-dependent skips.

- [ ] **Step 2: Inspect the control prompt regression directly**

Run the focused prompt/search tests with verbose names:

```bash
python3 -m pytest tests/test_program_search.py -q -k "control or prompt or ledger or feedback"
```

Expected: PASS and explicit coverage that control prompt IDs are unchanged.

- [ ] **Step 3: Run one duplicate-heavy theorem in each condition on the target GPU**

Use checkpoint 12, the same theorem, seed, temperature, proposal budget, frozen prover, and saved unsteered attempt. Confirm one real Qwen backward step succeeds in each output directory and Lean accepts a known valid proof while rejecting a known invalid proof.

- [ ] **Step 4: Review the one-problem chronological histories**

Run the single-trace report for both conditions. Check whether feedback Qwen avoids exact tried programs, whether it produces new invalid-diff modes, and whether the decisive Lean diagnostic is visible. If the evidence says a required detail is missing, stop and specify that detail as a new isolated condition; do not silently expand the history prompt before the matched run.

- [ ] **Step 5: Run the matched panel and compare**

Run control and feedback from the same starting adapter, then execute the comparison CLI. Accept the history prompt as useful only if it improves unique-compilable programs per proposal without worsening invalid-diff rate enough to erase the saved Lean checks, and evaluate proof quality using distinct verified proofs/theorems solved rather than reward alone.

- [ ] **Step 6: Commit any resulting documentation-only observations**

```bash
git add docs/funsearch-handoff.md
git commit -m "docs: record edit-history experiment results"
```
