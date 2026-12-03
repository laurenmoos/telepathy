# Qwen Editor and Search Feedback Implementation Plan

> **For agentic workers:** Execute this plan with superpowers:executing-plans. Use the checkboxes to track verification.

**Goal:** Measure and train requested steering edits independently, then compare search with and without prior results on one theorem.

**Architecture:** Reuse the SEARCH/REPLACE parser and the existing LoRA learner. Record search proposals in order and build a compact prompt from distinct evaluated programs. Replay saved theorem inputs with a fixed writer and prover.

**Tech stack:** Python, pytest, MLX, Lean.

**Spec:** [Initial design](2026-12-03-qwen-edit-history-funsearch.md).

## Global constraints

Reuse the existing diff format, searchable archive, rollout and reward. Start the benchmark from checkpoint 12 and train on independently generated edit examples. Keep the evaluation split separate from training. Replay the same saved theorem, feature table, starter and unsteered proof in both conditions. Seed both search and sampling. Store experiment output under a new directory.

## Review focus

Check exact requested edits, unrelated changes, invalid patches, repeated proposals including failed rollouts, and whether the first feedback round has the same prompt as control. Keep verified proof counts separate from proof-change reward.

## Tasks

- [x] **1. Build the editor benchmark and training entry point.** In `telepathy/finetune/edit_editor.py`, implement `edit_cases(split)`, `grade_edit(case, patch)` and a CLI accepting a starting adapter and optional training steps. Generate replacement, insertion, deletion and linked read/write edits with different programs in train and test. Vary each edit type on the same parent so the request must specify the target or value. Apply the patch with the existing parser and compare its result to the exact canonical target. Retain per-case replies and evaluate the same test split before and after LoRA updates. In `tests/test_edit_editor.py`, verify the split, target patches, request variations and grading.
- [x] **2. Add search history and proposal traces.** In `telepathy/finetune/program_search.py`, implement `render_feedback(tried, parent)`, retaining at most four distinct previously executed programs within 2400 characters, with proof and outcome. Store an ordered `proposals` list on each round with status, patch and canonical program when available. Keep the legacy trace fields. Deduplicate across prior rounds independently from which programs can become parents. In `tests/test_program_search.py`, exercise both search modes and confirm rejected proposals never trigger a rollout.
- [x] **3. Add a frozen replay command.** In `telepathy/eval/replay_search.py`, load the saved trace, table and run settings and run both conditions with the same writer, prover and seed. Write separate traces and counts of proposals, invalid edits, duplicates, distinct compiled programs and distinct verified proofs. Report metrics over each full trace and the common proposal count. Test metric deduplication and equal-count comparison.
- [x] **4. Verify and document.** The 13 focused tests and 64 repository tests passed with local GPU and Lean access. The editor and paired replay ran sequentially on the local GPU. Reproduction commands and measured results are in [the experiment handoff](../../funsearch-handoff.md).
