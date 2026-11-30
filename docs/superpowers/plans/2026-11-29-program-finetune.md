# Program-Writing Fine-Tune Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Train the model to write programs that lead to a new approach that still passes Lean, more often than it does now.

**Architecture:** Rejection sampling. The programs mode of `telepathy/eval/k_proofs.py` runs on Lean Workbook statements that are not in the Lean training data. Each program whose proof passed and was a new approach becomes one training record: the writer chat up to that program, and the program as the reply. Training continues the Lean adapter (plan `2026-11-29-lean-finetune.md`) on a mix of these records and Lean records, so the Lean skill is not lost.

**Tech Stack:** as the Lean plan; `mlx_lm lora` with chat-format data and `mask_prompt`.

**Spec:** this conversation (2026-11-29): "fine tune to get better at writing sparkly programs"; "create programs that diversify but ground thinking".

## Global Constraints

- It starts after the Lean adapter exists. Every run here uses `--set adapter=runs/ft_lean/adapters` (then the new adapter).
- The read-instruction cache is frozen after the collection run (`runs/ft_prog/collect/cache.*`). Training and eval use that cache, because programs name its instructions.
- A good program: it runs, its proof passes, and its tactic set differs from the plain proof and from earlier programs on that statement.
- Eval statements are held out from both collection and Lean training.

## Review Focus

- A statement where the plain proof fails: a passing program proof counts as new (as in `k_proofs.programs`).
- A program that passes but makes no write after the trace: it is not a good program (`runs` already requires a write).
- A cache name in a record that the frozen cache no longer has: the record is dropped.
- Training data drowned by Lean records: the mix is fixed at 1 program record to 2 Lean records.

---

### Task 1: Problem sources and a frozen cache in k_proofs

**Files:**
- Modify: `telepathy/eval/k_proofs.py` (`kproofs.source: minif2f | workbook`, `kproofs.offset`, and `kproofs.freeze: false`), `telepathy/config.yaml`
- Test: `tests/test_k_proofs.py`

**Interfaces:**
- Produces: `problems_for(cfg) -> dict[str, str]`. For `workbook`, it gives statements from `runs/ft_lean/verified.jsonl` that are not in the Lean train split, shortest first, from `offset`. With `freeze: true`, `Cache.match` is not called and the cache is not saved.

- [ ] **Step 1: Write the failing tests.** `problems_for` with `source=workbook` returns no statement in `runs/ft_lean/data/train.jsonl`. With `freeze=true`, the cache files are unchanged after a run on one problem (mock `Live`).
- [ ] **Step 2: Implement. Step 3: Pass. Step 4: Commit.**

### Task 2: Collect programs

- [ ] **Step 1: Run** `telepathy/run.sh k-proofs --set kproofs.source=workbook --set kproofs.problems=150 --set kproofs.stride=1 --set kproofs.k=3 --set "kproofs.modes=[samples, programs]" --set adapter=runs/ft_lean/adapters --out runs/ft_prog/collect`. That is about 15 hours, so run it in the background and resume after an interruption.
- [ ] **Step 2: Check the yield.** Count the good programs. Below 60, raise `write.temperature` to 0.9 and collect 100 more statements.

### Task 3: Build records and train

**Files:**
- Create: `telepathy/finetune/program_data.py`; `telepathy/finetune/lora_prog.yaml`; add `program-data` and `finetune-prog` to `run.sh`
- Test: `tests/test_program_data.py`

**Interfaces:**
- Consumes: `results.json` from Task 2 (`programs.messages`, `programs.proofs[*].new`).
- Produces: `good_records(result: dict) -> list[dict]` (chat format: `{"messages": [...]}` ending with the program as the assistant turn), and `runs/ft_prog/data/{train,valid}.jsonl`.

- [ ] **Step 1: Write the failing test.** For a result with programs `[new, failed, new]`, `good_records` returns 2 records. The first ends at the first assistant turn, and the second ends at the third program's turn, with the history before it.
- [ ] **Step 2: Implement.** Mix 1:2 with Lean records. Config: as `lora_lean.yaml`, plus `resume_adapter_file: runs/ft_lean/adapters/adapters.safetensors`, `iters: 400`, `adapter_path: runs/ft_prog/adapters`.
- [ ] **Step 3: Pass. Step 4: Train. Step 5: Commit.**

### Task 4: Eval

- [ ] **Step 1:** Run the programs mode on 30 held-out workbook statements (`kproofs.offset` past the collection) with the frozen cache, once with the Lean adapter and once with the program adapter.
- [ ] **Step 2:** Compare the fraction of programs that are good, and the distinct passing approaches per statement against the samples mode. The adapter succeeds if the good fraction rises and the samples baseline is beaten.
