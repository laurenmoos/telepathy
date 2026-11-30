# Lean Fine-Tune Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A LoRA adapter for Qwen3-8B-4bit that cuts the errors that waste attempts (unknown names, Lean 3 syntax, malformed blocks) on miniF2F, with no miniF2F proof in its training data.

**Architecture:** Lean Workbook (internlm/Lean-Workbook, `data/lean_workbook/lean_workbook.json`, 12,823 statements with proofs, about 17 proofs each) gives candidate proofs. Our own Lean (v4.24.0, Mathlib v4.24.0) checks them in batches, and only proofs that pass become training data. Each statement keeps up to 4 passing proofs with different tactic sets, so the data also teaches several approaches per statement. `mlx_lm lora` trains the adapter. `Live` loads it through a new `adapter` setting.

**Tech Stack:** Python 3, MLX, mlx_lm 0.32.2 (`python -m mlx_lm lora`), Lean 4 through `lake env lean` in `lean/miniF2F`, pytest.

**Spec:** this conversation (2026-11-29): "fine tune on lean (to get rid of boring errors like misspelled tactics)".

## Global Constraints

- No statement that appears in miniF2F Valid or Test (after whitespace normalization) goes into training data.
- Training prompts are the exact `TASK_PROMPT` the attempt uses (`telepathy/tasks/lean/task.py`), so the adapter learns the format the loop asks for.
- Every training proof passed our Lean check. No unverified proof is trained on.
- The machine has 24 GB of memory and 8 cores: batch size 1 to 2, max sequence 1024 tokens, at most 6 Lean processes at once.
- `data/` is git-ignored; runs go in `runs/`.

## Review Focus

- A batch file where one theorem times out or crashes Lean: the other theorems in the batch must still get their own verdicts.
- A proof with `sorry` or that only produces warnings: `sorry` fails, warnings pass (same rule as `judge.check`).
- A workbook statement whose name or text collides with a miniF2F statement: it is dropped.
- A proof line that starts with `by` or has tab indentation: it is indented the same way `judge.check` indents it.
- The adapter path missing on load: `Live` fails with a clear error, not a silent base-model run.

---

### Task 1: Batch Lean checker

**Files:**
- Create: `telepathy/finetune/__init__.py`, `telepathy/finetune/verify.py`
- Test: `tests/test_verify.py`

**Interfaces:**
- Produces: `check_many(items: list[tuple[str, str, str]], timeout: int = 600) -> dict[str, tuple[bool, str]]`. Each item is `(key, statement, proof)`, where `statement` ends with `:= by` (the workbook's `:= by sorry` with `sorry` stripped). The return maps key to `(passed, Lean's messages for that theorem)`.

- [ ] **Step 1: Write the failing tests**

```python
def test_batch_verdicts_are_per_theorem():
    s = "theorem t1 : 71 % 3 = 2 := by"
    got = check_many([("good", s, "norm_num"), ("typo", s, "norm_nm"), ("sorry", s, "sorry")])
    assert got["good"][0] is True
    assert got["typo"][0] is False and "norm_nm" in got["typo"][1]
    assert got["sorry"][0] is False

def test_same_theorem_name_twice_is_fine():
    s = "theorem t1 : 1 + 1 = 2 := by"
    got = check_many([("a", s, "rfl"), ("b", s, "norm_num")])
    assert got["a"][0] and got["b"][0]
```

- [ ] **Step 2: Run them and see them fail** — `.venv/bin/python -m pytest tests/test_verify.py -v`: FAIL, no module `telepathy.finetune.verify`.
- [ ] **Step 3: Implement `check_many`.** One file per call: the miniF2F header (`import Mathlib`, `set_option maxHeartbeats 400000`, `open BigOperators Real Nat Topology Rat`), then each theorem renamed to `t_<index>` and wrapped in its own `section`/`end` block. Map each message to a theorem by line range. If the whole file times out, split the batch in half and recurse, down to single theorems.
- [ ] **Step 4: Run the tests and see them pass.**
- [ ] **Step 5: Commit** — `git add telepathy/finetune tests/test_verify.py && git commit -m "Batch Lean checker for training data"`

### Task 2: Training data from Lean Workbook

**Files:**
- Create: `telepathy/finetune/lean_data.py`
- Test: `tests/test_lean_data.py`

**Interfaces:**
- Consumes: `check_many` (Task 1); `signature` from `telepathy/eval/k_proofs.py`; `TASK_PROMPT` and `prompt` from `telepathy/tasks/lean/task.py`.
- Produces: `candidates(workbook: list[dict], banned: set[str], per: int) -> list[tuple[str, str, str]]`, `record(tokenizer, statement: str, proof: str) -> dict` with keys `prompt` and `completion`, and the CLI `telepathy/run.sh lean-data --set ...` that writes `runs/ft_lean/data/{train,valid}.jsonl`.

- [ ] **Step 1: Write the failing tests**

```python
def test_banned_statements_are_dropped():
    wb = [{"formal_statement": "theorem x : 71 % 3 = 2  :=  by sorry", "proof": ["norm_num"]}]
    assert candidates(wb, banned={norm("71 % 3 = 2")}, per=4) == []

def test_candidates_differ_in_tactics():
    wb = [{"formal_statement": "theorem x : 1 + 1 = 2  :=  by sorry",
           "proof": ["norm_num", "norm_num [add_comm]", "rfl", "simp"]}]
    got = [p for _, _, p in candidates(wb, banned=set(), per=4)]
    assert got == ["norm_num", "rfl", "simp"]      # norm_num [add_comm] has norm_num's tactic set

def test_record_format(tok):
    r = record(tok, "theorem x : 1 + 1 = 2 := by", "norm_num")
    assert r["prompt"].endswith("<think>\n\n</think>\n\n")
    assert "Complete this Lean 4 proof" in r["prompt"]
    assert r["completion"] == "```lean\nnorm_num\n```<|im_end|>"
```

`norm(text)` is the statement body after the theorem name's colon, with whitespace collapsed. The `tok` fixture loads only the tokenizer (`transformers.AutoTokenizer` from the local MLX model path).

- [ ] **Step 2: Run them and see them fail.**
- [ ] **Step 3: Implement.** `candidates` keeps, per statement, the first `per` proofs with distinct tactic sets. The CLI takes `ftlean.statements` (default 3000, the shortest by statement length first) and `ftlean.per` (default 4). It checks with 6 parallel `check_many` calls of 50 items, and keeps a verified cache at `runs/ft_lean/verified.jsonl`, so a rerun goes on from there. Then it writes 95% train and 5% valid, split by statement. The `banned` set holds `norm` of every miniF2F Valid and Test statement.
- [ ] **Step 4: Run the tests and see them pass.**
- [ ] **Step 5: Build the data.** `telepathy/run.sh lean-data` → log the pass rate of workbook proofs under our Mathlib, and the counts of train and valid records.
- [ ] **Step 6: Commit.**

### Task 3: Train the adapter and load it

**Files:**
- Create: `telepathy/finetune/lora_lean.yaml`
- Modify: `telepathy/model/live.py` (`Live.__init__(self, path, adapter=None)`), `telepathy/setup/settings.py` (`load_live` passes `cfg.get("adapter")`), `telepathy/config.yaml` (`adapter: null`), `telepathy/run.sh` (`finetune-lean` runs `$PY -m mlx_lm lora --config telepathy/finetune/lora_lean.yaml`)
- Test: `tests/test_live_adapter.py`

**Interfaces:**
- Produces: `runs/ft_lean/adapters/adapters.safetensors`; `--set adapter=runs/ft_lean/adapters` on every command.

- [ ] **Step 1: Write the failing test.** `Live(path, adapter="runs/does_not_exist")` raises `FileNotFoundError` naming the path.
- [ ] **Step 2: Implement.** `mlx_lm.load(path, adapter_path=adapter)`. The LoRA config: `fine_tune_type: lora`, `num_layers: 16`, `batch_size: 2`, `iters: 1500`, `learning_rate: 1e-5`, `max_seq_length: 1024`, `mask_prompt: true`, `grad_checkpoint: true`, `steps_per_eval: 100`, `save_every: 250`, `data: runs/ft_lean/data`, `adapter_path: runs/ft_lean/adapters`.
- [ ] **Step 3: Train** — `telepathy/run.sh finetune-lean`. Check that the valid loss falls.
- [ ] **Step 4: Commit** the code and config (not the adapter).

### Task 4: Error eval before and after

**Files:**
- Create: `telepathy/eval/lean_errors.py`; add `lean-errors` to `run.sh`
- Test: `tests/test_lean_errors.py`

**Interfaces:**
- Produces: `kind(msg: str) -> str`, one of `passed`, `unknown name`, `syntax`, `no block`, `timeout`, `other` (wrong math: Lean understood the proof, and the proof failed).

- [ ] **Step 1: Write the failing test.** `kind("error(lean.unknownIdentifier): Unknown constant `Foo`") == "unknown name"`; `kind("unexpected token 'by'; expected '{' or tactic") == "syntax"`; `kind("linarith failed to find a contradiction") == "other"`.
- [ ] **Step 2: Implement** the classifier and a CLI. It runs `task.attempt` on a fixed sample of 40 miniF2F **Test** statements (seed 2), then counts kinds over every round's message and the pass rate.
- [ ] **Step 3: Run the base model and the adapter** (`--set adapter=runs/ft_lean/adapters`). The adapter succeeds if the count of `unknown name` + `syntax` + `no block` falls and the pass rate does not fall.
- [ ] **Step 4: Commit.**
