# Proof-to-Proof Programs Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Train the model to write a program that turns the proof it would write (A) into a given other valid proof (B) of the same statement.

**Architecture:** Instructions are named by tokens: `nlinarith@12` is the direction at layer 12 that makes the model more ready to say `nlinarith` at the start of the proof (the J-lens vector J_L^T u_t from `instructions/jlens.py`, taken at the last token before the proof). A program writes along these. The score of a program is how much it raises the log-probability of B's target (first tactic, later the first line), in one teacher-forced pass: no generation, no Lean. Training is expert iteration: the model writes k programs per pair, the best ones (and hindsight-relabeled ones) become records, and the model is fine-tuned on them; repeat.

**Tech Stack:** MLX, mlx_lm; `instructions/jlens.py` (read only: it has the user's uncommitted edits), `programs/runtime.py`, `finetune/train.py`.

**Spec:** conversation of 2026-11-30: "the first round of training should be 'learn a program that turns this proof into this other valid proof' - or subproblems - very similar to rl training but target here is learning this odd symbolic map"; "make instructions their tokens - the model still has to learn but easier".

## Global Constraints

- The model is the one fine-tuned on Lean (`adapter=runs/ft_lean/adapters`), thinking off.
- Pairs come from `runs/ft_lean/verified.jsonl` (passing workbook proofs, up to 4 per statement). B's first tactic differs from A's.
- Stage 1 target: B's first tactic (its tokens up to the first space or bracket). Stage 2: B's first line.
- Every number in a prompt or log is in plain words: "raised the log-probability of `nlinarith` by 2.1".

## Review Focus

- A target that is already the model's choice (A and B start the same): the pair is dropped.
- A program that writes nothing: its score is 0, not an error.
- Token instructions whose token splits a tactic (`nlin` + `arith`): the name uses the first token's text; the score uses all of the tactic's tokens.
- Writes far larger than the state (amount 50): the score is reported as it is; the trace notes the size.
- Hindsight records must use the tactic the program actually produced (greedy), never B.

---

### Task 1: Token instructions and the score

**Files:**
- Create: `telepathy/programs/tokens.py`
- Test: `tests/test_tokens.py` (the name format and the score's arithmetic, on a toy logits function)

**Interfaces:**
- `token_table(live, ids, tokens, layers) -> {name: (layer, direction, mean, spread)}`: the same table `Program` takes. `ids` ends with the suffix "<think>\n\n</think>\n\n```lean\n"; the lens is taken at its last token.
- `score(live, ids, target_ids, hook) -> float`: the summed log-probability of `target_ids` after `ids`, with `hook`.
- The gate (a log line, no file): on 5 pairs, a write of +3 at every problem token along `B@L` for each layer L. Report the log-probability gain of B's first tactic per layer. Go on only if some layer gains clearly more than a random direction of the same size.

### Task 2: The writer prompt and one round of collection

**Files:**
- Create: `telepathy/eval/a_to_b.py`; add `a-to-b` to `run.sh`; a section `atob` in `config.yaml`

The prompt shows the statement, proof A, the target (B's first tactic), the token instructions with what each raises, and the API. The model writes k programs in one chat and sees each one's score. Each result row: program, score, the greedy first tactic it produced. Records: the best program per pair if its score is above `atob.min_gain`, and hindsight records (a program whose greedy first tactic is new becomes the answer to "turn A into that tactic").

### Task 3: Train and repeat

Records go through `finetune/train.py` with `lora_prog.yaml` (from the model fine-tuned on Lean), mixed 1:2 with Lean records. Eval on held-out pairs: the mean gain and the fraction of pairs where the greedy first tactic becomes B's. Repeat collection with the trained model while both rise.
