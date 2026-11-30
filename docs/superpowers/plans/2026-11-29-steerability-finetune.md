# Steerability Fine-Tune Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the model respond to writes more strongly and more reliably: a write along a read instruction should change the approach more often, and the proof should still pass.

**Architecture:** Contrastive training through the hook. From the program collection (plan `2026-11-29-program-finetune.md`), each good program gives a pair: with the program on, the new passing proof; with it off, the plain passing proof. The program's writes are recorded once as fixed vectors (layer, position, delta), so the training forward pass adds them without the threaded runtime, and gradients flow. Loss = the reply's NLL with the writes on + the plain reply's NLL with them off. LoRA goes only in layers after the program's last write layer, so the states the read instructions see at their layers do not change, and the cache stays valid.

**Tech Stack:** MLX (`mlx.nn`, `mlx.optimizers`), `mlx_lm.tuner.linear_to_lora_layers`, a custom training loop.

**Spec:** this conversation (2026-11-29): "making the model more steerable on the instruction set". The user did not define "more steerable". **The definition here is my call:** (1) the fraction of writes that change the proof's tactic set, (2) the pass rate under writes, (3) `|e|^2`, the effect size from `eval/control.py`.

## Global Constraints

- It starts after the program collection (program plan, Task 2) exists.
- LoRA layers are strictly after the highest write layer in the training pairs. With writes at layer 12, that is layers 13 to 35.
- The cache from `runs/ft_prog/collect` is used without change.

## Review Focus

- Writes at several layers in one program: LoRA starts after the highest of them.
- A pair whose plain proof failed: it trains only the "on" side.
- Memory: one pair is about 1,500 tokens with grad checkpointing, at batch 1.
- Catastrophic change: the plain pass rate on held-out statements must not fall (eval Step 2).

---

### Task 1: Record a program's writes

**Files:**
- Modify: `telepathy/programs/runtime.py` (`Program.deltas`: the list of `(layer, pos, vector)` that `__call__` added)
- Create: `telepathy/finetune/fixed_writes.py` (`FixedWrites(deltas)`: a hook that adds them)
- Test: `tests/test_fixed_writes.py`

- [ ] **Step 1: Write the failing test.** On the model, the logits after a prefill with `Program(code)` equal the logits after a prefill with `FixedWrites(program.deltas)`, to 1e-3.
- [ ] **Step 2: Implement. Step 3: Pass. Step 4: Commit.**

### Task 2: Contrastive training loop

**Files:**
- Create: `telepathy/finetune/steer.py`; add `finetune-steer` to `run.sh`
- Test: `tests/test_steer.py`

**Interfaces:**
- Produces: `pairs(results: dict) -> list[dict(prompt_ids, on_ids, off_ids, deltas)]`, `loss(model, pair) -> mx.array`, and `runs/ft_steer/adapters/adapters.safetensors`.

- [ ] **Step 1: Write the failing test.** On a 2-layer toy model, `loss` has nonzero gradients only in the LoRA layers after the write layer.
- [ ] **Step 2: Implement.** Adam, lr 5e-6, 2 epochs, LoRA rank 8, starting from the program adapter.
- [ ] **Step 3: Pass. Step 4: Train. Step 5: Commit.**

### Task 3: Steerability eval

**Files:**
- Create: `telepathy/eval/steer_eval.py`

- [ ] **Step 1:** For 20 held-out statements and the 6 top cached instructions, write +2 and -2 at `last`, attempt, and record the three measures from the spec line above.
- [ ] **Step 2:** Run it on the program adapter and the steer adapter. Also run the plain pass rate on the same statements. The adapter succeeds if measures (1) and (3) rise, and the pass rates under writes and plain do not fall.
