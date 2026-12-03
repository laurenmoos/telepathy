# Telepathy: transpiling reasoning

**What alternative should I consider?** Give Qwen a problem and the approach
already tried. It writes a short Python program that steers a frozen copy of
Qwen on its next attempt. The program turns a proposed change in reasoning
into operations on the model's activations.

The hypothesis is that a small model can solve a problem reliably and still
keep taking the same route. Can a program help that model find more genuinely
different valid routes under the same compute budget? Lean is the first
testbed because it can verify each proof. Each attempt also leaves behind an
executable program we can inspect, edit, and try on another theorem.

## The steering language

The steering virtual machine runs restricted Python during the model's
forward passes. Each instruction name, such as `nlinarith@12`, refers to an
activation direction at a particular layer. `read(name)` measures alignment
with that direction for each current token, in standard deviations.
`write(name, amount)` adds to the activations along that direction. The
amount can be a scalar or one value per token. Only writes for the current
layer take effect.

Ordinary Python provides the control flow. For example, a program can read
an earlier-layer signal and use it to decide when to apply a later write:

```python
signal = read("intro@6")
write("simp@24", [2.0 if replying and x > 0 else 0.0
                  for replying, x in zip(in_reply, signal)])
```

This example is a legal program. Whether it helps on any particular proof is
an empirical question.

## Where instructions come from

Start with candidate tactic and lemma names that occur in verified Lean
proofs. Just before a candidate appears, use the frozen prover to compute
which direction at each selected layer would raise the score of the name's
first token. Normalize and average those directions across proof contexts,
keep names that recur across different theorems, and estimate a typical
activation and spread for each direction. The result is the instruction table
the Python programs use.

## Training and evaluation

First fine-tune Qwen on verified Lean proofs, then freeze that prover. A
separate writer learns to propose and combine steering instructions.
Reinforcement learning gives it partial credit for Lean-checked intermediate
progress and rewards complete proofs, requested approaches, and distinct
verified routes. Verified programs can serve as supervised examples.

The benchmark compares the programs with plain sampling at matched budgets.
A stronger comparison asks both systems the same question about alternatives
and shows both the routes already tried. Count verified proof families and
theorems solved, including the cost of writing programs. Tactic and lemma
signatures are a first-pass proxy for distinct approaches.

## Early results

In the first 12 reinforcement-learning updates, 288 programs were tried.
Lean verified 48 attempts across six distinct theorem and starting-proof
setups. We reran those six setups with the same frozen Qwen3-8B prover,
starting text, greedy decoding, and 128-token limit, with steering disabled.

- In three setups, unsteered Qwen wrote the exact same proof, accounting for
  34 of the 48 successful steered attempts.
- In one setup, both proofs passed and the steered proof had a different
  tactic-and-lemma signature.
- In two setups, the unsteered proof failed and the steered proof passed.
  Both used a single write along `ring_nf@24`. In one case, the steered
  proof normalized the algebra with `ring_nf` before calling `nlinarith`.

These cases were selected because steering had already succeeded. The audit
measures what those programs added over one unsteered attempt. Measuring
whether training improves the writer calls for a held-out comparison of the
original and trained writers, and a baseline prompted to try alternatives.

Reproduce the audit from the saved training run with
`telepathy/run.sh baseline-audit --through-step 12 --proof-tokens 128`.

## Run locally

Run the stages from top to bottom with the local Qwen model, Lean Workbook,
and miniF2F with Mathlib available. A worktree can point at shared inputs using
`TELEPATHY_WORKBOOK` and `TELEPATHY_LEAN_ROOT`.

```sh
telepathy/run.sh lean-data
telepathy/run.sh finetune telepathy/finetune/lora_lean.yaml
telepathy/run.sh steering --stage prover
telepathy/run.sh steering --stage warmup
telepathy/run.sh finetune telepathy/finetune/lora_writer.yaml
telepathy/run.sh steering --stage train
telepathy/run.sh steering --stage test
```

Validation uses the same prover and a tuned temperature sampler. The final
test uses separate theorems and loads the checkpoint selected on validation.
Candidate records, evaluation reports, and branch ablations live in
`runs/steering`.

Instruction discovery saves one checkpoint per proof, and writer warm-up saves
one per theorem. Rerun `telepathy/run.sh steering --stage warmup` with the same
prover and output directory to resume.

Run the full sequence with `bash telepathy/finetune/run-gpu.sh`. The MLX
steering job batches three program and proof rollouts per GPU pass and two
writer completions per backward pass by default. Adjust `rollout_batch` and
`gradient_batch` in `telepathy/finetune/rl.yaml` for available GPU memory.
Set `TELEPATHY_PYTHON` if the MLX environment lives outside this checkout.

Run the fixed-budget composition pilot with
`telepathy/run.sh composition-pilot`. It batches an unsteered proof, two
single writes, and their composition for each of eight validation theorems.
It checks each distinct proof text once and saves each theorem under
`runs/composition-pilot` so a rerun can resume.
`telepathy/run.sh composition-followup` reuses those controls to compare
a reply-only second write with a second write gated by the first instruction's
activation. It checkpoints generation and sends new proofs in one Lean batch.

To start a larger reinforcement-learning run from the saved Lean prover
and program writer, train directly and leave the held-out comparison for
an explicit validation run:

```sh
telepathy/run.sh steering --stage train --set prover=runs/ft_lean/step-250 \
  --set group=12 --set rollout_batch=4 --set max_tokens=128 \
  --set train_proof_tokens=128 --set targeted_replay=0 --set defer_eval=true \
  --set 'stage_schedule=[explore, continuation, translate, explore]'
```

The run records credit for changed proof output, complete proofs, matches to
the requested proof, and new verified routes under `runs/steering/reward-metrics`.
An effective edit that produces a new proof output earns 0.05, the same magnitude
as the no-op penalty. Lean verifies the completed proofs for sparse credit.

See the [design](docs/superpowers/specs/2026-12-01-steering-eval-finetune-design.md).
