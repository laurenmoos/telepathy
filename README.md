# Telepathy

Telepathy evolves Python programs that steer a frozen Qwen model while it writes
Lean proofs. A second frozen Qwen role mutates a tested program or merges two
tested programs. The prover runs the resulting program, Lean checks the proof,
and selection keeps the strongest program and useful alternatives.

## Run locally

Set `TELEPATHY_LEAN_ROOT` to your Lean checkout with Mathlib and
`TELEPATHY_PYTHON` to your Python environment if needed. The default model is
the cached Qwen3-8B 4-bit model. Use `--prover-adapter` and `--writer-adapter`
to load optional frozen adapters.

```sh
telepathy/run.sh steering --statement-file examples/steering/workbook_49349.lean --out runs/evolution
python3 -m telepathy.eval.evolution_dashboard runs/evolution/evolution.json
```

A statement file contains one theorem ending in `:= by`. Pass
`--statement-file` multiple times to search several theorems. Generation zero
tests single writes. Later generations batch mutations and crossovers of cached
programs. Repeat the command with a larger `--generations` value to continue
from the cache. Added generations use the same model, feature table, and
scoring settings. The runner saves the dashboard trace after each generation.

Separate output directories share `runs/theorem-cache` by default. A matching
theorem and evaluator reuse the exact feature table, unsteered proof, and
evaluated programs. Generation zero then shows the imported population, and
later generations continue from it. Point multiple launches at the same
`--cache-dir` to keep using the shared cache. Reopening a completed run with
its original settings also imports its feature table and programs.

With several theorem files, one GPU worker batches model calls while Lean
checks completed batches on CPU workers. Use `--verify-workers 0` for serial
checking. `--record-tokens` records token IDs for comparing the two schedules.
For the original unquantized Qwen3-8B weights, pass `--model Qwen/Qwen3-8B`
and `--require-bf16`.
The CUDA deployment used `mlx[cuda12]==0.32.5` and `mlx-lm==0.32.2` with
NumPy and PyYAML.

The dashboard shows fitness, new prover runs, cache hits, and the source and
Lean feedback for each proposal and its parents. Use
`python3 -m telepathy.eval.evolution_dashboard --demo --port 0` for an
illustrative trace. For details, see the [search and trace guide](docs/funsearch-handoff.md).

## Steering programs

`read(name)` returns standardized activation values for the current tokens.
`write(name, amount)` adds a scalar or per-token value along that direction at
its layer. The feature table comes from the theorem’s prompt and the frozen
prover’s unsteered attempt. It is saved with the run and reused across
generations so cached program sources keep their meaning.
