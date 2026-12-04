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

Use [evolution.yaml](telepathy/finetune/evolution.yaml) to configure the GA
pipeline. Paths are relative to the repository root when launching with
`telepathy/run.sh`. CLI flags override YAML values. The trace's
`manifest.pipeline` records the effective settings, and the manifest also
records the theorem statements, checkpoint digests, and verifier environment.
The bundled config uses the local Lean LoRA checkpoint at
`runs/ft_lean/step-250` for the prover and base Qwen for the writer. Both
are frozen during evolution. This config writes to `runs/evolution-lean`.
Optional `base_training_run`, `prover_training_run`, and `writer_training_run`
fields under `checkpoints` record provenance.
The `prompts` section controls the prover, the shared writer template, and
the mutation and crossover instructions. Prompt changes require a fresh
output directory. Changing the prover prompt also scopes a new feature and
evaluation cache.

```sh
telepathy/run.sh steering --config telepathy/finetune/evolution.yaml --print-config
telepathy/run.sh steering --config telepathy/finetune/evolution.yaml
```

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

The dashboard shows aggregate fitness by generation across the theorem panel.
The trace records individual proposals and Lean feedback. Use
`python3 -m telepathy.eval.evolution_dashboard --demo --port 0` for an
illustrative trace. For details, see the [search and trace guide](docs/funsearch-handoff.md).

## Steering programs

`read(name)` returns standardized activation values for the current tokens.
`write(name, amount)` adds a scalar or per-token value along that direction at
its layer. By default, Lean identifies goal, binder, and subexpression spans.
The extractor selects up to `max_spans` per theorem and uses that same set at
every configured layer. One frozen Qwen prompt pass captures their activations,
and the extractor contrasts each span with the rest of the statement. The saved labels describe
those source spans. Runs with matching theorem, prover and extraction settings
share the resulting feature table even if their proof token budgets differ.
`instruction_extraction.implementation: theorem_pca` selects the historical
extractor for older run configurations.
