# Telepathy

Telepathy uses FunSearch-style program search to steer Qwen3-8B while it writes
Lean proofs. A Qwen writer proposes Python diffs against parent programs. Each
program reads and writes activations in a frozen Qwen prover. Lean checks the
resulting proof, and the writer learns from the reward assigned to its diff.

The active experiment is the [cloud program-diff run and feedback handoff](docs/funsearch-handoff.md).
The next comparison will test whether showing the writer prior attempts and their
Lean results improves the search.

## Run locally

Use the cached Qwen3-8B 4-bit model, the saved writer and prover adapters, the
Lean Workbook, and a Lean 4.24 checkout with Mathlib. The handoff lists the
artifact paths. Set `TELEPATHY_LEAN_ROOT` for a separate Lean checkout and
`TELEPATHY_PYTHON` for the Python environment if needed.

```sh
telepathy/run.sh steering --help
telepathy/run.sh steering
python3 -m telepathy.eval.run_dashboard runs/steering-funsearch --port 8765
```

The training command uses [rl.yaml](telepathy/finetune/rl.yaml). It starts a new run
from cloud checkpoint 12 and saves episode traces and writer checkpoints under
`runs/steering-funsearch`. Give each experimental condition its own output directory.
The dashboard also reads the original cloud traces.

The steering runtime accepts restricted Python. `read(name)` returns standardized
activation values for the current tokens. `write(name, amount)` adds a scalar or
per-token value along that direction at its layer. Feature directions are fit
per theorem from the frozen prover's prompt and unsteered attempt. Feature names
in a saved program refer to that episode's saved instruction table.
