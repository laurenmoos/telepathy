# Evolving steering programs

Run `telepathy/run.sh steering --help` for budgets and model settings. The first
visit to a theorem extracts its feature table in one Qwen prompt pass, runs an
unsteered proof, and tests single writes from the table. The default extractor
uses Lean source spans for the feature labels. Evaluated programs are keyed by their canonical
source within that theorem's cache. A subsequent generation starts from the
highest-fitness survivor. It samples a second survivor with preference for
higher-ranked candidates, then asks the writer for mutations
of the starter and explicit merges of the two parents. When their active write
targets are disjoint, a merge must retain a write target from each parent.
Only valid, uncached children run through the prover. The writer receives
each parent's source, proof and Lean feedback. Mutations return a patch;
crossovers return the complete merged program.

The GA reserves up to `crossover.conditional_crossovers` crossover slots for
compiled children. A gate reads a feature at or before both parents’ write
layers. The gate selects which parent’s writes apply at each token:

```python
gate = [value > 0 for value in read("context")]
write("parent_a_feature", [1.0 if flag else 0 for flag in gate])
write("parent_b_feature", [0 if flag else 1.0 for flag in gate])
```

The runner tries different gate features, thresholds, and polarities. The
other crossover slots are filled by the writer.

A Lean-verified program receives 1 fitness point. Rejected proofs receive
zero verification points. Up to 0.10 is deducted for inactive write sites.
A newly tested program that leaves a parent's proof unchanged loses 0.05 per
changed write by default, with a minimum penalty of 0.05. Initial instruction
trials are compared with the unsteered proof. Execution failures are excluded from selection.
While a theorem is unsolved, a program with active writes earns up to
`fitness_scoring.novelty_weight` points, 0.25 by default, for cosine distance
from the closest reference proof (the baseline or a parent's proof). Once
a generation starts with a verified proof already known, a program with
active writes earns `fitness_scoring.reasoning_diversity_weight` (1 point by
default) for the first verified proof with a new tactic-and-lemma signature.
The signature is derived from proof text and ignores wrapper tactics and
ordering. Two scripts for the same mathematical idea can still have different
signatures. Verified proofs rank ahead of rejected proofs. The number of
executed write sites breaks ties.
Robustness is off by default. When enabled, a verified program earns another
0.25 if its writes stay active and its proof passes at 0.8× and 1.2× strength.

`evolution.json` is a complete version 1 snapshot. Each theorem stores a
baseline, a feature-table path, the evaluated `individuals` cache keyed by
program ID, and the `generations` list. A generation records its starter,
proposals and survivors. Proposals record their operator, parent IDs, applied
program and proof diffs, child ID when applicable, and status. The dashboard
averages each theorem’s best survivor fitness per generation. The
[demo trace](../telepathy/eval/evolution_demo.json) shows the JSON structure.

On resume, the runner checks the model, frozen adapters, theorem statements,
and scoring and sampling settings against the saved manifest. Use a fresh
output directory to change them. Only one writer can update a run at a time.

Separate runs share the cache in `--cache-dir` (`runs/theorem-cache` by
default). The exact theorem text, resolved prover checkpoint, prover adapter,
proof budget, feature discovery, computation backend, and Lean settings scope
each entry. Writer and population settings can vary between runs. A hit
restores the stored feature table, baseline and evaluated programs, then
ranks those programs for the new population. A completed older run can
populate the cache by reopening it with its original settings. If two older
runs independently produced different feature tables for the same theorem,
each keeps using its own table when resumed.

The default span feature tables are also cached independently of evaluations.
Changing the proof-token budget can rerun the baseline and candidate proofs
with the same feature table.
