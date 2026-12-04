# Evolving steering programs

Run `telepathy/run.sh steering --help` for budgets and model settings. The first
visit to a theorem extracts its feature table in one Qwen prompt pass, runs an
unsteered proof, and tests single writes from the table. The default extractor
uses Lean source spans for the feature labels. Evaluated programs are keyed by their canonical
source within that theorem's cache. A subsequent generation starts from the
highest-fitness survivor. It samples a second survivor with preference for a
different proof route or active feature set, then asks the writer for mutations
of the starter and explicit merges of the two parents. When their active write
targets are disjoint, a merge must retain a write target from each parent.
Only valid, uncached children run through the prover. The writer receives
each parent's source, proof and Lean feedback. Mutations return a patch;
crossovers return the complete merged program.

A Lean-verified program receives 1 fitness point. A rejected proof can earn
up to 0.20 for lines before the first mapped Lean error. This is a weak progress
signal. Up to 0.10 is deducted for inactive write sites. When enabled, a
verified program whose writes remain active and whose proof still passes at
both 0.8× and 1.2× steering strength earns another 0.25. Execution failures
are recorded and excluded from selection. A newly tested program that leaves
the reference proof unchanged loses 0.05 per changed write by default, with a
minimum penalty of 0.05. Seeds are compared with the unsteered proof. Novelty influences survivor and
partner selection. Program size breaks ties using executed write sites.

`evolution.json` is a complete version 1 snapshot. Each theorem stores a
baseline, a feature-table path, the evaluated `individuals` cache keyed by
program ID, and the `generations` list. A generation records its starter,
proposals and survivors. Proposals record their operator, parent IDs, applied
program and proof diffs, child ID when applicable, and status. The dashboard distinguishes cache hits,
new evaluations, invalid patches and rollout errors. Its rollout count also
includes the baseline and robustness checks. The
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
