# Evolving steering programs with Qwen

Keep a population of cached, evaluated programs for each Lean theorem. The
feature table stays fixed. Seed the cache with single writes. On later
generations, A is the highest-fitness surviving program. B is another tested
survivor that can offer a different instruction or proof route. Give Qwen the
sources and past results of both programs and explicitly ask it to merge them.
Also sample mutations of A. Qwen and the prover stay frozen.

Run distinct uncached children in batches, check each proof with Lean, and
save the outcomes. Fitness uses verification, partial proof progress,
robustness and inactive writes. Use proof routes and active features in
selection to preserve useful alternatives for a later cross. Keep the best
program as the next starter. Among equally fit programs, prefer the one with
more active write sites.

Test the loop on one theorem. Check that the merge prompt includes both cached
outcomes, that duplicate proposals reuse the cache, and that the dashboard
shows both parents and the resulting program. See the
[run and trace guide](../../funsearch-handoff.md) for scoring and launch details.
