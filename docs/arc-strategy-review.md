# ARC search review

Working notes for puzzle `0d3d703e`. The generation-18 winner missed the held-out demonstration and produced the same wrong test grid as unsteered Qwen. Work through these checks in order so a change to the objective, population, or steering is easier to attribute.

## 1. Check what the search rewards

Use two signals on the held-out demonstration: how close the generated grid is to the target, and how strongly the model prefers the correct colors. Rank exact matches first and then by the fraction of cells that match. Within the same accuracy tier, use target log-probability gain to reward improvements that are still too small to change the generated grid. Keep the two signals visible separately.

For the first rerun, reuse the existing likelihood score and change only the ranking. Compare at the same seed and proposal budget. Track the first exact solution and keep the original test out of fitness and model selection. A later refinement is to measure the correct color token's margin against the strongest alternative at mismatched cells, conditioning on the correct prefix. That would focus the confidence signal on the color decisions rather than averaging them with grid syntax.

**First check done.** Re-ranking the 38 saved programs picks `p00027` over `p00035`. The former matched 3 of 9 practice cells at +0.298 nats/token. The latter matched 0 of 9 at +0.336. Only three candidates matched any cells, and none solved the practice grid. This checks selection on the existing pool. A fresh run would test what the new ranking does to the descendants it generates.

## 2. Measure diversity of behavior, not just output grids

Probe the same survivors on several reordered rows built from the demonstrated colors. Record each program's inferred input-color → output-color mapping and whether it stays consistent across positions and contexts. Compare the existing survivor selection with one that retains programs covering different mapping behaviors. An extra wrong grid on one input, a copied demonstration, and a genuinely different lookup rule should not count as equivalent evidence of exploration.

## 3. Test whether the activation controls can move a specific mapping

Use the same probes with four controls: unsteered Qwen, the current steering program, a targeted intervention, and a blind stronger-model run on the same demonstrations. For the intervention, try isolating one mapping such as `8 → 9` and check whether it changes that prediction across contexts while leaving other mappings alone. Compare with an explicit lookup fit from the demonstrations. Direct lookup predicts the real test row `[9, 5, 4]`. Adding reversible swaps predicts the held-out practice row `[8, 3, 6]`.

A stronger model solving the probes would establish that the examples are enough for it. A selective change under steering would be evidence of activation control. Neither result on its own establishes the other.

## Paired-edit staged mode

`--arc-staged --arc-zip-edits` extracts a direction before each changed color token by comparing two separate forward passes. The two prompts share the same intermediate grid and answer prefix. One asks to leave the selected cells at their current color, and the other asks for the demonstrated replacement. The constructor starts with programs that apply these directions just before their matching output tokens.

The mode uses only visible pairs for extraction, keeps a single bare JSON grid per reply, and preserves the staged selection and frozen evaluations. It currently supports visible demos with equal input and output dimensions, 1–32 edited cells per demo, and a tokenizer that encodes each ARC color separately.
