# ARC: reward-driven steering program evolution

## ARC task and goal

An ARC task contains demonstration input/output grid pairs and one or more test inputs. The demonstrations show a transformation that Qwen must infer and apply to the test inputs. The method below evolves a **steering program for each task**. The program adjusts Qwen’s internal activations as it generates grids.

[ARC-AGI-1 task `0d3d703e`](https://raw.githubusercontent.com/fchollet/ARC-AGI/master/data/training/0d3d703e.json) shows a fixed color substitution. It contains four demonstration pairs and one original test pair.

![The four ARC demonstration pairs and the original test pair, rendered as colored grids](0d3d703e.svg)

## Hold out one demonstration

Set aside demonstration 4 and the original test pair. Extraction sees only demonstrations 1–3. Search adds demonstration 4’s input as the query and uses its output as the answer key. The original test pair is reserved for final evaluation.

![Activation extraction, steering search, and final inference on the same ARC task](0d3d703e-prompt-boundaries.svg)

## Extract steering instructions

An **instruction** is a named direction in Qwen’s activation space at a specific layer. The direction comes from a contrast between demonstration grids.

1. Run one forward pass on the retained demonstration pairs. Map each grid to the tokens that overlap it and collect their hidden vectors at the configured layers.
2. At each layer, average the token vectors within each grid, then subtract the input grid’s average from its paired output grid’s average. Use the mean difference across pairs and, where available, individual differences up to the configured limit.
3. Normalize each usable contrast to unit length. Project the visible grid-token activations onto it and store their mean and standard deviation with the direction and layer. The same instruction bank is available throughout the task’s search.

## Generate the unsteered baseline

Give Qwen the retained demonstrations and the held-out demonstration’s input, with dimensions for each visible grid. Record Qwen’s generated answer and the mean log probability it assigns to the correct held-out output.

## Propose and compile steering programs

In its writer role, Qwen receives the task and the available instructions. For the color-substitution task, a candidate could read the pooled contrast at layer 6 and boost the layer-12 contrast where the reading is positive.

```python
signal = read("feature_06_00@6")
write("feature_12_00@12", [0.5 * x if x > 0 else 0.0 for x in signal])
```

The compiler parses this Python-shaped text into a restricted expression tree and an ordered list of writes. It checks instruction names, requires comprehensions to produce one amount per token, and allows a write to read from its own layer or an earlier one. [Compiler and runtime](../../programs/vector.py)

## Run candidate programs

The runtime evaluates compiled expressions as batched tensor operations. A `read` returns the standardized projection of each token’s activation onto an instruction’s direction. A `write` scales a scalar or per-token amount by the target instruction’s projection spread and adds the bounded update to the hidden state. Each candidate steers Qwen on the same query as the baseline.

## Score candidate fitness

With puzzle scope, the YAML defaults to `puzzle_metric: target_logprob_gain`. For task `0d3d703e`, Qwen sees demonstrations 1–3 and demonstration 4’s input. In a separate scoring pass, Qwen starts from the same fixed JSON prefix and scores each token of demonstration 4’s correct output given the preceding correct tokens. The scorer averages over the grid tokens. **Fitness is the steered mean minus the unsteered mean**, in nats per token. A program can earn positive fitness even if it still generates a wrong grid. [Evolution YAML](../../finetune/evolution.yaml) · [Token scoring](../../finetune/rollout.py#L50)

![Two illustrative programs produce the same incorrect grid and receive different fitness scores on demonstration 4](0d3d703e-fitness.svg)

## Select survivors, mutate, and cross over

Exclude candidates with runtime errors. Rank by **log-probability gain**, using generated exact match, cell accuracy, and active write count to break ties in that order. The strongest programs survive and become parents. Mutation changes one read or write instruction, or scales one write. Crossover uses an activation as a gate and applies the two parents’ writes on complementary token positions. The compiler checks each child before it reaches Qwen. [Program operators](../../finetune/program_search.py)

In per-task search, an invalid or duplicate proposal frees a slot for a simple write. The runner tries untargeted instructions first, then unused positive or negative write strengths. The trace records the original proposal and the replacement trial. This uses the same number of proposal slots. Set `tasks.arc.instruction_extraction.try_unused_instructions: false` to disable these trials.

The dashboard and run log count new programs, duplicate proposals, and newly seen valid grids each generation. They warn after three consecutive generations without a new successfully evaluated program or without a new valid grid. The alerts track search growth independently of fitness.

## Evaluate on the original test inputs

Restore the held-out demonstration and give Qwen the original test inputs. Generate with the selected steering program and with unsteered Qwen for comparison. Save both predictions and grade them against the original test outputs by exact match.

## Assess activation coverage and instruction quality

Per-task candidate records in `evolution.json` include the steered and unsteered mean log probabilities and their difference, generated grid accuracy, compiled write count, and active write lines. The `activation_coverage` field reports counts and percentages overall and by write layer.

- **Changed vectors (%)** measures the share of eligible token positions where at least one hidden value changed.
- **Changed values (%)** measures the share of individual hidden values that changed at those positions and layers.

Coverage compares the actual hidden values before and after steering. Canceled writes and updates that round away contribute zero. Coverage measures the reach of the intervention. Grid scores measure whether it helped.

To judge instruction quality, repeat the search across seeds with `--arc-instruction-bank extracted` and `--arc-instruction-bank random`. The control preserves the instruction names and layers, replaces their directions with seeded random unit vectors, and calibrates their reads on the same demonstration activations. Use a fresh output directory for each run and set `evaluation_cache.reuse_evaluations: false` in both configurations. Keep the writer, reward, and budget fixed. Select each program before inspecting the original test outputs, then compare exact matches.

## Configure and run the example

Save the linked task as `arc-example.json`.

```sh
telepathy/run.sh steering --task arc --arc-scope puzzle \
  --problem-file arc-example.json --out runs/arc-example
```

The run directory contains the evolution trace and final predictions.

To compare Metal and CUDA, replay the same trace and its saved instruction bank on the other device. Replay preserves candidate source, order, and batch size, and compares generated grids, recorded tokens, and target likelihood. The original search trace stays available as the reference.

```sh
python -m telepathy.eval.arc_parity runs/arc-example/evolution.json arc-example.json \
  --through 2 --out runs/arc-example/parity.json
```
