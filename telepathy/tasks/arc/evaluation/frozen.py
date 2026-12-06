"""Persist frozen ARC predictions before grading them against original tests."""

import json

from ....finetune.program_cache import atomic_trace
from .. import task as arc
from .scoring import arc_budget


def arc_prediction(row):
    return {key: row[key] for key in ("proof", "error", "proof_tokens", "activation_coverage") if key in row}


def evaluate_arc_test(prover, puzzles, saved, banks, cfg, out, generation):
    def select(name):
        record = saved[name]
        survivors = record["generations"][generation]["survivors"]
        winner = next((key for key in survivors if cfg.get("puzzle_metric") == "target_logprob_gain"
                       or record["individuals"][key]["active_writes"]), None)
        source = record["individuals"][winner]["source"] if winner else None
        return banks[name], source, {"program": winner}

    return evaluate_frozen_tests(prover, puzzles, select, cfg, out, generation, measure_activations=True)


def evaluate_frozen_tests(prover, puzzles, select, cfg, out, generation, *, measure_activations=False):
    """Persist predictions from baseline and frozen programs before grading."""
    from ....finetune import evolution as ga

    path = out / f"predictions-generation-{generation}.json"
    if path.exists():
        predictions = json.loads(path.read_text())
    else:
        predictions = {}
        options = {"measure_activations": True} if measure_activations else {}
        for name, puzzle in puzzles.items():
            bank, source, selection = select(name)
            inputs = {"train": puzzle["train"], "test": [{"input": pair["input"]} for pair in puzzle["test"]]}
            problem = arc.SteeringProblem(prover, name, inputs, cfg["prompts"]["prover"], cfg["reply_prefix"])
            budget = arc_budget(inputs, cfg)
            codes = [None, source] if source else [None]
            rows = ga.generate_rollouts(prover, problem, codes, bank, budget, cfg["batch_size"],
                                        vectorized=True, **options)
            predictions[name] = dict(selection, token_budget=budget,
                                     baseline=arc_prediction(rows[0]), steered=arc_prediction(rows[-1]))
        atomic_trace(path, predictions)

    return score_arc_predictions(puzzles, predictions, path, generation)


def score_arc_predictions(puzzles, predictions, path, generation):
    scores = {}
    for name, predictions_for_puzzle in predictions.items():
        if any("output" not in pair for pair in puzzles[name]["test"]):
            continue
        scores[name] = {
            mode: not (reply := predictions_for_puzzle[mode])["error"] and arc.grade(reply["proof"], puzzles[name])["passed"]
            for mode in ("baseline", "steered")
        }
    return dict(generation=generation, predictions=path.name, total=len(scores), problems=scores,
                baseline_solved=sum(row["baseline"] for row in scores.values()),
                steered_solved=sum(row["steered"] for row in scores.values()))


def evaluate_shared_arc_test(prover, puzzles, bank, record, cfg, out, generation):
    def select(_):
        individual = next(iter(record["generations"][-1]["survivors"]), None)
        source = record["individuals"][individual]["source"] if individual else None
        return bank, source, {"program": individual, "source": source}

    return evaluate_frozen_tests(prover, puzzles, select, cfg, out, generation)
