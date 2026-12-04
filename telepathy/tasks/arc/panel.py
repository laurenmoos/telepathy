"""Score one steering program across a fixed panel of ARC puzzles."""

import math
import json
from statistics import fmean

from .task import demonstration_fold


def practice_puzzles(puzzles, held_out):
    """Hide the last practice answer and reserve separate puzzles for logged guesses."""
    search = dict(puzzles)
    held_out = dict(held_out)
    if not held_out and len(search) >= 2:
        name, puzzle = search.popitem()
        held_out[name] = puzzle
    if not search or not held_out:
        raise ValueError("Provide separate ARC puzzles for practice fitness and logged guesses")
    def practice_key(puzzle):
        return frozenset(json.dumps(pair, sort_keys=True) for pair in puzzle["train"])
    scored = {practice_key(puzzle) for puzzle in search.values()}
    if search.keys() & held_out.keys() or any(practice_key(puzzle) in scored for puzzle in held_out.values()):
        raise ValueError("Logged practice puzzles must be separate from fitness and instruction extraction")
    return ({name: demonstration_fold(puzzle) for name, puzzle in search.items()},
            {name: demonstration_fold(puzzle) for name, puzzle in held_out.items()})


def summarize(rows, baseline=None):
    scores = {name: dict(passed=row["result"]["passed"], cell_accuracy=row["result"].get("cell_accuracy", 0.0),
                         error=row["error"]) for name, row in rows.items()}
    exact = sum(score["passed"] for score in scores.values())
    accuracy = fmean(score["cell_accuracy"] for score in scores.values())
    baseline = baseline or dict(exact=exact, cell_accuracy=accuracy)
    net = exact - baseline["exact"]
    gain = accuracy - baseline["cell_accuracy"]
    summary = f"{exact}/{len(scores)} solved ({net:+d} vs baseline); mean cell accuracy {accuracy:.1%} ({gain:+.1%})"
    outputs = "\n".join(
        f"{name}: {'solved' if score['passed'] else f'{score['cell_accuracy']:.1%} cells'}"
        if not score["error"] else f"{name}: {score['error']}"
        for name, score in scores.items()
    )
    return dict(passed=net > 0, output=outputs, state=outputs, route="", diagnostic=summary,
                panel=dict(exact=exact, net_exact=net, cell_accuracy=accuracy, partial_gain=gain, problems=scores))


def summarize_logprob(rows, baseline=None):
    values = {}
    for name, row in rows.items():
        if row["error"] or not math.isfinite(row["logprob"]):
            return None, f"{name}: {row['error'] or 'non-finite grid token score'}"
        values[name] = row["logprob"]
    mean = fmean(values.values())
    gain = mean - baseline["mean_logprob"] if baseline is not None else 0.0
    summary = f"Mean practice grid log probability per token {mean:.4f} ({gain:+.4f} vs unsteered)"
    outputs = "\n".join(f"{name}: {value:.4f}" for name, value in values.items())
    return dict(passed=gain > 0, output=outputs, state=outputs, route="", diagnostic=summary,
                panel=dict(mean_logprob=mean, logprob_gain=gain, practice_logprobs=values)), None
