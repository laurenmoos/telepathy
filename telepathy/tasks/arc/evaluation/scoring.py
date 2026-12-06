"""Evaluate ARC program rollouts and target-token likelihood."""

import json
import math

from .. import task as arc
from ..introspection import traced


def arc_budget(puzzle, cfg):
    return arc.output_budget(puzzle, cfg["proof_tokens"], cfg.get("tokens_per_test_grid", 0))


def score_arc_target(live, problem, codes, bank, cfg, scales=None):
    from ....finetune import evolution as ga

    prefix = live.tok.encode('{"outputs":[\n', add_special_tokens=False)
    grid = problem.puzzle["test"][0]["output"]
    target = live.tok.encode(json.dumps(grid, separators=(",", ":")), add_special_tokens=False)
    return ga.score_target_tokens(live, problem.ids + prefix, target, codes, bank,
                               problem.first, len(problem.ids), cfg["batch_size"], scales, output_context=problem.output_context,
                               fixed_batch=True, ban_overlapping_writes=cfg.get("ban_overlapping_writes", False))


def record_arc_target_score(row, score, baseline=None):
    mean = score["logprob"]
    failure = score["error"] or (None if math.isfinite(mean) else "Non-finite grid token score")
    if failure:
        row.update(error=failure, passed=False)
        row["result"].update(passed=False, diagnostic=failure)
        return
    baseline = mean if baseline is None else baseline
    gain = mean - baseline
    result = row["result"]
    # gain is per target token; total_gain is the whole grid's gain, the unit the instruction cost uses.
    tokens = score["tokens"]
    result["demonstration_logprob"] = dict(mean=mean, baseline=baseline, gain=gain, tokens=tokens, total_gain=gain * tokens)
    result["diagnostic"] += f"; target log probability {gain:+.4f} nats/token vs unsteered"


def generate_arc_scored_rollouts(prover, problem, codes, bank, cfg, scales=None):
    from ....finetune import evolution as ga

    rows = ga.generate_rollouts(prover, problem, codes, bank, arc_budget(problem.puzzle, cfg), cfg["batch_size"],
                             vectorized=True, steering_scales=scales,
                             record_tokens=cfg.get("record_tokens", False), measure_activations=traced(cfg, "activation_coverage"),
                             fixed_batch=True,
                             ban_overlapping_writes=cfg.get("ban_overlapping_writes", False))
    scores = score_arc_target(prover, problem, codes, bank, cfg, scales)
    for row, score in zip(rows, scores, strict=True):
        row["target_score"] = score
    return rows


def verify_arc_scored_rollouts(problem, rows, baseline):
    verified = problem.verify(rows)
    for row in verified:
        score = row.pop("target_score")
        if not row["error"]:
            record_arc_target_score(row, score, baseline)
    return verified
