"""Replay a per-task ARC trace with the original instruction bank and candidate batches."""

import argparse
import hashlib
from itertools import zip_longest
import json
from pathlib import Path

from ..finetune.evolution import cache_scope, checkpoint_path
from ..finetune.rollout import run_proof
from ..finetune.theorem_cache import atomic_trace, file_digest
from ..instructions.table import load_table
from ..tasks.arc.search import (
    arc_budget, generate_arc_scored_rollouts, record_arc_target_score, score_arc_target,
    verify_arc_scored_rollouts,
)
from ..tasks.arc import task as arc


def candidate_batches(record, through=None):
    for generation in record["generations"]:
        if through is not None and generation["number"] > through:
            break
        keys = [proposal["child"] for proposal in generation["proposals"]
                if proposal["status"] in {"evaluated", "error"}]
        if keys:
            yield generation["number"], keys, [record["individuals"][key]["source"] for key in keys]


def compare_scores(reference, replayed):
    a, b = reference["result"], replayed["result"]
    original_tokens, replayed_tokens = reference.get("proof_token_ids"), replayed.get("proof_token_ids")
    tokens_available = original_tokens is not None and replayed_tokens is not None
    first_token_difference = next((index for index, (x, y) in enumerate(zip_longest(original_tokens, replayed_tokens))
                                   if x != y), None) if tokens_available else None
    original, replay = a.get("demonstration_logprob"), b.get("demonstration_logprob")
    return dict(same_grid=a["state"] == b["state"] if not (reference["error"] or replayed["error"]) else None,
                same_tokens=first_token_difference is None if tokens_available else None,
                first_token_difference=first_token_difference,
                logprob_mean_delta=replay["mean"] - original["mean"] if original and replay else None,
                logprob_gain_delta=replay["gain"] - original["gain"] if original and replay else None)


def replay(trace_path, puzzle_path, model=None, through=None):
    trace = json.loads(trace_path.read_text(encoding="utf-8"))
    manifest = trace["manifest"]
    cfg = manifest["config"]
    if cfg.get("puzzle_metric") != "target_logprob_gain" or manifest["prover"]:
        raise ValueError("Replay requires a per-task ARC likelihood trace from an unadapted checkpoint")
    name = puzzle_path.stem
    record = next((record for record in trace["problems"] if record["id"] == name), None)
    if record is None:
        raise ValueError(f"No recorded ARC task named {name}")
    puzzle = arc.demonstration_fold(arc.load_problem(puzzle_path, require_test_outputs=False))
    identity = hashlib.sha256(json.dumps(puzzle, sort_keys=True).encode()).hexdigest()
    if identity != manifest["statements"][name]:
        raise ValueError("Replay puzzle differs from the recorded demonstrations")
    revision = manifest.get("pipeline", {}).get("checkpoints", {}).get("revision")
    checkpoint = checkpoint_path(model or manifest["model"], revision)
    evaluator = cache_scope(checkpoint, None, cfg)
    reference_evaluator = manifest["evaluator"]
    if (evaluator["model_metadata"] != reference_evaluator["model_metadata"]
            or {key: value[0] for key, value in evaluator["weights"].items()}
            != {key: value[0] for key, value in reference_evaluator["weights"].items()}):
        raise ValueError("Replay checkpoint differs from the recorded model")
    bank_path = trace_path.parent / record["feature_table"]
    bank = load_table(bank_path)

    from ..model.live import Live

    live = Live(str(checkpoint))
    live.model.freeze()
    live.model.eval()
    problem = arc.SteeringProblem(live, name, puzzle, cfg["prompts"]["prover"], cfg["reply_prefix"],
                                  demonstration_credit=True)
    baseline = run_proof(live, problem, {}, None, arc_budget(puzzle, cfg), capture_tokens=True)
    problem.verify([baseline])
    if not baseline["error"]:
        score, = score_arc_target(live, problem, [None], {}, cfg)
        record_arc_target_score(baseline, score)
    if baseline["error"]:
        raise RuntimeError(baseline["error"])
    baseline_mean = baseline["result"]["demonstration_logprob"]["mean"]
    candidates = []
    for generation, keys, codes in candidate_batches(record, through):
        rows = generate_arc_scored_rollouts(live, problem, codes, bank, cfg)
        for key, row in zip(keys, verify_arc_scored_rollouts(problem, rows, baseline_mean), strict=True):
            candidates.append(dict(generation=generation, program=key, row=row,
                                   comparison=compare_scores(record["individuals"][key], row)))
    return dict(task=name, reference=str(trace_path), reference_backend=reference_evaluator["backend"],
                replay_backend=evaluator["backend"], instruction_bank_sha256=file_digest(bank_path),
                baseline=baseline, baseline_comparison=compare_scores(record["baseline"], baseline),
                candidates=candidates)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path, help="Original evolution.json, alongside its instruction bank")
    parser.add_argument("puzzle", type=Path, help="Original ARC puzzle JSON")
    parser.add_argument("--model", help="Local copy of the original checkpoint")
    parser.add_argument("--through", type=int, help="Last generation to replay (inclusive)")
    parser.add_argument("--out", type=Path, required=True, help="Where to write the parity report")
    args = parser.parse_args(argv)
    if args.through is not None and args.through < 0:
        parser.error("--through must be nonnegative")
    if args.out.resolve() == args.trace.resolve():
        parser.error("--out must differ from the reference trace")
    try:
        report = replay(args.trace, args.puzzle, args.model, args.through)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        atomic_trace(args.out, report)
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
