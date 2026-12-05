"""Connect ARC puzzles to steering search."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from . import search, task
from .features import discover_grid_roles
from .task import VERIFIER_VERSION


NAME = "arc"
CONFIG = Path(__file__).with_name("evolution.yaml")


def feature_version(cfg):
    return 3 if cfg.get("feature_method") == "grid_role_contrasts" else 2


def evaluator_identity():
    return dict(task=NAME, verifier_version=VERIFIER_VERSION)


def problem_identity(puzzle):
    return hashlib.sha256(json.dumps(puzzle, sort_keys=True).encode()).hexdigest()


def search_inputs(puzzles):
    return {name: task.demonstration_fold(puzzle) for name, puzzle in puzzles.items()}


def test_input_identities(puzzles):
    return {name: hashlib.sha256(task.prompt_input(puzzle).encode()).hexdigest()
            for name, puzzle in puzzles.items()}


def make_problem(prover, name, puzzle, template, prefix, *, demonstration_credit):
    return task.SteeringProblem(prover, name, puzzle, template, prefix,
                                demonstration_credit=demonstration_credit)


def extraction_problem(prover, problem, puzzle, template, prefix):
    return task.SteeringProblem(prover, problem.name, {"train": puzzle["train"], "test": []}, template, prefix)


output_budget = search.arc_budget
generate_scored_rollouts = search.generate_arc_scored_rollouts
verify_scored_rollouts = search.verify_arc_scored_rollouts
evaluate_test = search.evaluate_arc_test


def score_baseline(prover, problem, baseline, cfg):
    score, = search.score_arc_target(prover, problem, [None], {}, cfg)
    search.record_arc_target_score(baseline, score)


def feature_cache(problem, cfg, evaluator, scope):
    options = {}
    if cfg.get("arc_instruction_bank") == "random":
        scope["random_instruction_seed"] = cfg["seed"]
        digest = hashlib.sha256(f"{cfg['seed']}:{problem.statement}".encode()).digest()
        options["control_rng"] = np.random.default_rng(int.from_bytes(digest, "big"))
    return "grid-role-features", problem.statement, options


def extract_features(prover, problem, cfg, **options):
    return discover_grid_roles(prover, problem, cfg["layers"], cfg["max_spans"], **options)


def configure(pipeline, cfg, options):
    if options.get("arc_zip_edits") and not options.get("arc_staged"):
        raise ValueError("--arc-zip-edits requires --arc-staged")
    if options.get("arc_staged"):
        if (cfg.get("puzzle_metric") != "target_logprob_gain" or cfg.get("fitness_scope") == "panel"
                or cfg.get("arc_mode") == "grid_programs" or options.get("baseline_only")
                or cfg.get("arc_instruction_bank") == "random"):
            raise ValueError("--arc-staged requires puzzle-scope ARC activation steering with extracted directions and target_logprob_gain")
        cfg.update(staged_arc=True, grid_first=True, staged_fitness=True, staged_exploration_slots=2)
        pipeline["fitness_scoring"]["grid_first"] = True
        if options.get("arc_zip_edits"):
            cfg["arc_zip_edits"] = True


def run(pipeline, fields, cfg, options):
    from ...finetune import evolution

    if options.get("arc_staged"):
        from .staged import run_staged_arc

        run_staged_arc(pipeline, fields, cfg)
    elif options.get("baseline_only"):
        print(json.dumps(search.run_arc_baseline(pipeline, fields), indent=2))
    elif cfg.get("arc_mode") == "grid_programs":
        search.run_arc_grid_programs(pipeline, fields, cfg)
    elif cfg.get("fitness_scope") == "panel":
        search.run_arc_panel(pipeline, fields, cfg)
    else:
        puzzles = search.load_arc_problems(pipeline, require_test_outputs=not (
            cfg.get("puzzle_metric") == "target_logprob_gain" or cfg.get("demonstration_partial_credit")))
        evolution.run(argparse.Namespace(**fields, pipeline=pipeline), puzzles, cfg)
