"""Load ARC puzzles and connect the shared CLI to the curriculum.

The config follows ARC's outline, and `configure` checks each block in this order:

- init: read the first directions from the visible demos.
- run: one search on one demo.
  - breed: probe, regret, mutation, crossover.
  - evaluate: score each child on the run's own demo.
  - score: own gain, transfer gain, size cost, crowding cost.
  - keep survivors.
  - stop: after a generation limit, or when the gain stays flat.
- across runs: which demo is held out, and how the visible demos are folded.
- eval stage: the finalists practice on the held-out demo, then the test.
"""

from pathlib import Path
import math

from . import curriculum, curriculum_utils, task
from .introspection import check_trace, check_views
from ...finetune.evolution import PARSIMONY_MEASURES


NAME = "arc"


def feature_version(cfg):
    return 7 if cfg.get("write_directions") else 6


def evaluator_identity():
    return dict(task=NAME, verifier_version=task.VERIFIER_VERSION)


def load_puzzles(resolved_config):
    files = resolved_config["theorem_selection"]["statement_files"]
    if not files:
        raise ValueError("Set tasks.arc.problem_selection.files or supply --problem-file")
    puzzles = {}
    for filename in files:
        path = Path(filename).expanduser()
        if path.stem in puzzles:
            raise ValueError(f"Duplicate ARC puzzle name: {path.stem}")
        puzzles[path.stem] = task.load_problem(path)
    return puzzles


def _count(name, value, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer of at least {minimum}")


def check_init(init):
    # The loader checks layers, max_cells_per_demo, and the probe strengths.
    for key in ("color_directions", "write_directions"):
        if type(init.get(key, False)) is not bool:
            raise ValueError(f"init.{key} must be true or false")


def check_breed(breed, init):
    if list(breed) != list(curriculum.BREED_ORDER):
        raise ValueError(f"run.breed must list {', '.join(curriculum.BREED_ORDER)} in that order")
    for operator, settings in breed.items():
        _count(f"run.breed.{operator}.budget", settings["budget"])
    regret = breed["regret"]
    if set(regret["search"]) - {"instructions", "functions"}:
        raise ValueError("run.breed.regret.search may list only instructions and functions")
    if regret["derive"] not in ("fit", "write_color", "target_color", "none"):
        raise ValueError("run.breed.regret.derive must be fit, write_color, target_color, or none")
    for key in ("programs", "steps"):
        _count(f"run.breed.regret.fit.{key}", regret["fit"][key], 1)
    if regret["derive"] == "write_color" and not init.get("write_directions"):
        raise ValueError("run.breed.regret.derive: write_color needs init.write_directions: true")
    _count("run.breed.crossover.conditional", breed["crossover"]["conditional"])
    _count("run.breed.crossover.writer_interval", breed["crossover"]["writer_interval"], 1)


def check_score(score):
    if score["parsimony"]["measure"] not in PARSIMONY_MEASURES:
        raise ValueError(f"run.score.parsimony.measure must be one of: {', '.join(PARSIMONY_MEASURES)}")
    if score["crowding"] != "same_grid":
        raise ValueError("run.score.crowding supports only same_grid")


def check_stop(stop):
    _count("run.stop.generations", stop["generations"])
    _count("run.stop.patience", stop["patience"])
    if not math.isfinite(stop["min_gain"]) or stop["min_gain"] < 0:
        raise ValueError("run.stop.min_gain must be nonnegative and finite")


def check_across_runs(across_runs):
    if across_runs["held_out"] != "last":
        raise ValueError("across_runs.held_out supports only last")
    if across_runs["folds"] != "leave_one_out":
        raise ValueError("across_runs.folds supports only leave_one_out")


def check_annotation(annotation):
    for key, allowed in (("instructions", ("observed_effects", "none")), ("functions", ("observed_effects", "none")),
                         ("generalize", ("least_general", "none"))):
        if annotation.get(key, allowed[0]) not in allowed:
            raise ValueError(f"annotation.{key} must be one of: {', '.join(allowed)}")


def configure(resolved_config, cfg, options):
    """Check the outline's blocks in order, then copy the rest into `cfg`."""
    check_init(resolved_config["init"])
    run = cfg["run"]
    check_breed(run["breed"], resolved_config["init"])
    check_score(run["score"])
    _count("run.survivors.population", run["survivors"]["population"], 2)
    check_stop(run["stop"])
    if type(run["write_once"]) is not bool:
        raise ValueError("run.write_once must be true or false")
    check_across_runs(cfg["across_runs"])
    _count("eval.finalists", cfg["eval"]["finalists"], 1)
    annotation = dict(resolved_config.get("annotation", {}))
    check_annotation(annotation)
    introspection = dict(resolved_config.get("introspection", {}))
    check_views(introspection.get("writer", ()))
    check_trace(introspection.get("trace", ()))
    cfg.update(staged_arc=True, staged_fitness=True, introspection=introspection, annotation=annotation,
               parsimony=dict(run["score"]["parsimony"]))
    # Write-once: a layer and token takes at most one active write per program.
    if run["write_once"] or options.get("ban_overlapping_writes"):
        cfg["ban_overlapping_writes"] = True


def run(resolved_config, fields, cfg, options):
    return curriculum_utils.run_puzzles(
        load_puzzles(resolved_config), fields, cfg, run_curriculum=curriculum.run_curriculum,
        profile=options.get("profile", False),
    )
