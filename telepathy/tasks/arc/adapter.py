"""Load ARC puzzles and connect the shared CLI to the curriculum."""

from pathlib import Path

from . import curriculum, curriculum_utils, task
from .introspection import check_trace, check_views
from ...finetune.evolution import PARSIMONY_MEASURES


NAME = "arc"


def feature_version(_cfg):
    return 6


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


def configure(resolved_config, cfg, options):
    fitness = dict(resolved_config["fitness_scoring"])
    # Write-once: a layer and token takes at most one active write per program.
    write_once = fitness.pop("write_once", False)
    cfg.update(staged_arc=True, staged_fitness=True, **fitness)
    introspection = dict(resolved_config.get("introspection", {}))
    check_views(introspection.get("writer", ()))
    check_trace(introspection.get("trace", ()))
    parsimony = dict(resolved_config.get("parsimony", {}))
    if parsimony.get("measure", "instructions") not in PARSIMONY_MEASURES:
        raise ValueError(f"parsimony.measure must be one of: {', '.join(PARSIMONY_MEASURES)}")
    cfg.update(introspection=introspection, parsimony=parsimony)
    if write_once or options.get("ban_overlapping_writes"):
        cfg["ban_overlapping_writes"] = True


def run(resolved_config, fields, cfg, options):
    return curriculum_utils.run_puzzles(
        load_puzzles(resolved_config), fields, cfg, run_curriculum=curriculum.run_curriculum,
        profile=options.get("profile", False),
    )
