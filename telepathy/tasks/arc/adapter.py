"""Load ARC puzzles and connect the shared CLI to the curriculum."""

from pathlib import Path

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
    annotation = dict(resolved_config.get("annotation", {}))
    for key, allowed in (("instructions", ("observed_effects", "none")), ("functions", ("observed_effects", "none")),
                         ("generalize", ("least_general", "none"))):
        if annotation.get(key, allowed[0]) not in allowed:
            raise ValueError(f"annotation.{key} must be one of: {', '.join(allowed)}")
    regret = dict(resolved_config.get("regret", {}))
    if set(regret.get("search", ())) - {"instructions", "functions"}:
        raise ValueError("regret.search may list only instructions and functions")
    if regret.get("derive", "none") not in ("fit", "write_color", "target_color", "none"):
        raise ValueError("regret.derive must be fit, write_color, target_color, or none")
    fit = regret.get("fit", {})
    if set(fit) - {"layer", "strength", "programs", "steps"}:
        raise ValueError("regret.fit takes only layer, strength, programs, and steps")
    for key in ("programs", "steps"):
        if key in fit and (type(fit[key]) is not int or fit[key] < 1):
            raise ValueError(f"regret.fit.{key} must be a positive integer")
    if regret.get("derive") == "write_color" and not cfg.get("write_directions"):
        raise ValueError("regret.derive: write_color needs instruction_extraction.write_directions: true")
    if type(regret.get("proposals_per_round", 0)) is not int or regret.get("proposals_per_round", 0) < 0:
        raise ValueError("regret.proposals_per_round must be a nonnegative integer")
    cfg.update(introspection=introspection, parsimony=parsimony, annotation=annotation, regret=regret)
    if write_once or options.get("ban_overlapping_writes"):
        cfg["ban_overlapping_writes"] = True


def run(resolved_config, fields, cfg, options):
    return curriculum_utils.run_puzzles(
        load_puzzles(resolved_config), fields, cfg, run_curriculum=curriculum.run_curriculum,
        profile=options.get("profile", False),
    )
