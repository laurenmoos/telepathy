"""Resolve GA component settings and existing command-line overrides."""

import copy
import math
from pathlib import Path
import re
from string import Formatter

import yaml

from ..tasks import DEFAULT_TASK, TASK_MODULES, adapter_for


DEFAULT_PIPELINE = Path(__file__).resolve().parents[1] / "config.yaml"
DEFAULT_PROMPTS_FILE = DEFAULT_PIPELINE.with_name("prompts.yaml")
LEGACY_COMPONENTS = {
    "checkpoint_selection": ("checkpoints", {
        "require_bf16": "require_bf16", "prover_sha256": "prover_sha256", "writer_sha256": "writer_sha256",
    }),
    "program_seeding": ("instruction_set", {"seed_count": "instruction_count"}),
}
TASK_COMPONENTS = {
    "checkpoints": ("checkpoints", {}),
    "problem_selection": ("theorem_selection", {"files": "statement_files"}),
    "prompts": ("prompts", {}),
    "instruction_extraction": ("instruction_extraction", {"scope": "instruction_scope"}),
    "feature_cache": ("feature_cache", {}),
    "solver_generation": ("steered_proof_generation", {"tokens": "proof_tokens"}),
    "verification": ("lean_verification", {}),
    "writer_context": ("writer_context", {"solution_context_chars": "proof_context_chars"}),
    "introspection": ("introspection", {}),
    "annotation": ("annotation", {}),
    "fitness_scoring": ("fitness_scoring", {
        "unchanged_solution_cost": "unchanged_proof_cost", "state_novelty_weight": "novelty_weight",
        "scope": "fitness_scope",
    }),
    # Lean's search counts. ARC reads its own from tasks.arc.run.
    "mutation": ("mutation", {}),
    "crossover": ("crossover", {}),
    "survivor_selection": ("survivor_selection", {}),
}
# ARC's blocks follow its outline: init, run, across runs, and the eval stage.
ARC_COMPONENTS = {
    **{section: entry for section, entry in TASK_COMPONENTS.items()
       if section not in ("instruction_extraction", "fitness_scoring", "mutation", "crossover",
                          "survivor_selection")},
    "init": ("init", {}),
    "run": ("run", {}),
    "across_runs": ("across_runs", {}),
    "eval": ("eval", {}),
}
RETIRED_ARC_COMPONENTS = {
    "fitness_scoring": "tasks.arc.run (breed, score, survivors, stop, write_once)",
    "regret": "tasks.arc.run.breed.regret",
    "parsimony": "tasks.arc.run.score.parsimony",
    "instruction_extraction": "tasks.arc.init and tasks.arc.run.breed.probe.strengths",
}
# ARC's extraction settings that tasks.arc does not set.
ARC_EXTRACTION = {"implementation": "demonstration_contrasts", "instruction_scope": "puzzle",
                  "try_unused_instructions": True}
# The shared search fields that ARC takes from its run block: (section, key) and the path in run.
ARC_RUN_FIELDS = {
    "generations": (("survivor_selection", "generations"), ("stop", "generations")),
    "population": (("survivor_selection", "population"), ("survivors", "population")),
    "mutations": (("mutation", "mutations"), ("breed", "mutation", "budget")),
    "crossovers": (("crossover", "crossovers"), ("breed", "crossover", "budget")),
    "conditional_crossovers": (("crossover", "conditional_crossovers"), ("breed", "crossover", "conditional")),
}
RUNTIME_COMPONENTS = {
    section: TASK_COMPONENTS.get(section, (section, {}))
    for section in ("checkpoints", "evaluation_cache", "feature_cache", "solver_generation",
                    "survivor_selection", "trace_and_dashboard", "verification", "writer_context")
}
IMPLEMENTATIONS = {
    "parent_selection": "best_with_diverse_partner",
}
SEARCH_FIELDS = (
    "population", "mutations", "crossovers", "batch_size", "proof_tokens",
    "program_tokens", "temperature", "layers",
)
OPTIONAL_SEARCH_FIELDS = {
    "conditional_crossovers": 0,
    "record_tokens": False,
    "proof_context_chars": 600,
    "diagnostic_context_chars": 450,
    "unchanged_proof_cost": 0.05,
    "reuse_evaluations": True,
    "tokens_per_test_grid": 0,
}
RUN_FIELDS = (
    "out", "cache_dir", "model", "revision", "prover_adapter", "writer_adapter",
    "generations", "verify_workers", "require_bf16", "prover_sha256", "writer_sha256",
)


def load_yaml(path):
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a mapping of GA components")
    return value


def merge_components(pipeline, settings, components, location, *, allow_instruction_set=False):
    for section, entries in settings.items():
        name = f"{location}.{section}"
        if not isinstance(entries, dict):
            raise ValueError(f"{name} must contain a mapping of settings")
        if allow_instruction_set and section == "instruction_set":
            pipeline[section] = entries
            continue
        if section not in components:
            raise ValueError(f"Unknown GA component: {name}")
        target, aliases = components[section]
        shared = pipeline.get(target, {})
        if not isinstance(shared, dict):
            raise ValueError(f"{target} must contain a mapping of settings")
        pipeline[target] = {**shared, **{aliases.get(key, key): value for key, value in entries.items()}}


def merge_setting(name, settings, key, value):
    """Set one validated setting. A mapping merges key by key into the default mapping."""
    default = settings[key]
    if isinstance(default, dict):
        if not isinstance(value, dict):
            raise ValueError(f"{name} must contain a mapping of settings")
        for inner, item in value.items():
            if inner not in default:
                raise ValueError(f"Unknown GA setting: {name}.{inner}")
            merge_setting(f"{name}.{inner}", default, inner, item)
        return
    section, _, leaf = name.rpartition(".")
    validate_value(section, leaf, value, default)
    settings[key] = value


def validate_task_blocks(tasks, location):
    if not isinstance(tasks, dict):
        raise ValueError(f"{location} must contain a mapping")
    unknown = tasks.keys() - TASK_MODULES.keys()
    if unknown:
        raise ValueError(f"Unknown evolution task: {', '.join(sorted(map(str, unknown)))}")
    for name, settings in tasks.items():
        if not isinstance(settings, dict):
            raise ValueError(f"{location}.{name} must contain a mapping")


def load_task_pipeline(path, task):
    """Resolve the selected task block into the existing runner schema."""
    pipeline = load_yaml(path)
    if "one_shot_baseline" in pipeline:
        legacy = pipeline.pop("one_shot_baseline")
        if "baseline" in pipeline or not isinstance(legacy, dict) or legacy.keys() != {"implementation"}:
            raise ValueError("Use baseline: greedy_unsteered in place of one_shot_baseline")
        pipeline["baseline"] = legacy["implementation"]
    bundled = path.resolve() == DEFAULT_PIPELINE.resolve()
    if bundled:
        prompts = load_yaml(DEFAULT_PROMPTS_FILE)
        pipeline["prompts"] = {**prompts["shared"], **prompts[task]}
    tasks = pipeline.pop("tasks", {})
    validate_task_blocks(tasks, "tasks")
    if bundled and task not in tasks:
        task_config = getattr(adapter_for(task), "CONFIG", None)
        if task_config is None:
            raise ValueError(f"{path} is missing bundled defaults for tasks.{task}")
        tasks[task] = load_yaml(task_config)
    runtime = pipeline.pop("runtime", {})
    if not isinstance(runtime, dict):
        raise ValueError("runtime must contain a mapping")
    task_runtime = runtime.pop("tasks", {})
    validate_task_blocks(task_runtime, "runtime.tasks")
    merge_components(pipeline, runtime, RUNTIME_COMPONENTS, "runtime")
    task_settings = tasks.get(task, {})
    if task == "arc":
        for section in task_settings.keys() & RETIRED_ARC_COMPONENTS.keys():
            raise ValueError(f"tasks.arc.{section} is no longer read; use {RETIRED_ARC_COMPONENTS[section]}")
    components = ARC_COMPONENTS if task == "arc" else TASK_COMPONENTS
    merge_components(pipeline, task_settings, components, f"tasks.{task}", allow_instruction_set=bundled)
    merge_components(pipeline, task_runtime.get(task, {}), RUNTIME_COMPONENTS, f"runtime.tasks.{task}")
    return pipeline


def validate_value(section, key, value, default):
    name = f"{section}.{key}"
    if key == "reply_prefix":
        valid = isinstance(value, str)
    elif default is None:
        valid = value is None or isinstance(value, str) and bool(value.strip())
    elif isinstance(default, float):
        valid = type(value) in (int, float) and math.isfinite(value)
    elif isinstance(default, list):
        member_type = type(default[0]) if default else str
        valid = isinstance(value, list) and all(type(item) is member_type for item in value)
    else:
        valid = type(value) is type(default) and (not isinstance(value, str) or bool(value.strip()))
    if not valid:
        raise ValueError(f"Invalid value for {name}: {value!r}")
    if key.endswith("_sha256") and value is not None and not re.fullmatch(r"[a-f0-9]{64}", value):
        raise ValueError(f"{name} must be a lowercase SHA-256 digest")


def validate_prompt(key, template, fields):
    required = set(fields)
    try:
        parsed = [entry[1:] for entry in Formatter().parse(template) if entry[1] is not None]
    except ValueError as exc:
        raise ValueError(f"Invalid template in prompts.{key}: {exc}") from exc
    if {field for field, _, _ in parsed} != required or any(spec or conversion for _, spec, conversion in parsed):
        placeholders = ", ".join("{" + field + "}" for field in fields)
        raise ValueError(f"prompts.{key} must use these placeholders: {placeholders}")


def select_task(path, overrides):
    if "task" in overrides:
        return overrides["task"]
    if "problem_files" in overrides:
        return DEFAULT_TASK
    if {"statement_files", "instruction_count", "verify_workers"} & overrides.keys():
        return "lean"
    if path is not None:
        if path.resolve() == DEFAULT_PIPELINE.resolve():
            return "lean"  # Historical explicit use of the bundled pipeline.
        config = load_yaml(path)
        tasks = config.get("tasks", {})
        if "tasks" not in config or (isinstance(tasks, dict) and "lean" in tasks and "arc" not in tasks):
            return "lean"  # Legacy configurations had no task selector.
    return DEFAULT_TASK


def __getattr__(name):
    if name == "DEFAULT_PROMPTS":
        return adapter_for("lean").DEFAULT_PROMPTS
    raise AttributeError(name)


def resolve_pipeline(path, overrides):
    task = overrides.get("task") or select_task(path, overrides)
    adapter = adapter_for(task)
    pipeline = load_task_pipeline(DEFAULT_PIPELINE, task)
    # The bundled YAML opts into the local adapter when passed explicitly.
    # Other launches retain the base-model defaults unless they opt in too.
    pipeline["checkpoints"].update(
        revision=None, prover_adapter=None, writer_adapter=None, require_bf16=False,
        prover_sha256=None, writer_sha256=None,
    )
    bundled = path is not None and path.resolve() == DEFAULT_PIPELINE.resolve()
    pipeline["trace_and_dashboard"] = {
        "out": f"runs/evolution-{task}" if bundled or task == "arc" else "runs/evolution",
        "record_tokens": False,
    }
    if task == "arc":
        pipeline.setdefault("instruction_extraction", dict(ARC_EXTRACTION))
    extraction = pipeline["instruction_extraction"]
    extraction.setdefault("features_per_layer", 4)
    custom = {}
    if path is None and task == "lean":
        legacy = adapter.read_settings()
        pipeline["checkpoints"]["model"] = legacy["model_path"]
        pipeline["instruction_extraction"]["layers"] = legacy["instructions"]["layers"]
        pipeline["theorem_selection"]["statement_files"] = []
    else:
        custom = load_task_pipeline(path or DEFAULT_PIPELINE, task)
        if task == "arc" and not (path is None or path.resolve() == DEFAULT_PIPELINE.resolve()):
            for (section, key), run_path in ARC_RUN_FIELDS.values():
                if key in custom.get(section, {}):
                    raise ValueError(f"ARC reads {section}.{key} from tasks.arc.run.{'.'.join(run_path)}")
        legacy_components = LEGACY_COMPONENTS | getattr(adapter, "LEGACY_COMPONENTS", {})
        for section, entries in custom.items():
            if section == "baseline":
                pipeline["baseline"] = entries
                continue
            target, aliases = legacy_components.get(section, (section, None))
            if target not in pipeline:
                raise ValueError(f"Unknown GA component: {section}")
            if not isinstance(entries, dict):
                raise ValueError(f"{section} must contain a mapping of settings")
            for key, value in entries.items():
                field = aliases.get(key) if aliases is not None else key
                if section == "survivor_selection" and key == "seed":
                    field = "random_state"
                if field not in pipeline[target]:
                    raise ValueError(f"Unknown GA setting: {section}.{key}")
                merge_setting(f"{section}.{key}", pipeline[target], field, value)

    if task == "arc":
        # ARC fills these sections from its run block below.
        for (section, _), _ in ARC_RUN_FIELDS.values():
            pipeline.setdefault(section, {})
    components = [entries for name, entries in pipeline.items() if name != "baseline"]
    for entries in components:
        for key in entries.keys() & overrides.keys():
            entries[key] = overrides[key]
    if task == "arc":
        # The run block is the one source of these search fields; a flag overrides it.
        for key, ((section, field), run_path) in ARC_RUN_FIELDS.items():
            *parents, leaf = run_path
            block = pipeline["run"]
            for name in parents:
                block = block[name]
            if key in overrides:
                block[leaf] = overrides[key]
            pipeline[section][field] = block[leaf]

    if pipeline["baseline"] != "greedy_unsteered":
        raise ValueError("baseline supports only 'greedy_unsteered'")
    for section, implementation in IMPLEMENTATIONS.items():
        if pipeline[section]["implementation"] != implementation:
            raise ValueError(f"{section}.implementation supports only {implementation!r}")
    feature_method = extraction["implementation"]
    if task == "lean" and feature_method not in {"theorem_spans", "theorem_pca"}:
        raise ValueError("instruction_extraction.implementation must be theorem_spans or theorem_pca")
    if task == "arc":
        if feature_method not in {"demonstration_contrasts", "cell_edit_contrasts", "grid_role_contrasts"}:
            raise ValueError("ARC instruction_extraction.implementation must be demonstration_contrasts")
        feature_method = extraction["implementation"] = "demonstration_contrasts"
    if task == "arc":
        extraction.pop("max_spans", None)
        extraction.pop("features_per_layer", None)
        feature_limit = "max_cells_per_demo"
    elif feature_method == "theorem_spans":
        explicit = custom.get("instruction_extraction", {}).keys() | overrides.keys()
        if "features_per_layer" in explicit and "max_spans" not in explicit:
            extraction["max_spans"] = extraction["features_per_layer"]
        del extraction["features_per_layer"]
        feature_limit = "max_spans"
    else:
        del extraction["max_spans"]
        feature_limit = "features_per_layer"

    values = {key: value for entries in components for key, value in entries.items()}
    for key, minimum in (
        ("generations", 0), ("mutations", 0), ("crossovers", 0), ("conditional_crossovers", 0), ("verify_workers", 0),
        ("proof_context_chars", 0), ("diagnostic_context_chars", 0),
        ("population", 2), ("batch_size", 1), ("proof_tokens", 1),
        ("program_tokens", 1), (feature_limit, 1),
    ):
        if values[key] < minimum:
            raise ValueError(f"{key} must be at least {minimum}")
    if not math.isfinite(values["temperature"]) or values["temperature"] <= 0:
        raise ValueError("temperature must be positive and finite")
    if task == "lean":
        if not 0 <= values["novelty_weight"] < 1:
            raise ValueError("fitness_scoring.novelty_weight must be at least 0 and less than 1")
        if values["reasoning_diversity_weight"] < 0 or values["unchanged_proof_cost"] < 0:
            raise ValueError("Reasoning diversity weight and unchanged solution cost must be nonnegative")
        if values["instruction_count"] < 2:
            raise ValueError("instruction_count must be at least 2")
    if task == "arc":
        if values["tokens_per_test_grid"] < 0:
            raise ValueError("tokens_per_test_grid must be nonnegative")
        if values["instruction_scope"] != "puzzle":
            raise ValueError("The ARC curriculum requires puzzle scope")
    if values["mutations"] + values["crossovers"] == 0:
        raise ValueError("Enable at least one mutation or crossover")
    layers = values["layers"]
    if not layers or min(layers) < 0 or len(set(layers)) != len(layers):
        block = "init" if task == "arc" else "instruction_extraction"
        raise ValueError(f"{block}.layers must contain unique nonnegative layer indices")
    if not values["statement_files"] and task == "lean":
        raise ValueError("Provide theorem_selection.statement_files or at least one --statement-file")
    prompts = pipeline["prompts"]
    validate_prompt("prover", prompts["prover"], ("statement",))
    validate_prompt("writer", prompts["writer"], ("statement", "programs", "features", "task"))
    validate_prompt("feedback", prompts["feedback"], ("name", "source", "output", "verdict", "diagnostic"))
    if task == "arc":
        if type(values["max_cells_per_demo"]) is not int or values["max_cells_per_demo"] < 1:
            raise ValueError("init.max_cells_per_demo must be a positive integer")
        strengths = pipeline["run"]["breed"]["probe"]["strengths"]
        if not isinstance(strengths, list) or not strengths or not all(
            type(value) in (int, float) and math.isfinite(value) and 0 < abs(value) <= 4 for value in strengths
        ):
            raise ValueError("run.breed.probe.strengths must contain nonzero strengths between -4 and 4")
        for name in ("function_mutation", "function_crossover"):
            validate_prompt(name, prompts[name], ("context", "choices", "conditions"))
        validate_prompt("isolated_copy", prompts["isolated_copy"], ("statement",))
    cfg = {key: values[key] for key in SEARCH_FIELDS}
    # Keep the stored execution keys stable across the instruction-set rename.
    cfg["seed"] = values["random_state"]
    if task == "lean":
        cfg["seed_count"] = values["instruction_count"]
        cfg.update({key: values[key] for key in ("robustness", "novelty_weight", "reasoning_diversity_weight")})
    defaults = adapter.DEFAULT_PROMPTS if task == "lean" else None
    if prompts != defaults:
        cfg["prompts"] = dict(prompts)
        if task == "lean":
            # Keep historical Lean trace identities when these prompts are unchanged.
            for key in ("feedback", "construct"):
                if prompts[key] == defaults[key]:
                    del cfg["prompts"][key]
    cfg[feature_limit] = values[feature_limit]
    if feature_method != "theorem_pca":
        cfg["feature_method"] = feature_method
    if task == "arc":
        # Keep the historical ARC trace and evaluator identities stable.
        cfg.update(task=task, puzzle_metric="target_logprob_gain", grid_first=True,
                   robustness=False, novelty_weight=0.25, reasoning_diversity_weight=1.0)
        cfg.update({block: copy.deepcopy(pipeline[block]) for block in ("run", "across_runs", "eval")})
        # Show the outline's blocks first, in order, when the config is printed.
        outline = ("theorem_selection", "init", "run", "across_runs", "eval", "annotation", "introspection")
        for section in [*outline, *(name for name in pipeline if name not in outline)]:
            pipeline[section] = pipeline.pop(section)
        if values["try_unused_instructions"]:
            cfg["try_unused_instructions"] = True
        if values["color_directions"]:
            cfg["color_directions"] = True
        if values.get("write_directions"):
            cfg["write_directions"] = True
        pipeline.pop("instruction_set", None)
    if task != "lean" or values["reply_prefix"] != adapter.REPLY_PREFIX:
        cfg["reply_prefix"] = values["reply_prefix"]
    cfg.update({key: values[key] for key, default in OPTIONAL_SEARCH_FIELDS.items()
                if values.get(key, default) != default})
    run_fields = {key: values[key] for key in RUN_FIELDS}
    for key in ("out", "cache_dir", "prover_adapter", "writer_adapter"):
        if run_fields[key] is not None:
            run_fields[key] = Path(run_fields[key]).expanduser()
    return pipeline, run_fields, cfg
