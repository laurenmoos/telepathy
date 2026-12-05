"""Resolve GA component settings and existing command-line overrides."""

import math
from pathlib import Path
import re
from string import Formatter

import yaml

from ..setup.settings import settings as model_settings
from ..programs.tokens import SUFFIX
from ..tasks.lean.task import TASK_PROMPT


DEFAULT_PIPELINE = Path(__file__).with_name("evolution.yaml")
# Preserve the original prompt identity for existing runs and caches.
DEFAULT_PROMPTS = {
    "construct": (
        "Write a short activation-steering program in one or two statements. It changes model activations while the solver answers the puzzle.\n"
        "Use only assignments to token vectors and top-level write calls. Include at least one write.\n"
        "read(\"feature\") returns a token vector. write(\"feature\", amount) accepts a scalar or a token vector.\n"
        "Copy exact quoted feature names from the list, including @layer. Read from the write layer or an earlier layer.\n"
        "For token-dependent amounts use a length-preserving list comprehension with arithmetic (+, -, *, /) or comparisons.\n"
        "Choose the features and amounts yourself. Return only code, with no comments, functions, loops, or bitwise operators."
    ),
    "prover": TASK_PROMPT,
    "feedback": "Program {name}:\n{source}\nProof it produced:\n{output}\nLean {verdict}:\n{diagnostic}",
    "writer": (
        "Lean theorem:\n{statement}\n\n{programs}\n\nFeatures: {features}\n"
        "Use read, write, arithmetic, assignments and length-preserving list comprehensions. "
        "A write can read its own or an earlier layer.\n{task}"
    ),
    "mutation": (
        "Revise program A to improve its Lean result. Return only SEARCH/REPLACE blocks. "
        "Copy each SEARCH span exactly from program A. It must match once, and spans cannot overlap. "
        "An empty REPLACE deletes the span.\nFormat:\n<<<<<<< SEARCH\nold lines\n=======\nnew lines\n>>>>>>> REPLACE"
    ),
    "crossover": (
        "Merge these two programs into one. If they write different features, keep a write target from "
        "each program in the result. Return the complete merged Python program in one code block.\n"
        "To route between parents, use complementary per-token amounts, not an if statement. Example:\n"
        "gate = [x > 0 for x in read('context')]\n"
        "write('A', [1.0 if flag else 0 for flag in gate])\n"
        "write('B', [0 if flag else 1.0 for flag in gate])\n"
        "Replace the example names with listed features. Read the gate at or before both write layers."
    ),
}
LEGACY_COMPONENTS = {
    "pre_training": ("checkpoints", {"model": "model", "revision": "revision", "training_run": "base_training_run"}),
    "adapter_finetuning": ("checkpoints", {"prover_adapter": "prover_adapter", "training_run": "prover_training_run"}),
    "writer_training": ("checkpoints", {"writer_adapter": "writer_adapter", "training_run": "writer_training_run"}),
    "checkpoint_selection": ("checkpoints", {
        "require_bf16": "require_bf16", "prover_sha256": "prover_sha256", "writer_sha256": "writer_sha256",
    }),
    "program_seeding": ("instruction_set", {"seed_count": "instruction_count"}),
}
TASK_COMPONENTS = {
    "checkpoints": ("checkpoints", {}),
    "problem_selection": ("theorem_selection", {"files": "statement_files", "mode": "arc_mode"}),
    "prompts": ("prompts", {}),
    "instruction_extraction": ("instruction_extraction", {"scope": "instruction_scope", "bank": "arc_instruction_bank"}),
    "feature_cache": ("feature_cache", {}),
    "solver_generation": ("steered_proof_generation", {"tokens": "proof_tokens"}),
    "verification": ("lean_verification", {}),
    "writer_context": ("writer_context", {"solution_context_chars": "proof_context_chars"}),
    "fitness_scoring": ("fitness_scoring", {
        "unchanged_solution_cost": "unchanged_proof_cost", "state_novelty_weight": "novelty_weight",
        "scope": "fitness_scope",
    }),
}
IMPLEMENTATIONS = {
    "one_shot_baseline": "greedy_unsteered",
    "parent_selection": "best_with_diverse_partner",
    "program_validation": "compile_steering_program",
}
SEARCH_FIELDS = (
    "population", "mutations", "crossovers", "batch_size", "proof_tokens",
    "program_tokens", "temperature", "robustness", "novelty_weight", "reasoning_diversity_weight", "layers",
)
OPTIONAL_SEARCH_FIELDS = {
    "conditional_crossovers": 0,
    "record_tokens": False,
    "proof_context_chars": 600,
    "diagnostic_context_chars": 450,
    "unchanged_proof_cost": 0.05,
    "reuse_evaluations": True,
    "demonstration_partial_credit": False,
    "arc_instruction_bank": "extracted",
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


def load_task_pipeline(path, task):
    """Resolve the selected task block into the existing runner schema."""
    pipeline = load_yaml(path)
    tasks = pipeline.pop("tasks", {})
    if not isinstance(tasks, dict):
        raise ValueError("tasks must contain a mapping")
    unknown = tasks.keys() - {"lean", "arc"}
    if unknown:
        raise ValueError(f"Unknown evolution task: {', '.join(sorted(map(str, unknown)))}")
    for name, settings in tasks.items():
        if not isinstance(settings, dict):
            raise ValueError(f"tasks.{name} must contain a mapping")
    for section, entries in tasks.get(task, {}).items():
        if section not in TASK_COMPONENTS:
            raise ValueError(f"Unknown GA component: tasks.{task}.{section}")
        if not isinstance(entries, dict):
            raise ValueError(f"tasks.{task}.{section} must contain a mapping of settings")
        target, aliases = TASK_COMPONENTS[section]
        shared = pipeline.get(target, {})
        if not isinstance(shared, dict):
            raise ValueError(f"{target} must contain a mapping of settings")
        pipeline[target] = {**shared, **{aliases.get(key, key): value for key, value in entries.items()}}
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


def resolve_pipeline(path, overrides):
    task = overrides.get("task", "lean")
    pipeline = load_task_pipeline(DEFAULT_PIPELINE, task)
    # The bundled YAML opts into the local adapter when passed explicitly.
    # Other launches retain the base-model defaults unless they opt in too.
    pipeline["checkpoints"].update(
        revision=None, prover_adapter=None, writer_adapter=None, require_bf16=False,
        prover_sha256=None, writer_sha256=None,
        base_training_run=None, prover_training_run=None, writer_training_run=None,
    )
    bundled = path is not None and path.resolve() == DEFAULT_PIPELINE.resolve()
    pipeline["trace_and_dashboard"] = {
        "out": f"runs/evolution-{task}" if bundled or task == "arc" else "runs/evolution",
        "record_tokens": False,
    }
    extraction = pipeline["instruction_extraction"]
    extraction.setdefault("features_per_layer", 4)
    custom = {}
    if path is None and task == "lean":
        legacy, _ = model_settings([])
        pipeline["checkpoints"]["model"] = legacy["model_path"]
        pipeline["instruction_extraction"]["layers"] = legacy["instructions"]["layers"]
        pipeline["theorem_selection"]["statement_files"] = []
    else:
        custom = load_task_pipeline(path or DEFAULT_PIPELINE, task)
        for section, entries in custom.items():
            target, aliases = LEGACY_COMPONENTS.get(section, (section, None))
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
                validate_value(section, key, value, pipeline[target][field])
                pipeline[target][field] = value

    for entries in pipeline.values():
        for key in entries.keys() & overrides.keys():
            entries[key] = overrides[key]

    for section, implementation in IMPLEMENTATIONS.items():
        if pipeline[section]["implementation"] != implementation:
            raise ValueError(f"{section}.implementation supports only {implementation!r}")
    feature_method = extraction["implementation"]
    if task == "lean" and feature_method not in {"theorem_spans", "theorem_pca"}:
        raise ValueError("instruction_extraction.implementation must be theorem_spans or theorem_pca")
    if task == "arc" and feature_method != "grid_role_contrasts":
        raise ValueError("ARC instruction_extraction.implementation must be grid_role_contrasts")
    if feature_method in {"theorem_spans", "grid_role_contrasts"}:
        explicit = custom.get("instruction_extraction", {}).keys() | overrides.keys()
        if "features_per_layer" in explicit and "max_spans" not in explicit:
            extraction["max_spans"] = extraction["features_per_layer"]
        del extraction["features_per_layer"]
        feature_limit = "max_spans"
    else:
        del extraction["max_spans"]
        feature_limit = "features_per_layer"

    values = {key: value for entries in pipeline.values() for key, value in entries.items()}
    for key, minimum in (
        ("generations", 0), ("mutations", 0), ("crossovers", 0), ("conditional_crossovers", 0), ("verify_workers", 0),
        ("proof_context_chars", 0), ("diagnostic_context_chars", 0), ("unchanged_proof_cost", 0),
        ("reasoning_diversity_weight", 0),
        ("population", 2), ("batch_size", 1), ("proof_tokens", 1),
        ("program_tokens", 1), (feature_limit, 1),
    ):
        if values[key] < minimum:
            raise ValueError(f"{key} must be at least {minimum}")
    if not math.isfinite(values["temperature"]) or values["temperature"] <= 0:
        raise ValueError("temperature must be positive and finite")
    if not 0 <= values["novelty_weight"] < 1:
        raise ValueError("fitness_scoring.novelty_weight must be at least 0 and less than 1")
    if task == "lean" and values["instruction_count"] < 2:
        raise ValueError("instruction_count must be at least 2")
    if task != "arc" and values["demonstration_partial_credit"]:
        raise ValueError("demonstration_partial_credit is only supported for ARC")
    if task == "arc" and values["arc_mode"] not in {"activation_steering", "grid_programs"}:
        raise ValueError("ARC mode must be activation_steering or grid_programs")
    if task == "arc":
        if values["tokens_per_test_grid"] < 0:
            raise ValueError("tokens_per_test_grid must be nonnegative")
        if values["panel_metric"] not in {"practice_logprob", "grid_matches"}:
            raise ValueError("ARC panel_metric must be practice_logprob or grid_matches")
        if values["puzzle_metric"] not in {"target_logprob_gain", "grid_matches"}:
            raise ValueError("ARC puzzle_metric must be target_logprob_gain or grid_matches")
        scope = overrides.get("arc_scope")
        if values["demonstration_partial_credit"] and scope is None and not (
            "instruction_scope" in custom.get("instruction_extraction", {}) or
            "fitness_scope" in custom.get("fitness_scoring", {})
        ):
            scope = "puzzle"
        if scope is not None:
            values["instruction_scope"] = extraction["instruction_scope"] = scope
            values["fitness_scope"] = pipeline["fitness_scoring"]["fitness_scope"] = scope
        if values["instruction_scope"] != values["fitness_scope"] or values["fitness_scope"] not in {"panel", "puzzle"}:
            raise ValueError("ARC instruction extraction and fitness must both use panel scope or both use puzzle scope")
        if values["grid_first"] and (
            values["arc_mode"] != "activation_steering" or values["fitness_scope"] != "puzzle"
            or values["puzzle_metric"] != "target_logprob_gain"
        ):
            raise ValueError("grid_first requires puzzle-scope ARC activation steering with target_logprob_gain")
        if values["fitness_scope"] == "panel" and values["demonstration_partial_credit"]:
            raise ValueError("Use puzzle scope for held-back demonstration partial credit")
        if values["arc_instruction_bank"] not in {"extracted", "random"}:
            raise ValueError("ARC instruction_extraction.bank must be extracted or random")
        if values["arc_instruction_bank"] == "random" and (
            values["arc_mode"] != "activation_steering" or values["fitness_scope"] != "puzzle"
            or not (values["demonstration_partial_credit"] or values["puzzle_metric"] == "target_logprob_gain")
        ):
            raise ValueError("The random instruction bank requires per-task activation steering with a held-out demonstration")
        if values["evaluation_files"] and (values["arc_mode"] != "activation_steering" or values["fitness_scope"] != "panel"):
            raise ValueError("ARC evaluation_files require panel-wide activation steering")
    if (task == "arc" and values["arc_mode"] == "grid_programs" and "out" not in overrides
            and "out" not in custom.get("trace_and_dashboard", {})):
        values["out"] = pipeline["trace_and_dashboard"]["out"] = "runs/evolution-arc-grid"
    if values["mutations"] + values["crossovers"] == 0:
        raise ValueError("Enable at least one mutation or crossover")
    layers = values["layers"]
    if not layers or min(layers) < 0 or len(set(layers)) != len(layers):
        raise ValueError("instruction_extraction.layers must contain unique nonnegative layer indices")
    if not values["statement_files"] and task == "lean":
        raise ValueError("Provide theorem_selection.statement_files or at least one --statement-file")
    prompts = pipeline["prompts"]
    validate_prompt("prover", prompts["prover"], ("statement",))
    validate_prompt("writer", prompts["writer"], ("statement", "programs", "features", "task"))
    validate_prompt("feedback", prompts["feedback"], ("name", "source", "output", "verdict", "diagnostic"))
    cfg = {key: values[key] for key in SEARCH_FIELDS}
    # Keep the stored execution keys stable across the instruction-set rename.
    cfg["seed"] = values["random_state"]
    if task == "lean":
        cfg["seed_count"] = values["instruction_count"]
    if prompts != DEFAULT_PROMPTS:
        cfg["prompts"] = dict(prompts)
        if task == "lean":
            # Keep historical Lean trace identities when these prompts are unchanged.
            for key in ("feedback", "construct"):
                if prompts[key] == DEFAULT_PROMPTS[key]:
                    del cfg["prompts"][key]
    cfg[feature_limit] = values[feature_limit]
    if feature_method != "theorem_pca":
        cfg["feature_method"] = feature_method
    if task != "lean":
        grid_prompt = cfg["prompts"].pop("grid_program")
        panel_context = cfg["prompts"].pop("panel_context")
        if values["arc_mode"] == "grid_programs":
            validate_prompt("grid_program", grid_prompt, ("operations", "examples", "parents", "instruction"))
            if values["demonstration_partial_credit"]:
                raise ValueError("Grid programs score all demonstrations and cannot hold one back")
            cfg["arc_mode"] = values["arc_mode"]
            cfg["prompts"]["grid_program"] = grid_prompt
        elif values["fitness_scope"] == "panel":
            validate_prompt("panel_context", panel_context, ("size",))
            cfg["fitness_scope"] = "panel"
            cfg["instruction_scope"] = "panel"
            if values["panel_metric"] == "practice_logprob":
                cfg["panel_metric"] = "practice_logprob"
            cfg["prompts"]["panel_context"] = panel_context
        else:
            if values["puzzle_metric"] == "target_logprob_gain":
                cfg["puzzle_metric"] = values["puzzle_metric"]
            if values["grid_first"]:
                cfg["grid_first"] = True
            if values["try_unused_instructions"]:
                cfg["try_unused_instructions"] = True
        cfg["task"] = task
        pipeline.pop("instruction_set")
    if task != "lean" or values["reply_prefix"] != SUFFIX:
        cfg["reply_prefix"] = values["reply_prefix"]
    cfg.update({key: values[key] for key, default in OPTIONAL_SEARCH_FIELDS.items()
                if values.get(key, default) != default})
    run_fields = {key: values[key] for key in RUN_FIELDS}
    for key in ("out", "cache_dir", "prover_adapter", "writer_adapter"):
        if run_fields[key] is not None:
            run_fields[key] = Path(run_fields[key]).expanduser()
    return pipeline, run_fields, cfg
