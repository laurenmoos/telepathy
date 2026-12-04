"""Resolve GA component settings and existing command-line overrides."""

import math
from pathlib import Path
import re
from string import Formatter

import yaml

from ..setup.settings import settings as model_settings
from ..tasks.lean.task import TASK_PROMPT


DEFAULT_PIPELINE = Path(__file__).with_name("evolution.yaml")
# Preserve the original prompt identity for existing runs and caches.
DEFAULT_PROMPTS = {
    "prover": TASK_PROMPT,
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


def validate_value(section, key, value, default):
    name = f"{section}.{key}"
    if default is None:
        valid = value is None or isinstance(value, str) and bool(value.strip())
    elif isinstance(default, float):
        valid = type(value) in (int, float) and math.isfinite(value)
    elif isinstance(default, list):
        member_type = type(default[0])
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
    pipeline = load_yaml(DEFAULT_PIPELINE)
    # The bundled YAML opts into the local adapter when passed explicitly.
    # Other launches retain the base-model defaults unless they opt in too.
    pipeline["checkpoints"].update(
        revision=None, prover_adapter=None, writer_adapter=None, require_bf16=False,
        prover_sha256=None, writer_sha256=None,
        base_training_run=None, prover_training_run=None, writer_training_run=None,
    )
    bundled = path is not None and path.resolve() == DEFAULT_PIPELINE.resolve()
    pipeline["trace_and_dashboard"] = {
        "out": "runs/evolution-lean" if bundled else "runs/evolution",
        "record_tokens": False,
    }
    extraction = pipeline["instruction_extraction"]
    extraction["features_per_layer"] = 4
    custom = {}
    if path is None:
        legacy, _ = model_settings([])
        pipeline["checkpoints"]["model"] = legacy["model_path"]
        pipeline["instruction_extraction"]["layers"] = legacy["instructions"]["layers"]
        pipeline["theorem_selection"]["statement_files"] = []
    else:
        custom = load_yaml(path)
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
    if feature_method not in {"theorem_spans", "theorem_pca"}:
        raise ValueError("instruction_extraction.implementation must be theorem_spans or theorem_pca")
    if feature_method == "theorem_spans":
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
        ("instruction_count", 2), ("population", 2), ("batch_size", 1), ("proof_tokens", 1),
        ("program_tokens", 1), (feature_limit, 1),
    ):
        if values[key] < minimum:
            raise ValueError(f"{key} must be at least {minimum}")
    if not math.isfinite(values["temperature"]) or values["temperature"] <= 0:
        raise ValueError("temperature must be positive and finite")
    if not 0 <= values["novelty_weight"] < 1:
        raise ValueError("fitness_scoring.novelty_weight must be at least 0 and less than 1")
    if values["mutations"] + values["crossovers"] == 0:
        raise ValueError("Enable at least one mutation or crossover")
    layers = values["layers"]
    if not layers or min(layers) < 0 or len(set(layers)) != len(layers):
        raise ValueError("instruction_extraction.layers must contain unique nonnegative layer indices")
    if not values["statement_files"]:
        raise ValueError("Provide theorem_selection.statement_files or at least one --statement-file")
    prompts = pipeline["prompts"]
    validate_prompt("prover", prompts["prover"], ("statement",))
    validate_prompt("writer", prompts["writer"], ("statement", "programs", "features", "task"))
    cfg = {key: values[key] for key in SEARCH_FIELDS}
    # Keep the stored execution keys stable across the instruction-set rename.
    cfg.update(seed_count=values["instruction_count"], seed=values["random_state"])
    if prompts != DEFAULT_PROMPTS:
        cfg["prompts"] = prompts
    cfg[feature_limit] = values[feature_limit]
    if feature_method == "theorem_spans":
        cfg["feature_method"] = feature_method
    cfg.update({key: values[key] for key, default in OPTIONAL_SEARCH_FIELDS.items() if values[key] != default})
    run_fields = {key: values[key] for key in RUN_FIELDS}
    for key in ("out", "cache_dir", "prover_adapter", "writer_adapter"):
        if run_fields[key] is not None:
            run_fields[key] = Path(run_fields[key]).expanduser()
    return pipeline, run_fields, cfg
