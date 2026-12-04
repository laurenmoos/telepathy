"""Resolve GA component settings and existing command-line overrides."""

import math
from pathlib import Path
import re

import yaml

from ..setup.settings import settings as model_settings


DEFAULT_PIPELINE = Path(__file__).with_name("evolution.yaml")
IMPLEMENTATIONS = {
    "one_shot_baseline": "greedy_unsteered",
    "parent_selection": "best_with_diverse_partner",
    "program_validation": "compile_steering_program",
}
SEARCH_FIELDS = (
    "seed_count", "population", "mutations", "crossovers", "batch_size", "proof_tokens",
    "program_tokens", "temperature", "seed", "robustness", "layers",
)
OPTIONAL_SEARCH_FIELDS = {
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


def resolve_pipeline(path, overrides):
    pipeline = load_yaml(DEFAULT_PIPELINE)
    extraction = pipeline["instruction_extraction"]
    extraction["features_per_layer"] = 4
    custom = {}
    if path is None:
        legacy, _ = model_settings([])
        pipeline["pre_training"]["model"] = legacy["model_path"]
        pipeline["instruction_extraction"]["layers"] = legacy["instructions"]["layers"]
        pipeline["theorem_selection"]["statement_files"] = []
    else:
        custom = load_yaml(path)
        for section, entries in custom.items():
            if section not in pipeline:
                raise ValueError(f"Unknown GA component: {section}")
            if not isinstance(entries, dict):
                raise ValueError(f"{section} must contain a mapping of settings")
            for key, value in entries.items():
                if key not in pipeline[section]:
                    raise ValueError(f"Unknown GA setting: {section}.{key}")
                validate_value(section, key, value, pipeline[section][key])
                pipeline[section][key] = value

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
        ("generations", 0), ("mutations", 0), ("crossovers", 0), ("verify_workers", 0),
        ("proof_context_chars", 0), ("diagnostic_context_chars", 0), ("unchanged_proof_cost", 0),
        ("seed_count", 2), ("population", 2), ("batch_size", 1), ("proof_tokens", 1),
        ("program_tokens", 1), (feature_limit, 1),
    ):
        if values[key] < minimum:
            raise ValueError(f"{key} must be at least {minimum}")
    if not math.isfinite(values["temperature"]) or values["temperature"] <= 0:
        raise ValueError("temperature must be positive and finite")
    if values["mutations"] + values["crossovers"] == 0:
        raise ValueError("Enable at least one mutation or crossover")
    layers = values["layers"]
    if not layers or min(layers) < 0 or len(set(layers)) != len(layers):
        raise ValueError("instruction_extraction.layers must contain unique nonnegative layer indices")
    if not values["statement_files"]:
        raise ValueError("Provide theorem_selection.statement_files or at least one --statement-file")
    cfg = {key: values[key] for key in SEARCH_FIELDS}
    cfg[feature_limit] = values[feature_limit]
    if feature_method == "theorem_spans":
        cfg["feature_method"] = feature_method
    cfg.update({key: values[key] for key, default in OPTIONAL_SEARCH_FIELDS.items() if values[key] != default})
    run_fields = {key: values[key] for key in RUN_FIELDS}
    for key in ("out", "cache_dir", "prover_adapter", "writer_adapter"):
        if run_fields[key] is not None:
            run_fields[key] = Path(run_fields[key]).expanduser()
    return pipeline, run_fields, cfg
