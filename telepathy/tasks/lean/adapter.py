"""Connect Lean theorems and their verifier to steering search."""

import argparse
from pathlib import Path

from ...finetune.theorem_cache import file_digest
from .features import discover_spans, discover_theorem
from .prompts import DEFAULT_PROMPTS, REPLY_PREFIX
from .proof_execution import Problem, load_statements
from .settings import read_settings
from .verify import HEADER, ROOT, VERIFIER_VERSION


NAME = "lean"
CONFIG = Path(__file__).with_name("evolution.yaml")
LEGACY_COMPONENTS = {
    "pre_training": ("checkpoints", {"model": "model", "revision": "revision", "training_run": "base_training_run"}),
    "adapter_finetuning": ("checkpoints", {"prover_adapter": "prover_adapter", "training_run": "prover_training_run"}),
    "writer_training": ("checkpoints", {"writer_adapter": "writer_adapter", "training_run": "writer_training_run"}),
}


def feature_version(cfg):
    return 5 if cfg.get("feature_method") == "theorem_spans" else 2


def evaluator_identity():
    root = Path(ROOT)
    files = ("lean-toolchain", "lake-manifest.json", "lakefile.lean", "lakefile.toml")
    lean = {name: file_digest(root / name) for name in files if (root / name).is_file()}
    return dict(verifier_version=VERIFIER_VERSION, lean_root=str(root.resolve()), lean=lean)


def problem_identity(statement):
    return statement


def make_problem(prover, name, statement, template, prefix, *, demonstration_credit):
    return Problem(prover, name, HEADER + "\n" + statement,
                   prompt_template=template, reply_prefix=prefix)


def extraction_problem(prover, problem, statement, template, prefix):
    return problem


def feature_cache(problem, cfg, evaluator, scope):
    scope["lean"] = evaluator["lean"]
    return "span-features", problem.thm, {}


def extract_features(prover, problem, cfg):
    return discover_spans(prover, problem, cfg["layers"], cfg["max_spans"])


def output_budget(statement, cfg):
    return cfg["proof_tokens"]


def configure(pipeline, cfg, options):
    arc_options = {"arc_mode", "arc_scope", "arc_instruction_bank", "arc_staged", "arc_zip_edits", "baseline_only"}
    if arc_options & options.keys():
        raise ValueError("ARC options require --task arc")


def run(pipeline, fields, cfg, options):
    from ...finetune import evolution

    statements = load_statements(Path(filename).expanduser()
                                 for filename in pipeline["theorem_selection"]["statement_files"])
    evolution.run(argparse.Namespace(**fields, pipeline=pipeline), statements, cfg)
