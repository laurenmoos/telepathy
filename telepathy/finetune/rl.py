"""Train the program-diff writer against a frozen Lean prover."""
import argparse
import hashlib
import json
import math
import os
import random
import re
import shutil
from pathlib import Path

import yaml

from ..instructions.features import FEATURE_VERSION
from ..instructions.table import view_of
from ..programs.grade import ARCHIVE_REWARD_VERSION, names, uncomment
from ..programs.stream import generate
from ..programs.tokens import pairs, split_pairs
from ..setup.log import log
from ..setup.settings import settings
from ..tasks.lean import task as lean
from ..tasks.lean.approach import signature
from .lean_data import WORKBOOK
from .verify import check_many

CAP = 4.0
FAMILY_VERSION = 2


def code_of(reply):
    m = re.search(r"```python\n(.*?)```", reply, re.S)
    return (m[1] if m else reply).strip()


class Problem:
    def __init__(self, prover, name, statement):
        self.name = name
        self.thm = statement[statement.index("theorem"):].strip()
        self.v, self.first = view_of(prover, statement)
        self.ids = self.v.ids
        self.prefix = ""


def proof_names(proof, statement):
    proof = uncomment(proof)
    aliases = set(re.findall(r"\b(?:have|let|obtain)\s+(\w+)\s*:", proof))
    for body in re.findall(r"^\s*intro\s+([\w\s]+)$", proof, flags=re.M):
        aliases.update(body.split())
    return [name for name, _, _ in names(proof, statement) if name not in aliases]


def family_of(proof, statement):
    tactics = ["tactic:" + name for name in signature(uncomment(proof))]
    references = ["name:" + name for name in set(proof_names(proof, statement))]
    return tuple(sorted(set(tactics + references)))


def run_proof(prover, problem, table, reply, limit, temperature=0.0, audit=None, require_write=True,
              capture_tokens=False):
    code = code_of(reply) if reply is not None else None
    if reply is not None and not code:
        return dict(problem=problem.name, reply=reply, code="", proof="", error="Empty program", proof_tokens=0)
    stats = {}
    text, errors = generate(prover, problem.ids, code, table, problem.first, limit,
                            cap=CAP, temperature=temperature, stats=stats, audit=audit,
                            **({"capture_tokens": True} if capture_tokens else {}))
    row = rollout_row(problem, reply, code, text, errors, stats, require_write)
    if capture_tokens:
        row["proof_token_ids"] = stats["token_ids"]
    return row


def rollout_row(problem, reply, code, text, errors, stats, require_write=True):
    suffix = lean.tactics(text)
    error = errors[0] if errors else None
    if require_write and code is not None and not stats.get("applied"):
        error = error or "No activation write took effect"
    return dict(problem=problem.name, reply=reply, code=code, proof=(problem.prefix + suffix).strip(),
                error=error, proof_tokens=stats.get("tokens", 0))


def check_unique(items, canonical=False, cache=None):
    """Reuse verification when the exact same proof was generated for the same statement."""
    first, original = {}, {}
    for key, statement, proof in items:
        original[key] = first.setdefault((statement, proof), key)
    options = {"canonical": True} if canonical else {}
    cache = {} if cache is None else cache
    missing = [(key, statement, proof) for (statement, proof), key in first.items()
               if (statement, proof) not in cache]
    verdicts = check_many(missing, lines=True, **options) if missing else {}
    for key, statement, proof in missing:
        verdict = verdicts[key]
        if verdict[0] or verdict[1].startswith("proof.lean:"):
            cache[statement, proof] = verdict
    return {key: cache[statement, proof] if (statement, proof) in cache else verdicts[original[key]]
            for key, statement, proof in items}


def lean_and_grade(rows, problems, verdict_cache=None):
    """Verify proof outputs and identify the families of completed proofs."""
    items = [(str(i), problems[row["problem"]].thm, row["proof"]) for i, row in enumerate(rows)
             if row["proof"] and not row["error"] and "_verdict" not in row]
    verdicts = check_unique(items, canonical=True, cache=verdict_cache)
    for i, row in enumerate(rows):
        pr = problems[row["problem"]]
        verdict = row.pop("_verdict", None) or verdicts.get(str(i), (False, "", []))
        row["passed"], msg, _ = verdict[:3]
        family_proof = verdict[3] if len(verdict) > 3 else row["proof"]
        row["lean"] = msg[:1000]
        row["family"] = family_of(family_proof, pr.thm) if row["passed"] else ()
    return rows


class Learner:
    """Gradient steps on the trained weights (LoRA) of live.model."""

    def __init__(self, live, cfg):
        import mlx.optimizers as optim
        from mlx.utils import tree_flatten
        from mlx_lm.tuner.trainer import grad_checkpoint
        self.live, self.cfg = live, cfg
        m = live.model
        m.freeze()
        for _, mod in m.named_modules():
            if hasattr(mod, "lora_a"):
                mod.unfreeze(keys=["lora_a", "lora_b"], strict=False)
        # Recompute layer activations during the backward pass (less memory), but only while learning.
        self.cls = type(m.model.layers[0])
        self.plain = self.cls.__call__
        self.ckpt = self.plain
        if cfg.get("gradient_checkpoint", True):
            grad_checkpoint(m.model.layers[0])
            self.ckpt, self.cls.__call__ = self.cls.__call__, self.plain
        self.opt = optim.Adam(learning_rate=cfg["learning_rate"])
        log(f"trainable values: {sum(v.size for _, v in tree_flatten(m.trainable_parameters()))}")

    def step(self, items, on_batch=None):
        """items: [(token ids, number of prompt tokens, coefficient)]. One step on the mean over items
        of coefficient * (mean negative log-probability of the completion). A positive coefficient
        makes the completion more likely. Returns the gradient norm before clipping."""
        import mlx.core as mx
        import mlx.nn as nn
        import mlx.optimizers as optim
        from mlx.utils import tree_map
        from ..model.forward import batched_nll
        if not items:
            return 0.0
        m = self.live.model
        loss_and_grad = nn.value_and_grad(m, batched_nll)
        acc = None
        self.cls.__call__ = self.ckpt
        try:
            ordered = sorted(items, key=lambda row: len(row[0]))
            width = self.cfg["gradient_batch"]
            for start in range(0, len(ordered), width):
                batch = ordered[start:start + width]
                loss, g = loss_and_grad(m, batch)
                acc = g if acc is None else tree_map(lambda a, b: a + b, acc, g)
                if on_batch is not None:
                    mx.eval(acc, loss)
                    on_batch(loss.item() / len(batch))
                else:
                    mx.eval(acc)
        finally:
            self.cls.__call__ = self.plain
        acc, norm = optim.clip_grad_norm(tree_map(lambda a: a / len(items), acc), self.cfg["clip"])
        self.opt.update(m, acc)
        mx.eval(m.parameters(), self.opt.state)
        return float(norm)

    def save(self, out, start):
        import mlx.core as mx
        from mlx.utils import tree_flatten
        os.makedirs(f"{out}/adapters", exist_ok=True)
        mx.save_safetensors(f"{out}/adapters/adapters.safetensors",
                            dict(tree_flatten(self.live.model.trainable_parameters())))
        if not os.path.exists(f"{out}/adapters/adapter_config.json"):
            shutil.copy(f"{start}/adapter_config.json", f"{out}/adapters/adapter_config.json")


def digest_file(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def atomic_write(path, data):
    pending = f"{path}.tmp"
    with open(pending, "w") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(pending, path)


def select_unsolved(prover, training, limit, count, rng, cache, path):
    """Screen training theorems, preserving the exact unsteered proof tokens."""
    entries = rng.sample(training, len(training))
    entries.sort(key=lambda entry: entry[0] not in cache)
    selected = []
    for name, statement in entries:
        baseline = cache.get(name)
        if baseline and baseline["passed"]:
            continue
        if baseline is None or "proof_token_ids" not in baseline:
            problem = Problem(prover, name, statement)
            baseline = run_proof(prover, problem, {}, None, limit, capture_tokens=True)
            lean_and_grade([baseline], {name: problem})
            diagnostic = baseline["lean"]
            if baseline["error"] or (baseline["proof"] and not baseline["passed"] and
                                     not diagnostic.startswith("proof.lean:")):
                raise RuntimeError(f"Could not screen {name}: {baseline['error'] or diagnostic}")
            if not baseline["proof"]:
                baseline["lean"] = "The prover produced no proof."
            cache[name] = baseline
            atomic_write(path, json.dumps(cache, ensure_ascii=False) + "\n")
            log(f"Unsteered {name}: {'verified' if baseline['passed'] else 'failed'}")
        if not baseline["passed"]:
            selected.append(name)
            if len(selected) == count:
                break
    return selected


def run_manifest(cfg, settings):
    prover = Path(cfg["prover"])
    archive = {key: cfg[key] for key in ("archive_epochs", "archive_cases", "archive_trials",
                                       "archive_width", "archive_panel", "features_per_layer",
                                       "archive_program_tokens")}
    archive.update(feature_version=FEATURE_VERSION, feature_scope="theorem", proof_families=FAMILY_VERSION,
                   archive_vectorized=True, archive_program_diffs=True)
    if cfg.get("edit_feedback"):
        archive["edit_feedback"] = True
    if cfg.get("revision_novelty"):
        archive["revision_novelty"] = cfg["revision_novelty"]
        archive["revision_novelty_version"] = 1
    return dict(
        model=settings["model_path"],
        prover_digest=digest_file(prover / "adapters.safetensors"),
        prover_config_digest=digest_file(prover / "adapter_config.json"),
        data_digest={name: digest_file(path) for name, path in (
            ("data/lean_workbook/lean_workbook.json", WORKBOOK),
            ("runs/ft_lean/data/train.jsonl", "runs/ft_lean/data/train.jsonl"),
            ("runs/ft_lean/data/valid.jsonl", "runs/ft_lean/data/valid.jsonl"),
        )},
        split={key: cfg[key] for key in ("construction_theorems", "seed")},
        lean_data=settings["ftlean"],
        reward_version=ARCHIVE_REWARD_VERSION,
        behavior_training=dict(
            proof_tokens=cfg["train_proof_tokens"],
            starting_writer_digest=digest_file(Path(cfg["start"]) / "adapters.safetensors"),
            feature_layers=cfg["feature_layers"],
            temperature=cfg["temperature"],
            group=cfg["group"],
            rollout_batch=cfg["rollout_batch"],
            gradient_batch=cfg["gradient_batch"],
            gradient_checkpoint=cfg["gradient_checkpoint"],
            learning_rate=cfg["learning_rate"],
            clip=cfg["clip"],
            archive=archive,
        ),
    )


def load_baselines(source, manifest):
    source = Path(source)
    old = json.loads((source / "manifest.json").read_text())
    match = ("model", "prover_digest", "prover_config_digest", "data_digest", "lean_data")
    if (any(old.get(key) != manifest[key] for key in match) or
            any(old["split"].get(key) != value for key, value in manifest["split"].items()) or
            old["behavior_training"]["proof_tokens"] != manifest["behavior_training"]["proof_tokens"]):
        raise ValueError("Saved unsteered proofs use different prover, data, or proof settings")
    return json.loads((source / "unsteered.json").read_text())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="telepathy/finetune/rl.yaml")
    parser.add_argument("--stage", choices=("train",), default="train")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args(argv)

    defaults = yaml.safe_load(Path("telepathy/finetune/rl.yaml").read_text())
    cfg = {**defaults, **yaml.safe_load(Path(args.config).read_text())}
    for override in args.set:
        key, sep, value = override.partition("=")
        if not sep or key not in defaults:
            parser.error(f"Unknown steering setting: {override}")
        cfg[key] = yaml.safe_load(value)
    if unknown := cfg.keys() - defaults.keys():
        parser.error(f"Unknown steering settings: {', '.join(sorted(unknown))}")
    for key in ("archive_epochs", "archive_cases", "archive_trials", "archive_width", "features_per_layer",
                "archive_program_tokens", "train_proof_tokens", "group", "rollout_batch", "gradient_batch"):
        if type(cfg[key]) is not int or cfg[key] < 1:
            parser.error(f"{key} must be a positive integer")
    if cfg["archive_program_tokens"] > 256:
        parser.error("archive_program_tokens must be at most 256")
    if type(cfg["edit_feedback"]) is not bool:
        parser.error("edit_feedback must be true or false")
    novelty = cfg["revision_novelty"]
    if type(novelty) not in (int, float) or not 0 <= novelty <= 0.25:
        parser.error("revision_novelty must be a number between 0 and 0.25")
    if not isinstance(cfg["temperature"], (int, float)) or not math.isfinite(cfg["temperature"]) or cfg["temperature"] <= 0:
        parser.error("temperature must be positive and finite")
    panel = cfg["archive_panel"]
    if panel is not None and (not isinstance(panel, list) or len(panel) != cfg["archive_cases"] or
                              any(not isinstance(name, str) for name in panel) or len(set(panel)) != len(panel)):
        parser.error("archive_panel must name archive_cases distinct training theorems")

    main_cfg, _ = settings([])
    cfg["feature_layers"] = main_cfg["instructions"]["layers"]
    manifest = run_manifest(cfg, main_cfg)
    if cfg["baseline_source"]:
        cfg["matched_baselines"] = load_baselines(cfg["baseline_source"], manifest)
    out = Path(cfg["out"])
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "manifest.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text()) != manifest:
            raise ValueError("Run settings changed. Use a new output directory and start from the saved adapter.")
    else:
        atomic_write(manifest_path, json.dumps(manifest, indent=2) + "\n")

    state_path = out / "state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else dict(step=0)
    _, raw_training = split_pairs(pairs(main_cfg["ftlean"], 100000, seed=cfg["seed"]), cfg["construction_theorems"])
    training = [(name, statement) for name, statement, _ in raw_training]
    if len(training) < cfg["archive_cases"]:
        raise ValueError("Not enough training theorems for the archive panel")

    from ..model.live import Live
    from .archive import train_archive

    prover = Live(main_cfg["model_path"], cfg["prover"])
    prover.model.freeze()
    prover.model.eval()
    start = out / "checkpoints" / str(state["step"]) / "adapters" if state["step"] else cfg["start"]
    writer = Live(main_cfg["model_path"], start)
    train_archive(prover, writer, training, cfg, out, state)


if __name__ == "__main__":
    main()
