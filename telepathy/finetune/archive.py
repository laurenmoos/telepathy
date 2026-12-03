"""Run FunSearch episodes and checkpoint the program-diff policy."""
import json
import math
import random
import time
from collections import Counter
from pathlib import Path

from ..instructions.episode import call_tool, select_features
from ..instructions.features import discover_theorem
from ..instructions.table import save_table
from ..programs.grade import ARCHIVE_REWARD_VERSION
from ..setup.log import log
from .rl import Learner, Problem, atomic_write, lean_and_grade, run_proof, select_unsolved
from .rollout import rollout_codes


def signature(row):
    return tuple(row["family"]) if row["passed"] else ()


ROBUST_ROUTE_BONUS = 2.0
STRENGTH_SCALES = (0.8, 1.2)
PROOF_WRAPPERS = {"have", "let", "show", "exact", "refine", "refine'"}


def output_displacement(parent, child):
    """Cosine distance between sparse vectors of proof tokens and adjacent token pairs."""
    if not child or child == parent:
        return 0.0
    if not parent:
        return 1.0
    before, after = Counter(parent), Counter(child)
    before.update(zip(parent, parent[1:]))
    after.update(zip(child, child[1:]))
    overlap = sum(count * after[term] for term, count in before.items())
    scale = math.hypot(*before.values()) * math.hypot(*after.values())
    return max(0.0, 1.0 - overlap / scale)


def route_signature(row):
    """Ignore common proof scaffolding when comparing verified routes."""
    family = signature(row)
    return tuple(part for part in family if part.split(":", 1)[-1] not in PROOF_WRAPPERS) or family


def search_episode(prover, writer, problem, cfg, rng, table_path, save, baseline=None):
    limit = cfg["train_proof_tokens"]
    if baseline is None or "proof_token_ids" not in baseline:
        log(f"{problem.name}: prompting the frozen prover before discovering features")
        baseline = run_proof(prover, problem, {}, None, limit, capture_tokens=True)
        lean_and_grade([baseline], {problem.name: problem})
    verdict_cache = {}

    def inspect(count):
        table, activation = discover_theorem(prover, problem, baseline["proof_token_ids"], cfg["feature_layers"],
                                             cfg["features_per_layer"])
        log(f"{problem.name}: discovered {len(table)} local features from this prompt and attempt")
        return select_features(table, activation, count, rng)

    bank, history, _ = call_tool(writer, problem, rng, cfg["temperature"], inspect)
    save_table(bank, table_path)

    def execute_rows(codes, scales=None):
        # The complete episode bank is fixed across sibling batches.
        options = {"steering_scales": scales} if scales is not None else {}
        return rollout_codes(prover, problem, codes, bank, limit, cfg["rollout_batch"],
                             verdict_cache=verdict_cache, vectorized=True,
                             **options)

    seed = f"write({next(iter(bank))!r}, 1.0)"
    starter, = execute_rows([seed])
    record = dict(problem=problem.name, statement=problem.thm, baseline=baseline, starter=starter,
                  instruction_tool=history, local_instruction_table=table_path.name,
                  reward_version=ARCHIVE_REWARD_VERSION, rounds=[])
    from .program_search import search

    return search(writer, problem, cfg, rng, bank, history, seed, record, execute_rows, save)


def train_archive(prover, writer, training, cfg, out, state):
    import mlx.core as mx

    out = Path(out)
    path = out / "unsteered.json"
    cache = json.loads(path.read_text()) if path.exists() else cfg.get("matched_baselines", {})
    learner = Learner(writer, cfg)
    panel_size = cfg["archive_cases"]
    panel = list(state.get("panel") or [])
    requested = cfg.get("archive_panel") or []
    if not panel and requested:
        pool = [entry for entry in training if entry[0] in requested]
        matched = select_unsolved(prover, pool, cfg["train_proof_tokens"], panel_size,
                                  random.Random(cfg["seed"]), cache, path)
        if len(matched) != panel_size:
            raise ValueError("Could not assemble the archive training panel")
        panel = list(requested)
        atomic_write(path, json.dumps(cache, ensure_ascii=False) + "\n")
    statements = dict(training)
    log(f"Archive training: {cfg['archive_epochs']} epochs over {panel_size} theorems")
    for step in range(state["step"] + 1, cfg["archive_epochs"] * panel_size + 1):
        episode_start = time.perf_counter()
        index = (step - 1) % panel_size
        if index == len(panel):
            selected = set(panel)
            remaining = [entry for entry in training if entry[0] not in selected]
            matched = select_unsolved(prover, remaining, cfg["train_proof_tokens"], 1,
                                      random.Random(cfg["seed"] + step), cache, path)
            if not matched:
                raise ValueError("Could not complete the archive training panel")
            panel.append(matched[0])
        name = panel[index]
        rng = random.Random(cfg["seed"] + step)
        problem = Problem(prover, name, statements[name])
        target = out / f"{step:04d}-{name}.json"
        def save(record):
            atomic_write(target, json.dumps(record, indent=2) + "\n")
        record, items = search_episode(prover, writer, problem, cfg, rng, target.with_suffix(".npz"), save,
                                       baseline=cache.get(name))
        for i, row in enumerate(record["archive"], 1):
            code = row["source"]
            atomic_write(target.with_name(f"{target.stem}-{i}.py"), code + "\n")
        update_start = time.perf_counter()
        record["batch_losses"] = []

        def report_batch(loss):
            record["batch_losses"].append(loss)
            save(record)

        norm = learner.step(items, on_batch=report_batch)
        checkpoint_start = time.perf_counter()
        record["peak_gpu_gib"] = mx.get_peak_memory() / 2**30
        learner.save(str(out / "checkpoints" / str(step)), cfg["start"])
        save(record)
        state.update(step=step, panel=panel, epoch=(step - 1) // panel_size + 1)
        atomic_write(out / "state.json", json.dumps(state))
        log(f"Epoch {state['epoch']}: saved checkpoint {step}; {len(record['archive'])} archived; "
            f"gradient {norm:.3g}; peak GPU {record['peak_gpu_gib']:.2f} GiB; "
            f"screen/search {update_start - episode_start:.1f}s; update {checkpoint_start - update_start:.1f}s; "
            f"checkpoint {time.perf_counter() - checkpoint_start:.1f}s")
