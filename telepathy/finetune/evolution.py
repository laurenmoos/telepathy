"""Evolve cached Lean steering programs with a frozen writer and prover."""

import argparse
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager
import fcntl
from functools import lru_cache
from importlib.metadata import version
from itertools import zip_longest
import json
from pathlib import Path
import platform
import random
import re
import shutil

import numpy as np
import yaml

from ..instructions.features import FEATURE_VERSION, SPAN_FEATURE_VERSION, discover_spans, discover_theorem
from ..instructions.table import load_table, save_table
from ..programs.grade import line_diff, proof_delta, proof_key
from ..programs.tokens import SUFFIX
from ..programs.vector import compile_program
from ..setup.log import log
from .evolution_config import DEFAULT_PROMPTS, resolve_pipeline
from .program_search import DIFF_PREFIX, apply_diff, changed_lines, conditional_candidates, submitted_program
from .proof_execution import CAP, Problem, lean_and_grade, run_proof
from .rollout import generate_rollouts
from .theorem_cache import TheoremCache, atomic_trace, file_digest
from .verify import HEADER, ROOT, VERIFIER_VERSION, statement_of


STRENGTH_SCALES = (0.8, 1.2)
PROOF_WRAPPERS = {"have", "let", "show", "exact", "refine", "refine'"}
SEARCH_VERSION = 7
FITNESS_VERSION = 4
UNCHANGED_PROOF_COST = 0.05


def initial_problem(name, statement, table_path, baseline):
    return dict(id=name, statement=statement, feature_table=str(table_path), baseline=baseline,
                individuals={}, generations=[])


def fitness_components(row, writes):
    if row["error"]:
        return {"execution_error": -1.0}
    executed_lines = set(row["write_lines"])
    inactive = sum(op.line not in executed_lines for op in writes)
    return dict(lean_verified=float(row["passed"]), inactive_writes=-0.025 * min(4, inactive))


def reasoning_route(family):
    return " · ".join(sorted({part for part in family if part.split(":", 1)[-1] not in PROOF_WRAPPERS}))


def individual(source, row, bank, robust, unchanged_writes=0, unchanged_proof_cost=UNCHANGED_PROOF_COST,
               *, novelty_reward=0.0, reasoning_reward=0.0):
    writes = compile_program(source, bank)
    components = fitness_components(row, writes)
    if unchanged_writes and unchanged_proof_cost:
        components["unchanged_proof"] = -unchanged_proof_cost * unchanged_writes
    if robust:
        components["strength_robustness"] = 0.25
    if novelty_reward:
        components["proof_novelty"] = novelty_reward
    if reasoning_reward:
        components["reasoning_diversity"] = reasoning_reward
    active = set(row["write_lines"])
    return dict(source=source, fitness=sum(components.values()), components=components, error=row["error"],
                active_writes=sorted(active), active_features=sorted({op.name for op in writes if op.line in active}),
                lean=dict(passed=row["passed"], proof=row["proof"], diagnostic=row["lean"],
                          route=reasoning_route(row["family"])))


def rank(entry):
    return (entry["lean"]["passed"], entry["fitness"], len(entry["active_writes"]))


def proof_novelty(proof, references, embed):
    """Bound cosine distance to the closest reference using unit embeddings."""
    references = {reference for reference in references if reference}
    if not proof or not references or proof in references:
        return 0.0
    vector = embed(proof)
    similarity = max(float(np.dot(vector, embed(reference))) for reference in references)
    return max(0.0, min(1.0, 1.0 - similarity))


def survivors(cache, keys, width):
    return sorted((key for key in keys if not cache[key]["error"]),
                  key=lambda key: rank(cache[key]), reverse=True)[:width]


def choose_partner(cache, population, starter, rng):
    ranked = sorted((key for key in population if key != starter), key=lambda key: rank(cache[key]), reverse=True)
    return rng.choices(ranked, weights=[1 / (i + 1) for i in range(len(ranked))])[0] if ranked else None


def prompt_ids(writer, statement, bank, parent, partner=None, *, proof_chars=600, diagnostic_chars=450,
               feature_labels=None, prompts=DEFAULT_PROMPTS):
    def describe(name, entry):
        lean = entry["lean"]
        verdict = "verified" if lean["passed"] else "rejected"
        return (f"Program {name}:\n{entry['source']}\n"
                f"Proof it produced:\n{lean['proof'][:proof_chars]}\nLean {verdict}:\n{lean['diagnostic'][:diagnostic_chars]}")

    programs = describe("A", parent)
    if partner is None:
        prefix = DIFF_PREFIX
        task = prompts["mutation"]
    else:
        programs += "\n\n" + describe("B", partner)
        prefix = "```python\n"
        task = prompts["crossover"]
    feature_labels = feature_labels or {}
    features = ", ".join(
        f"{name} (layer {entry[0]})" + (f" — {feature_labels[name][:160]}" if name in feature_labels else "")
        for name, entry in bank.items()
    )
    prompt = prompts["writer"].format(statement=statement, programs=programs, features=features, task=task)
    return writer.view([{"role": "user", "content": prompt}], think=False).ids + writer.tok.encode(
        prefix, add_special_tokens=False)


def validate_rollouts(rows):
    for row in rows:
        if (row["proof"] and not row["passed"] and not row["error"] and not row.get("error_lines")
                and row["lean"].startswith(("Lean process failed", "Lean could not run", "Lean failed without",
                                             "Lean took too long", "Unmapped Lean diagnostic"))):
            raise RuntimeError(row["lean"])


def advance(problem, bank, writer, evaluate, cfg, rng, *, embed=None):
    """Run a generation synchronously with an injected evaluator."""
    work = generation_work(problem, bank, writer, cfg, rng, embed=embed)
    rows = None
    while True:
        try:
            codes, scales = work.send(rows)
        except StopIteration as done:
            return done.value
        rows = evaluate(codes) if scales is None else evaluate(codes, scales=scales)


def compare_proposal(problem, parents, source, lean, active_lines, bank):
    """Compare the applied program and its measured outcome with each reference."""
    cache = problem["individuals"]
    active = set(active_lines)
    changes, unchanged_writes = [], 0
    for key in parents or [None]:
        reference = cache[key] if key is not None else {"source": "", "lean": problem["baseline"]}
        changed = changed_lines(reference["source"], source, bank)
        delta = proof_delta(reference["lean"], lean)
        if delta["changed_proof"] is False:
            unchanged_writes = max(unchanged_writes, len(changed), 1)
        changes.append(dict(
            reference=key, program_diff=line_diff(reference["source"], source),
            changed_active_writes=len(active.intersection(changed)),
            **delta,
        ))
    return changes, unchanged_writes


def generation_work(problem, bank, writer, cfg, rng, *, embed=None):
    """Build one generation, yielding complete evaluation batches to the runner."""
    cache = problem["individuals"]
    baseline = problem["baseline"]
    verified_routes = {entry["lean"]["route"] for entry in cache.values()
                       if entry["lean"]["passed"] and not entry["error"]}
    if baseline.get("passed") and not baseline.get("error"):
        verified_routes.add(reasoning_route(baseline.get("family", ())))
    solved = bool(verified_routes)
    by_source = {entry["source"]: key for key, entry in cache.items()}
    previous = problem["generations"][-1] if problem["generations"] else None
    pool = previous["survivors"] if previous else []
    starter = pool[0] if pool else None
    proposals, pending = [], {}

    def propose(source, operator, parents, error=None):
        event = dict(operator=operator, parents=parents)
        if source is None:
            event.update(status="invalid", error=error or "The reply did not produce a valid steering program.")
        elif source in by_source:
            event.update(status="cached", child=by_source[source])
        else:
            key = f"p{len(by_source) + 1:05d}"
            by_source[source] = key
            event.update(status="evaluated", child=key)
            pending[source] = event
        proposals.append(event)

    if starter is None:
        for name in bank:
            source = submitted_program(f"write({name!r}, 1.0)", bank)
            if source is not None and source not in by_source:
                propose(source, "instruction_trial", [])
                if len(proposals) == cfg["seed_count"]:
                    break
    else:
        partner = choose_partner(cache, pool, starter, rng)
        if partner is None:
            for name in bank:
                source = submitted_program(f"write({name!r}, 1.0)", bank)
                if source is not None and source not in by_source:
                    propose(source, "instruction_trial", [])
                    break
        requests = []
        context = dict(proof_chars=cfg.get("proof_context_chars", 600),
                       diagnostic_chars=cfg.get("diagnostic_context_chars", 450),
                       feature_labels=problem.get("feature_labels"),
                       prompts=cfg.get("prompts", DEFAULT_PROMPTS))
        if cfg["mutations"]:
            mutation = prompt_ids(writer, problem["statement"], bank, cache[starter], **context)
            requests = [("mutation", [starter], mutation)] * cfg["mutations"]
        if partner is not None and cfg["crossovers"]:
            remaining = cfg["crossovers"]
            limit = min(cfg.get("conditional_crossovers", 0), remaining)
            if limit:
                candidates = conditional_candidates(cache[starter]["source"], cache[partner]["source"],
                                                    bank, by_source, rng, limit)
                for source in candidates:
                    propose(source, "crossover", [starter, partner])
                    proposals[-1]["mode"] = "conditional"
                    remaining -= 1
            if remaining:
                crossover = prompt_ids(writer, problem["statement"], bank, cache[starter], cache[partner], **context)
                requests += [("crossover", [starter, partner], crossover)] * remaining
        for offset in range(0, len(requests), cfg["batch_size"]):
            batch = requests[offset:offset + cfg["batch_size"]]
            options = {"record_tokens": True} if cfg.get("record_tokens") else {}
            replies = writer.generate_batch([ids for _, _, ids in batch], cfg["program_tokens"], cfg["temperature"], **options)
            for (operator, parents, _), (reply, _, *token_ids) in zip(batch, replies, strict=True):
                error = None
                if operator == "mutation":
                    reply = reply if reply.lstrip().startswith((DIFF_PREFIX, "```")) else DIFF_PREFIX + reply
                    source = apply_diff(cache[starter]["source"], reply, bank)
                else:
                    reply = reply.strip()
                    source = submitted_program(reply if reply.startswith("```") else reply.removesuffix("```"), bank)
                    a, b = (set(cache[key]["active_features"]) for key in parents)
                    if source is not None and a and b and a.isdisjoint(b):
                        targets = {op.name for op in compile_program(source, bank)}
                        if not (targets & a and targets & b):
                            source = None
                            error = "The crossover dropped all write targets from one parent."
                propose(source, operator, parents, error)
                if token_ids:
                    proposals[-1]["token_ids"] = token_ids[0]

    rows = (yield list(pending), None) if pending else []
    validate_rollouts(rows)
    evaluated = list(zip(pending.items(), rows, strict=True))
    # A verified but inactive program is not evidence of steering robustness.
    passing = [source for ((source, _), row) in evaluated if row["passed"] and row["write_lines"]]
    probes = [(source, scale) for source in passing for scale in STRENGTH_SCALES] if cfg["robustness"] else []
    checks = (yield [source for source, _ in probes], [scale for _, scale in probes]) if probes else []
    validate_rollouts(checks)
    if len(checks) != len(probes):
        raise ValueError("Missing steering robustness results")
    failed_scales = {source for (source, _), row in zip(probes, checks) if not row["passed"] or not row["write_lines"]}
    stable = {source for source, _ in probes} - failed_scales

    next_pool = dict.fromkeys(pool)
    probe_tokens = {}
    for (source, scale), row in zip(probes, checks, strict=True):
        if "proof_token_ids" in row:
            probe_tokens.setdefault(source, []).append({"scale": scale, "token_ids": row["proof_token_ids"],
                                                       "stop_token": row["proof_stop_token"]})
    for (source, proposal), row in evaluated:
        key = proposal["child"]
        proposal["changes"], unchanged_writes = compare_proposal(
            problem, proposal["parents"], source, row, row["write_lines"], bank)
        novelty_reward = reasoning_reward = 0.0
        if row["write_lines"] and not row["error"]:
            if solved and row["passed"]:
                route = reasoning_route(row["family"])
                if route and route not in verified_routes:
                    reasoning_reward = cfg.get("reasoning_diversity_weight", 0.0)
                    verified_routes.add(route)
            elif not solved and embed is not None:
                references = [baseline, *(cache[parent]["lean"] for parent in proposal["parents"])]
                novelty_reward = cfg["novelty_weight"] * proof_novelty(
                    " ".join(proof_key(row)), (" ".join(proof_key(ref)) for ref in references if "proof" in ref), embed)
        entry = individual(source, row, bank, source in stable, unchanged_writes,
                           cfg.get("unchanged_proof_cost", UNCHANGED_PROOF_COST),
                           novelty_reward=novelty_reward, reasoning_reward=reasoning_reward)
        if "proof_token_ids" in row:
            entry["proof_token_ids"] = row["proof_token_ids"]
            entry["proof_stop_token"] = row["proof_stop_token"]
            entry["robustness_tokens"] = probe_tokens.get(source, [])
        cache[key] = entry
        if row["error"]:
            proposal.update(status="error", error=row["error"])
        else:
            next_pool[key] = None
    for proposal in proposals:
        key = proposal.get("child")
        if key and not cache[key]["error"]:
            next_pool[key] = None
        if key and not cache[key]["error"] and "changes" not in proposal:
            child = cache[key]
            proposal["changes"], _ = compare_proposal(
                problem, proposal["parents"], child["source"], child["lean"], child["active_writes"], bank)
    generation = dict(number=len(problem["generations"]), starter=starter, proposals=proposals,
                      survivors=survivors(cache, next_pool, cfg["population"]), robustness_checks=len(probes))
    problem["generations"].append(generation)
    return generation


def schedule(jobs, generate, verify, workers):
    """Overlap independent Lean calls with GPU work while retaining whole evaluation batches."""
    if not workers:
        for name, work in jobs:
            rows = None
            while True:
                try:
                    codes, scales = work.send(rows)
                except StopIteration as done:
                    yield name, done.value
                    break
                rows = verify(name, generate(name, codes, scales))
        return

    ready = deque((name, work, None) for name, work in jobs)
    pending = {}
    with ThreadPoolExecutor(max_workers=workers) as lean:
        while ready or pending:
            finished = [job for job in pending if job.done()]
            if pending and not finished and (not ready or len(pending) >= 2 * workers):
                wait(pending, return_when=FIRST_COMPLETED)
                finished = [job for job in pending if job.done()]
            for job in finished:
                name, work = pending.pop(job)
                ready.append((name, work, job.result()))
            if not ready:
                continue
            name, work, rows = ready.popleft()
            try:
                codes, scales = work.send(rows)
            except StopIteration as done:
                yield name, done.value
                continue
            pending[lean.submit(verify, name, generate(name, codes, scales))] = (name, work)


@contextmanager
def lock_run(directory):
    with (directory / ".evolution.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f"An evolution run already owns {directory}") from exc
        yield


def adapter_digest(path):
    if path is None:
        return None
    return {name: file_digest(path / name) for name in ("adapters.safetensors", "adapter_config.json")}


def checkpoint_path(model, revision=None):
    path = Path(model).expanduser()
    if path.is_dir() and revision is not None and path.resolve().name != revision:
        raise ValueError("Use a Hugging Face model ID or a local snapshot directory matching the revision")
    if not path.is_dir():
        from mlx_lm.utils import _download
        path = _download(model, revision=revision)
    return path.resolve()


def feature_version(cfg):
    return SPAN_FEATURE_VERSION if cfg.get("feature_method") == "theorem_spans" else FEATURE_VERSION


def cache_scope(model, adapter, cfg):
    import mlx.core as mx

    prover_prompt = cfg.get("prompts", DEFAULT_PROMPTS)["prover"]
    weights = {}
    metadata = {}
    for file in model.iterdir():
        if file.suffix == ".safetensors":
            stat = file.stat()
            weights[file.name] = [stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_dev, stat.st_ino]
        elif file.suffix in {".json", ".jinja", ".txt", ".model", ".tiktoken", ".py"} and file.is_file():
            metadata[file.name] = file_digest(file)
    lean = {name: file_digest(Path(ROOT) / name) for name in ("lean-toolchain", "lake-manifest.json", "lakefile.lean", "lakefile.toml")
            if (Path(ROOT) / name).is_file()}
    device = mx.device_info()
    feature_limit = "max_spans" if cfg.get("feature_method") == "theorem_spans" else "features_per_layer"
    settings = {key: cfg[key] for key in ("layers", feature_limit, "proof_tokens", "batch_size", "robustness")}
    settings["record_tokens"] = cfg.get("record_tokens", False)
    settings["novelty_weight"] = cfg.get("novelty_weight", 0.0)
    settings["reasoning_diversity_weight"] = cfg.get("reasoning_diversity_weight", 0.0)
    return dict(model=str(model), weights=weights, model_metadata=metadata, adapter=adapter,
                evaluation=settings, fitness_version=FITNESS_VERSION,
                feature_version=feature_version(cfg), verifier_version=VERIFIER_VERSION,
                lean_root=str(Path(ROOT).resolve()), lean=lean, prompt=prover_prompt + SUFFIX,
                cap=CAP, strength_scales=list(STRENGTH_SCALES),
                unchanged_proof_cost=cfg.get("unchanged_proof_cost", UNCHANGED_PROOF_COST),
                backend=[platform.system(), platform.machine(), str(mx.default_device()), version("mlx"), version("mlx-lm"),
                         {key: device[key] for key in ("device_name", "architecture", "name") if key in device}])


def seed_bank(prover, problem, baseline, cfg):
    bank, activation = discover_theorem(prover, problem, baseline["proof_token_ids"], cfg["layers"],
                                        cfg["features_per_layer"])
    # Interleave layers so that the initial writes test different points in the model.
    layers = [[name for name in sorted(bank, key=lambda key: -abs(activation[key])) if bank[name][0] == layer]
              for layer in cfg["layers"]]
    return {name: bank[name] for row in zip_longest(*layers) for name in row if name is not None}


def materialize_span_table(root, prover, problem, cfg, evaluator, destination):
    scope = {key: evaluator[key] for key in ("model", "weights", "model_metadata", "adapter",
                                             "feature_version", "backend", "lean", "prompt")}
    scope.update(layers=cfg["layers"], max_spans=cfg["max_spans"])
    cache = TheoremCache(root / "span-features", problem.thm, scope)

    def build(path):
        bank, labels = discover_spans(prover, problem, cfg["layers"], cfg["max_spans"])
        if len(bank) < 2:
            raise ValueError(f"The prover produced fewer than two usable features for {problem.name}")
        save_table(bank, path, labels=labels)

    return cache.materialize_table(destination, build)


def run(args, statements, cfg):
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    path = out / "evolution.json"
    model = checkpoint_path(args.model, getattr(args, "revision", None))
    manifest = dict(search_version=SEARCH_VERSION, config=cfg, model=args.model, prover=adapter_digest(args.prover_adapter),
                    writer=adapter_digest(args.writer_adapter), features=feature_version(cfg),
                    verifier=VERIFIER_VERSION, statements=statements)
    for role in ("prover", "writer"):
        expected = getattr(args, f"{role}_sha256", None)
        if expected and (manifest[role] or {}).get("adapters.safetensors") != expected:
            raise ValueError(f"The {role} adapter does not match the configured SHA-256 digest")
    if hasattr(args, "pipeline"):
        manifest["pipeline"] = args.pipeline
    if args.require_bf16:
        manifest["precision"] = "unquantized BF16"
    scope = cache_scope(model, manifest["prover"], cfg)
    manifest["evaluator"] = scope
    reuse_evaluations = cfg.get("reuse_evaluations", True)
    with lock_run(out):
        trace = json.loads(path.read_text()) if path.exists() else dict(version=1, manifest=manifest, problems=[])
        saved_manifest = trace["manifest"]
        previous_inputs = {key: value for key, value in saved_manifest.items() if key != "pipeline"}
        current_inputs = {key: value for key, value in manifest.items() if key != "pipeline"}
        if trace["version"] != 1 or {"evaluator": scope, **previous_inputs} != current_inputs:
            raise ValueError("Search inputs or settings changed. Use a new output directory.")
        trace["manifest"] = manifest
        if not path.exists() or saved_manifest != manifest:
            atomic_trace(path, trace)
        saved = {entry["id"]: entry for entry in trace["problems"]}
        archives = {name: TheoremCache(args.cache_dir, statement, scope) for name, statement in statements.items()}
        for name, record in saved.items():
            archive = archives[name]
            table_path = out / record["feature_table"]
            with archive.locked():
                if archive.read(verify_table=True) is None:
                    archive.initialize(record["baseline"], table_path)
                matches = archive.matches(table_path)
            if matches and reuse_evaluations:
                archive.publish(record["individuals"].values())
            elif not matches:
                # Earlier runs can have independently discovered feature directions.
                log(f"{name}: keeping this run's feature table separate from the shared cache")
                archives[name] = None
        if all(name in saved and len(saved[name]["generations"]) > args.generations for name in statements):
            log(f"Search already complete: {path}")
            return
        import mlx.core as mx
        from ..model.live import Live

        prover = Live(str(model), str(args.prover_adapter) if args.prover_adapter else None)
        embed = lru_cache(maxsize=512)(prover.embed_text) if cfg.get("novelty_weight", 0.0) else None
        writer = prover if manifest["prover"] == manifest["writer"] else Live(
            str(model), str(args.writer_adapter) if args.writer_adapter else None)
        for live in dict.fromkeys((prover, writer)):
            if args.require_bf16:
                quantized = any(type(module).__name__.startswith("Quantized") for _, module in live.model.named_modules())
                if quantized or live.model.model.embed_tokens.weight.dtype != mx.bfloat16:
                    raise ValueError("The frozen checkpoint is not unquantized BF16")
            live.model.freeze()
            live.model.eval()
        if args.require_bf16:
            log(f"Loaded unquantized BF16 checkpoints on {mx.default_device()}")
        problems, banks, verdict_caches = {}, {}, {}
        span_features = cfg.get("feature_method") == "theorem_spans"
        for name, statement in statements.items():
            problem = Problem(prover, name, HEADER + "\n" + statement,
                              prompt_template=cfg.get("prompts", DEFAULT_PROMPTS)["prover"])
            record = saved.get(name)
            if record is None:
                table_path = f"features-{len(saved):04d}.npz"
                destination = out / table_path
                archive = archives[name]
                with archive.locked():
                    cached = archive.read(verify_table=True)
                    feature_cache_hit = cached is not None
                    if cached is None:
                        if span_features:
                            feature_cache_hit = materialize_span_table(
                                args.cache_dir, prover, problem, cfg, scope, destination)
                        baseline = run_proof(prover, problem, {}, None, cfg["proof_tokens"], capture_tokens=True)
                        lean_and_grade([baseline], {name: problem})
                        validate_rollouts([baseline])
                        if baseline["error"]:
                            raise RuntimeError(baseline["error"])
                        if not span_features:
                            bank = seed_bank(prover, problem, baseline, cfg)
                            if len(bank) < 2:
                                raise ValueError(f"The prover produced fewer than two usable features for {name}")
                            save_table(bank, destination)
                        archive.initialize(baseline, destination)
                    else:
                        baseline = cached["baseline"]
                        shutil.copyfile(archive.feature_table, destination)
                bank, labels = load_table(destination, with_labels=True)
                record = initial_problem(name, problem.thm, table_path, baseline)
                if labels:
                    record["feature_labels"] = labels
                    record["feature_cache_hit"] = feature_cache_hit
                if cached is not None:
                    record["baseline_cache_hit"] = True
                    if reuse_evaluations:
                        record["individuals"] = {f"p{i:05d}": entry for i, entry in enumerate(cached["individuals"].values(), 1)}
                    if record["individuals"]:
                        population = survivors(record["individuals"], record["individuals"], cfg["population"])
                        proposals = [dict(operator="archive", parents=[], status="cached", child=key) for key in population]
                        record["generations"].append(dict(number=0, starter=None, proposals=proposals, survivors=population,
                                                          baseline_rollouts=0, robustness_checks=0))
                    log(f"{name}: reused feature table, baseline, and {len(record['individuals'])} evaluated programs")
                trace["problems"].append(record)
                saved[name] = record
                atomic_trace(path, trace)
            else:
                bank = load_table(out / record["feature_table"])
            problems[name], banks[name], verdict_caches[name] = problem, bank, {}

        def work_for(name):
            record, bank = saved[name], banks[name]
            for number in range(len(record["generations"]), args.generations + 1):
                rng = random.Random(f"{cfg['seed']}:{name}:{number}")
                mx.random.seed(rng.randrange(2**32))
                generation = yield from generation_work(record, bank, writer, cfg, rng, embed=embed)
                if number == 0:
                    generation["baseline_rollouts"] = int(not record.get("baseline_cache_hit", False))
                atomic_trace(path, trace)
                if archives[name] is not None and reuse_evaluations:
                    archives[name].publish(record["individuals"][p["child"]] for p in generation["proposals"]
                                           if p["status"] == "evaluated")
                log(f"{name} generation {number}: {len(generation['survivors'])} survivors, "
                    f"{len(record['individuals'])} cached programs · {path}")

        def generate(name, codes, scales):
            return generate_rollouts(prover, problems[name], codes, banks[name], cfg["proof_tokens"],
                                     cfg["batch_size"], vectorized=True, steering_scales=scales,
                                     record_tokens=cfg.get("record_tokens", False))

        def verify(name, rows):
            return lean_and_grade(rows, {name: problems[name]}, verdict_cache=verdict_caches[name])

        for _ in schedule([(name, work_for(name)) for name in statements], generate, verify, args.verify_workers):
            pass


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, argument_default=argparse.SUPPRESS)
    parser.add_argument("--config", type=Path, help="YAML configuration for the GA pipeline")
    parser.add_argument("--print-config", action="store_true", help="Show the resolved config and exit before loading models")
    parser.add_argument("--statement-file", dest="statement_files", action="append",
                        help="Lean theorem ending in ':= by'; may be repeated")
    parser.add_argument("--out")
    parser.add_argument("--cache-dir",
                        help="Shared per-theorem feature and evaluation cache")
    parser.add_argument("--model")
    parser.add_argument("--revision", help="Hugging Face model revision")
    parser.add_argument("--prover-adapter")
    parser.add_argument("--writer-adapter")
    parser.add_argument("--generations", type=int, help="Generations after the initial instruction trials")
    parser.add_argument("--instruction-count", type=int, help="Initial single-instruction trials per theorem")
    parser.add_argument("--random-state", type=int, help="Random state for reproducible search")
    parser.add_argument("--seed-count", dest="instruction_count", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--seed", dest="random_state", type=int, help=argparse.SUPPRESS)
    for key in ("population", "mutations", "crossovers", "batch-size", "proof-tokens", "program-tokens", "max-spans"):
        parser.add_argument(f"--{key}", type=int)
    parser.add_argument("--features-per-layer", type=int, help="Legacy PCA limit or alias for --max-spans")
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--verify-workers", type=int, help="Concurrent Lean jobs (0 for serial verification)")
    parser.add_argument("--require-bf16", action="store_true", help="Reject a quantized or non-BF16 checkpoint")
    parser.add_argument("--record-tokens", action="store_true", help="Save writer and prover token IDs for parity checks")
    parser.add_argument("--no-robustness", dest="robustness", action="store_false")
    overrides = vars(parser.parse_args(argv))
    try:
        pipeline, run_fields, cfg = resolve_pipeline(overrides.get("config"), overrides)
        statements = {}
        for filename in pipeline["theorem_selection"]["statement_files"]:
            file = Path(filename).expanduser()
            statement = statement_of(file.read_text(encoding="utf-8"))
            match = re.fullmatch(r"\s*theorem\s+(\S+)[\s\S]*:= by", statement)
            if not match or match[1] in statements:
                raise ValueError(f"Expected a single theorem with a unique name ending in ':= by' in {file}")
            statements[match[1]] = statement.strip()
    except (OSError, ValueError, yaml.YAMLError) as error:
        parser.error(str(error))
    if overrides.get("print_config"):
        print(yaml.safe_dump(pipeline, sort_keys=False), end="")
        return
    run(argparse.Namespace(**run_fields, pipeline=pipeline), statements, cfg)


if __name__ == "__main__":
    main()
