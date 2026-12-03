"""Evolve cached Lean steering programs with a frozen writer and prover."""

import argparse
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager
import fcntl
from importlib.metadata import version
from itertools import zip_longest
import json
import math
from pathlib import Path
import platform
import random
import re
import shutil

from ..instructions.features import FEATURE_VERSION, discover_theorem
from ..instructions.table import load_table, save_table
from ..programs.grade import proof_key
from ..programs.tokens import SUFFIX
from ..programs.vector import compile_program
from ..setup.log import log
from ..setup.settings import settings as model_settings
from ..tasks.lean.task import TASK_PROMPT
from .program_search import DIFF_PREFIX, apply_diff, changed_lines, submitted_program
from .proof_execution import CAP, Problem, lean_and_grade, run_proof
from .rollout import generate_rollouts
from .theorem_cache import TheoremCache, atomic_trace, file_digest
from .verify import HEADER, ROOT, VERIFIER_VERSION, statement_of


STRENGTH_SCALES = (0.8, 1.2)
PROOF_WRAPPERS = {"have", "let", "show", "exact", "refine", "refine'"}
SEARCH_VERSION = 2


def initial_problem(name, statement, table_path, baseline):
    return dict(id=name, statement=statement, feature_table=str(table_path), baseline=baseline,
                individuals={}, generations=[])


def fitness_components(row, writes):
    if row["error"]:
        return {"execution_error": -1.0}
    # Treat lines before a mapped error as a weak signal. It can never outweigh a verified proof.
    errors = row.get("error_lines", [])
    prefix = row["proof"].splitlines()[:max(0, min(errors))] if errors else []
    progress = 0.05 * min(4, sum(bool(line.strip()) for line in prefix))
    executed_lines = set(row["write_lines"])
    inactive = sum(op.line not in executed_lines for op in writes)
    return dict(lean_verified=float(row["passed"]), proof_progress=0 if row["passed"] else progress,
                inactive_writes=-0.025 * min(4, inactive))


def individual(source, row, bank, robust):
    writes = compile_program(source, bank)
    components = fitness_components(row, writes)
    if robust:
        components["strength_robustness"] = 0.25
    route = tuple(part for part in row["family"] if part.split(":", 1)[-1] not in PROOF_WRAPPERS)
    active = set(row["write_lines"])
    return dict(source=source, fitness=sum(components.values()), components=components, error=row["error"],
                active_writes=sorted(active), active_features=sorted({op.name for op in writes if op.line in active}),
                lean=dict(passed=row["passed"], proof=row["proof"], diagnostic=row["lean"],
                          route=" · ".join(route or row["family"])))


def rank(entry):
    return (entry["lean"]["passed"], entry["fitness"], len(entry["active_writes"]))


def diversity(entry):
    return entry["lean"]["route"], tuple(entry["active_features"])


def survivors(cache, keys, width):
    ranked = sorted((key for key in keys if not cache[key]["error"]), key=lambda key: rank(cache[key]), reverse=True)
    selected, deferred, seen = [], [], set()
    for key in ranked:
        family = diversity(cache[key])
        (deferred if family in seen else selected).append(key)
        seen.add(family)
    return (selected + deferred)[:width]


def choose_partner(cache, population, starter, rng):
    ranked = sorted((key for key in population if key != starter), key=lambda key: rank(cache[key]), reverse=True)
    alternatives = [key for key in ranked if diversity(cache[key]) != diversity(cache[starter])]
    pool = alternatives or ranked
    return rng.choices(pool, weights=[1 / (i + 1) for i in range(len(pool))])[0] if pool else None


def prompt_ids(writer, statement, bank, parent, partner=None):
    def describe(name, entry):
        lean = entry["lean"]
        verdict = "verified" if lean["passed"] else "rejected"
        return (f"Program {name}:\n{entry['source']}\n"
                f"Proof it produced:\n{lean['proof'][:600]}\nLean {verdict}:\n{lean['diagnostic'][:450]}")

    programs = describe("A", parent)
    if partner is None:
        prefix = DIFF_PREFIX
        task = ("Revise program A to improve its Lean result. Return only SEARCH/REPLACE blocks. "
                "Copy each SEARCH span exactly from program A. It must match once, and spans cannot overlap. "
                "An empty REPLACE deletes the span.\nFormat:\n<<<<<<< SEARCH\nold lines\n=======\nnew lines\n>>>>>>> REPLACE")
    else:
        programs += "\n\n" + describe("B", partner)
        prefix = "```python\n"
        task = ("Merge these two programs into one. If they write different features, keep a write target from "
                "each program in the result. Return the complete merged Python program in one code block.")
    features = ", ".join(f"{name} (layer {entry[0]})" for name, entry in bank.items())
    prompt = (f"Lean theorem:\n{statement}\n\n{programs}\n\nFeatures: {features}\n"
              "Use read, write, arithmetic, assignments and length-preserving list comprehensions. "
              f"A write can read its own or an earlier layer.\n{task}")
    return writer.view([{"role": "user", "content": prompt}], think=False).ids + writer.tok.encode(
        prefix, add_special_tokens=False)


def validate_rollouts(rows):
    for row in rows:
        if (row["proof"] and not row["passed"] and not row["error"] and not row.get("error_lines")
                and row["lean"].startswith(("Lean process failed", "Lean could not run", "Lean failed without",
                                             "Lean took too long", "Unmapped Lean diagnostic"))):
            raise RuntimeError(row["lean"])


def advance(problem, bank, writer, evaluate, cfg, rng):
    """Run a generation synchronously with an injected evaluator."""
    work = generation_work(problem, bank, writer, cfg, rng)
    rows = None
    while True:
        try:
            codes, scales = work.send(rows)
        except StopIteration as done:
            return done.value
        rows = evaluate(codes) if scales is None else evaluate(codes, scales=scales)


def generation_work(problem, bank, writer, cfg, rng):
    """Build one generation, yielding complete evaluation batches to the runner."""
    cache = problem["individuals"]
    by_source = {entry["source"]: key for key, entry in cache.items()}
    previous = problem["generations"][-1] if problem["generations"] else None
    pool = previous["survivors"] if previous else []
    starter = pool[0] if pool else None
    proposals, pending = [], {}

    def propose(source, operator, parents, reply=None, error=None):
        event = dict(operator=operator, parents=parents)
        if reply is not None:
            event["edit" if operator == "mutation" else "output"] = reply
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
                propose(source, "seed", [])
                if len(proposals) == cfg["seed_count"]:
                    break
    else:
        partner = choose_partner(cache, pool, starter, rng)
        if partner is None:
            for name in bank:
                source = submitted_program(f"write({name!r}, 1.0)", bank)
                if source is not None and source not in by_source:
                    propose(source, "seed", [])
                    break
        requests = []
        if cfg["mutations"]:
            mutation = prompt_ids(writer, problem["statement"], bank, cache[starter])
            requests = [("mutation", [starter], mutation)] * cfg["mutations"]
        if partner is not None and cfg["crossovers"]:
            crossover = prompt_ids(writer, problem["statement"], bank, cache[starter], cache[partner])
            requests += [("crossover", [starter, partner], crossover)] * cfg["crossovers"]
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
                propose(source, operator, parents, reply, error)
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
        entry = individual(source, row, bank, source in stable)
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
        if key and proposal["parents"] and not cache[key]["error"]:
            child = cache[key]
            parent = cache[proposal["parents"][0]]
            active = set(child["active_writes"])
            changed = changed_lines(parent["source"], child["source"], bank)
            proposal["changed_active_writes"] = len(active.intersection(changed))
            proposal["changed_proof"] = proof_key(child["lean"]) != proof_key(parent["lean"])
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


def checkpoint_path(model):
    path = Path(model)
    if not path.is_dir():
        from mlx_lm.utils import _download
        path = _download(model)
    return path.resolve()


def cache_scope(model, adapter, cfg):
    import mlx.core as mx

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
    settings = {key: cfg[key] for key in ("layers", "features_per_layer", "proof_tokens", "batch_size", "robustness")}
    settings["record_tokens"] = cfg.get("record_tokens", False)
    return dict(model=str(model), weights=weights, model_metadata=metadata, adapter=adapter,
                evaluation=settings, feature_version=FEATURE_VERSION, verifier_version=VERIFIER_VERSION,
                lean_root=str(Path(ROOT).resolve()), lean=lean, prompt=TASK_PROMPT + SUFFIX,
                cap=CAP, strength_scales=list(STRENGTH_SCALES),
                backend=[platform.system(), platform.machine(), str(mx.default_device()), version("mlx"), version("mlx-lm"),
                         {key: device[key] for key in ("device_name", "architecture", "name") if key in device}])


def seed_bank(prover, problem, baseline, cfg):
    bank, activation = discover_theorem(prover, problem, baseline["proof_token_ids"], cfg["layers"],
                                        cfg["features_per_layer"])
    # Interleave layers so that the initial writes test different points in the model.
    layers = [[name for name in sorted(bank, key=lambda key: -abs(activation[key])) if bank[name][0] == layer]
              for layer in cfg["layers"]]
    return {name: bank[name] for row in zip_longest(*layers) for name in row if name is not None}


def run(args, statements, cfg):
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    path = out / "evolution.json"
    model = checkpoint_path(args.model)
    manifest = dict(search_version=SEARCH_VERSION, config=cfg, model=args.model, prover=adapter_digest(args.prover_adapter),
                    writer=adapter_digest(args.writer_adapter), features=FEATURE_VERSION,
                    verifier=VERIFIER_VERSION, statements=statements)
    if args.require_bf16:
        manifest["precision"] = "unquantized BF16"
    scope = cache_scope(model, manifest["prover"], cfg)
    manifest["evaluator"] = scope
    with lock_run(out):
        trace = json.loads(path.read_text()) if path.exists() else dict(version=1, manifest=manifest, problems=[])
        saved_manifest = trace["manifest"]
        if trace["version"] != 1 or {"evaluator": scope, **saved_manifest} != manifest:
            raise ValueError("Search inputs or settings changed. Use a new output directory.")
        trace["manifest"] = manifest
        saved = {entry["id"]: entry for entry in trace["problems"]}
        archives = {name: TheoremCache(args.cache_dir, statement, scope) for name, statement in statements.items()}
        for name, record in saved.items():
            archive = archives[name]
            table_path = out / record["feature_table"]
            with archive.locked():
                if archive.read(verify_table=True) is None:
                    archive.initialize(record["baseline"], table_path)
                matches = archive.matches(table_path)
            if matches:
                archive.publish(record["individuals"].values())
            else:
                # Earlier runs can have independently discovered feature directions.
                log(f"{name}: keeping this run's feature table separate from the shared cache")
                archives[name] = None
        if all(name in saved and len(saved[name]["generations"]) > args.generations for name in statements):
            if saved_manifest != manifest:
                atomic_trace(path, trace)
            log(f"Search already complete: {path}")
            return
        import mlx.core as mx
        from ..model.live import Live

        prover = Live(str(model), str(args.prover_adapter) if args.prover_adapter else None)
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
        for name, statement in statements.items():
            problem = Problem(prover, name, HEADER + "\n" + statement)
            record = saved.get(name)
            if record is None:
                table_path = f"features-{len(saved):04d}.npz"
                archive = archives[name]
                with archive.locked():
                    cached = archive.read(verify_table=True)
                    if cached is None:
                        baseline = run_proof(prover, problem, {}, None, cfg["proof_tokens"], capture_tokens=True)
                        lean_and_grade([baseline], {name: problem})
                        validate_rollouts([baseline])
                        if baseline["error"]:
                            raise RuntimeError(baseline["error"])
                        bank = seed_bank(prover, problem, baseline, cfg)
                        if len(bank) < 2:
                            raise ValueError(f"The prover produced fewer than two usable features for {name}")
                        save_table(bank, out / table_path)
                        archive.initialize(baseline, out / table_path)
                    else:
                        baseline = cached["baseline"]
                        shutil.copyfile(archive.feature_table, out / table_path)
                        bank = load_table(out / table_path)
                record = initial_problem(name, problem.thm, table_path, baseline)
                if cached is not None:
                    record["baseline_cache_hit"] = True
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
                generation = yield from generation_work(record, bank, writer, cfg, rng)
                if number == 0:
                    generation["baseline_rollouts"] = int(not record.get("baseline_cache_hit", False))
                atomic_trace(path, trace)
                if archives[name] is not None:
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--statement-file", type=Path, required=True, action="append",
                        help="Lean theorem ending in ':= by'; may be repeated")
    parser.add_argument("--out", type=Path, default=Path("runs/evolution"))
    parser.add_argument("--cache-dir", type=Path, default=Path("runs/theorem-cache"),
                        help="Shared per-theorem feature and evaluation cache")
    parser.add_argument("--model")
    parser.add_argument("--prover-adapter", type=Path)
    parser.add_argument("--writer-adapter", type=Path)
    parser.add_argument("--generations", type=int, default=4, help="Generations after the seed trials")
    for key, default in (("seed-count", 4), ("population", 8), ("mutations", 2), ("crossovers", 4),
                         ("batch-size", 4), ("proof-tokens", 384), ("program-tokens", 256), ("features-per-layer", 4)):
        parser.add_argument(f"--{key}", type=int, default=default)
    parser.add_argument("--temperature", type=float, default=0.55)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--verify-workers", type=int, default=2, help="Concurrent Lean jobs (0 for serial verification)")
    parser.add_argument("--require-bf16", action="store_true", help="Reject a quantized or non-BF16 checkpoint")
    parser.add_argument("--record-tokens", action="store_true", help="Save writer and prover token IDs for parity checks")
    parser.add_argument("--no-robustness", dest="robustness", action="store_false")
    args = parser.parse_args(argv)
    cfg = {key: vars(args)[key] for key in ("seed_count", "population", "mutations", "crossovers", "batch_size",
                                           "proof_tokens", "program_tokens", "features_per_layer", "temperature",
                                           "seed", "robustness")}
    if args.generations < 0 or args.seed_count < 2 or args.population < 2 or min(args.mutations, args.crossovers, args.verify_workers) < 0:
        parser.error("Require a nonnegative generation/operator count and at least two seeds and survivors")
    if (args.mutations + args.crossovers < 1 or not 0 < args.temperature or not math.isfinite(args.temperature)
            or min(args.batch_size, args.proof_tokens, args.program_tokens, args.features_per_layer) < 1):
        parser.error("Require a positive temperature, proposal count, batch size, token budget, and feature count")
    defaults, _ = model_settings([])
    cfg["layers"] = defaults["instructions"]["layers"]
    if args.record_tokens:
        cfg["record_tokens"] = True
    args.model = args.model or defaults["model_path"]
    statements = {}
    for file in args.statement_file:
        statement = statement_of(file.read_text(encoding="utf-8"))
        match = re.fullmatch(r"\s*theorem\s+(\S+)[\s\S]*:= by", statement)
        if not match or match[1] in statements:
            parser.error(f"Expected a single theorem with a unique name ending in ':= by' in {file}")
        statements[match[1]] = statement.strip()
    run(args, statements, cfg)


if __name__ == "__main__":
    main()
