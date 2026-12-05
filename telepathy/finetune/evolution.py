"""Evolve cached steering programs with a frozen writer and solver."""

import argparse
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager
import fcntl
from functools import lru_cache
import hashlib
from importlib.metadata import version
from itertools import zip_longest
import json
import math
from pathlib import Path
import platform
import random
import shutil

import numpy as np
import yaml

from ..instructions.features import (
    FEATURE_VERSION, GRID_ROLE_FEATURE_VERSION, SPAN_FEATURE_VERSION,
    discover_grid_role_panel, discover_grid_roles, discover_spans, discover_theorem,
)
from ..instructions.table import load_table, save_table
from ..programs.grade import line_diff, proof_delta, proof_key
from ..programs.tokens import SUFFIX
from ..programs.vector import compile_program
from ..setup.log import log
from ..tasks.arc import task as arc
from ..tasks.arc.panel import practice_puzzles, summarize as summarize_arc_panel, summarize_logprob
from .evolution_config import DEFAULT_PROMPTS, resolve_pipeline
from .program_search import (
    DIFF_PREFIX, apply_source_diff, changed_lines, conditional_candidates, instruction_mutations,
    submitted_program, validate_submission,
)
from .proof_execution import CAP, Problem, load_statements, run_proof
from .rollout import generate_rollouts, score_target_tokens
from .theorem_cache import TheoremCache, atomic_trace, file_digest
from .verify import HEADER, ROOT, VERIFIER_VERSION


STRENGTH_SCALES = (0.8, 1.2)
PROOF_WRAPPERS = {"have", "let", "show", "exact", "refine", "refine'"}
SEARCH_VERSION = 7
FITNESS_VERSION = 4
UNCHANGED_PROOF_COST = 0.05
ARC_DIVERSITY_ALERT_ROUNDS = 3


def initial_problem(name, statement, table_path, baseline):
    return dict(id=name, statement=statement, feature_table=str(table_path), baseline=baseline,
                individuals={}, generations=[])


def fitness_components(row, writes):
    if row["error"]:
        return {"execution_error": -1.0}
    result = row.get("result", {})
    if "demonstration_logprob" in result:
        return {"target_logprob_gain": result["demonstration_logprob"]["gain"]}
    panel = result.get("panel")
    if panel is not None:
        if "logprob_gain" in panel:
            return {"logprob_gain": panel["logprob_gain"]}
        return {"net_exact": panel["net_exact"], "partial_gain": panel["partial_gain"]}
    executed_lines = set(row["write_lines"])
    inactive = sum(op.line not in executed_lines for op in writes)
    reward_key = "solved" if "result" in row else "lean_verified"
    components = {reward_key: float(row["passed"]), "inactive_writes": -0.025 * min(4, inactive)}
    if not row["passed"] and "demonstration_accuracy" in row.get("result", {}):
        components["demonstration_accuracy"] = row["result"]["demonstration_accuracy"]
    return components


def reasoning_route(family):
    return " · ".join(sorted({part for part in family if part.split(":", 1)[-1] not in PROOF_WRAPPERS}))


def result_of(record):
    """Read a task result, adapting historical Lean rows and trace entries."""
    if "result" in record:
        return record["result"]
    legacy = record["lean"] if isinstance(record.get("lean"), dict) else record
    return dict(passed=legacy.get("passed"), output=legacy.get("proof", ""),
                diagnostic=legacy.get("diagnostic", legacy.get("lean", "")),
                state=" ".join(proof_key(legacy)) if "proof" in legacy else "",
                route=legacy.get("route", reasoning_route(legacy.get("family", ()))))


def individual(source, row, bank, robust, unchanged_writes=0, unchanged_proof_cost=UNCHANGED_PROOF_COST,
               *, novelty_reward=0.0, reasoning_reward=0.0):
    writes = compile_program(source, bank)
    components = fitness_components(row, writes)
    generic = "result" in row
    if "demonstration_logprob" not in row.get("result", {}):
        if unchanged_writes and unchanged_proof_cost and "panel" not in row.get("result", {}):
            components["unchanged_state" if generic else "unchanged_proof"] = -unchanged_proof_cost * unchanged_writes
        if robust:
            components["strength_robustness"] = 0.25
        if novelty_reward:
            components["state_novelty" if generic else "proof_novelty"] = novelty_reward
        if reasoning_reward:
            components["reasoning_diversity"] = reasoning_reward
    active = set(row["write_lines"])
    result = result_of(row)
    entry = dict(source=source, fitness=sum(components.values()), components=components, error=row["error"],
                 active_writes=sorted(active), active_features=sorted({op.name for op in writes if op.line in active}))
    if "activation_coverage" in row:
        entry["activation_coverage"] = row["activation_coverage"]
        entry["compiled_write_count"] = len(writes)
    if generic:
        entry["result"] = result
    else:
        entry["lean"] = dict(passed=result["passed"], proof=result["output"], diagnostic=result["diagnostic"],
                             route=result["route"])
    return entry


def rank(entry, *, grid_first=False):
    result = result_of(entry)
    if "staged_fitness" in entry:
        score = entry["staged_fitness"]
        return result["passed"], score["cell_gain"], score["changed"], entry["fitness"], len(entry["active_writes"])
    if "panel" in result:
        panel = result["panel"]
        if "logprob_gain" in panel:
            return panel["logprob_gain"], len(entry["active_writes"])
        return panel["net_exact"], panel["partial_gain"], len(entry["active_writes"])
    if "demonstration_logprob" in result:
        if grid_first:
            return result["passed"], result["demonstration_accuracy"], entry["fitness"], len(entry["active_writes"])
        return entry["fitness"], result["passed"], result["demonstration_accuracy"], len(entry["active_writes"])
    if "demonstration_accuracy" in result:
        return result["passed"], result["demonstration_accuracy"], entry["fitness"], len(entry["active_writes"])
    return (result["passed"], entry["fitness"], len(entry["active_writes"]))


def state_novelty(state, references, embed):
    """Bound cosine distance to the closest reference using unit embeddings."""
    references = {reference for reference in references if reference}
    if not state or not references or state in references:
        return 0.0
    vector = embed(state)
    similarity = max(float(np.dot(vector, embed(reference))) for reference in references)
    return max(0.0, min(1.0, 1.0 - similarity))


proof_novelty = state_novelty  # Historical name used by callers.


def staged_grid_fitness(entry, baseline):
    result, reference = result_of(entry), result_of(baseline)
    return {
        "changed": bool(not entry["error"] and entry["active_writes"] and result["state"]
                        and result["state"] != reference["state"]),
        "cell_gain": result.get("demonstration_accuracy", 0.0) - reference.get("demonstration_accuracy", 0.0),
    }


def survivors(cache, keys, width, *, grid_first=False, exploration_slots=0):
    ordered = sorted((key for key in keys if not cache[key]["error"]),
                     key=lambda key: rank(cache[key], grid_first=grid_first), reverse=True)
    if not exploration_slots or width < 2 or not ordered:
        return ordered[:width]
    # Keep the top-ranked program and reserve at most two other slots for distinct
    # output changes that did not improve accuracy over the unsteered baseline.
    explored = {result_of(cache[ordered[0]])["state"]}
    reserved = set()
    for key in ordered[1:]:
        result = result_of(cache[key])
        score = cache[key].get("staged_fitness", {})
        if score.get("changed") and score["cell_gain"] == 0 and not result["passed"] and result["state"] not in explored:
            reserved.add(key)
            explored.add(result["state"])
            if len(reserved) >= min(exploration_slots, width - 1):
                break
    ranked = [key for key in ordered if key not in reserved][:width - len(reserved)]
    chosen = set(ranked) | reserved
    return [key for key in ordered if key in chosen]


def choose_partner(cache, population, starter, rng, *, grid_first=False):
    ranked = sorted((key for key in population if key != starter),
                    key=lambda key: rank(cache[key], grid_first=grid_first), reverse=True)
    return rng.choices(ranked, weights=[1 / (i + 1) for i in range(len(ranked))])[0] if ranked else None


def prompt_ids(writer, statement, bank, parent=None, partner=None, *, proof_chars=600, diagnostic_chars=450,
               feature_labels=None, prompts=DEFAULT_PROMPTS):
    def describe(name, entry):
        result = result_of(entry)
        if "logprob_gain" in result.get("panel", {}):
            verdict = "improved" if result["passed"] else "no improvement"
        else:
            verdict = "verified" if result["passed"] else "rejected"
        return prompts.get("feedback", DEFAULT_PROMPTS["feedback"]).format(
            name=name, source=entry["source"], output=result["output"][:proof_chars],
            verdict=verdict, diagnostic=result["diagnostic"][:diagnostic_chars])

    if parent is None:
        programs = ""
        prefix = "```python\n"
        task = prompts.get("construct", DEFAULT_PROMPTS["construct"])
    elif partner is None:
        programs = describe("A", parent)
        prefix = DIFF_PREFIX
        task = prompts["mutation"]
    else:
        programs = describe("A", parent) + "\n\n" + describe("B", partner)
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


def compare_proposal(problem, parents, source, candidate, active_lines, bank):
    """Compare the applied program and its measured outcome with each reference."""
    cache = problem["individuals"]
    active = set(active_lines)
    changes, unchanged_writes = [], 0
    for key in parents or [None]:
        reference = cache[key] if key is not None else {"source": "", **problem["baseline"]}
        changed = changed_lines(reference["source"], source, bank)
        if "result" in candidate:
            before, after = result_of(reference), result_of(candidate)
            same_state = (before["state"] == after["state"]) if before["state"] and after["state"] else None
            delta = dict(output_diff=line_diff(before["output"], after["output"]),
                         changed_state=None if same_state is None else not same_state,
                         passed_before=before["passed"], passed_after=after["passed"])
            unchanged = same_state is True and before["route"] == after["route"]
        else:
            delta = proof_delta(reference if key is None else reference["lean"], candidate)
            unchanged = delta["changed_proof"] is False
        if unchanged:
            unchanged_writes = max(unchanged_writes, len(changed), 1)
        changes.append(dict(
            reference=key, program_diff=line_diff(reference["source"], source),
            changed_active_writes=len(active.intersection(changed)),
            **delta,
        ))
    return changes, unchanged_writes


def arc_diversity(problem, proposals):
    entries = problem["individuals"]
    new_ids = {proposal["child"] for proposal in proposals if proposal["status"] == "evaluated"}
    grids = {key: entry["result"]["state"] for key, entry in entries.items()
             if not entry["error"] and entry["result"]["state"]}
    current = {grids[key] for key in new_ids & grids.keys()}
    earlier = {grid for key, grid in grids.items() if key not in new_ids}
    new_grids = current - earlier
    previous = problem["generations"][-1].get("diversity", {}) if problem["generations"] else {}
    program_streak = 0 if new_ids else previous.get("rounds_without_new_programs", 0) + 1
    grid_streak = 0 if new_grids else previous.get("rounds_without_new_grids", 0) + 1
    alerts = [f"no_new_{kind}" for kind, streak in (("programs", program_streak), ("grids", grid_streak))
              if streak >= ARC_DIVERSITY_ALERT_ROUNDS]
    return dict(new_programs=len(new_ids), distinct_grids=len(current), new_distinct_grids=len(new_grids),
                total_distinct_grids=len(earlier | current), rounds_without_new_programs=program_streak,
                rounds_without_new_grids=grid_streak, alerts=alerts,
                duplicate_proposals=sum(proposal["status"] == "cached" for proposal in proposals))


def generation_work(problem, bank, writer, cfg, rng, *, embed=None):
    """Build one generation, yielding complete evaluation batches to the runner."""
    cache = problem["individuals"]
    baseline = problem["baseline"]
    verified_routes = {result_of(entry)["route"] for entry in cache.values()
                       if result_of(entry)["passed"] and not entry["error"]}
    if baseline.get("passed") and not baseline.get("error"):
        verified_routes.add(result_of(baseline)["route"])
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

    requests = []
    constructs_programs = cfg.get("task") == "arc"
    task_operators = cfg.get("puzzle_metric") == "target_logprob_gain"
    context = dict(proof_chars=cfg.get("proof_context_chars", 600),
                   diagnostic_chars=cfg.get("diagnostic_context_chars", 450),
                   feature_labels=problem.get("feature_labels"),
                   prompts=cfg.get("prompts", DEFAULT_PROMPTS))
    if previous is None and problem.get("seed_programs"):
        for source in problem["seed_programs"]:
            propose(source, "edit_seed", [])
    elif starter is None and constructs_programs:
        prompt = prompt_ids(writer, problem["statement"], bank, **context)
        requests = [("construct", [], prompt)] * (cfg["mutations"] + cfg["crossovers"])
    elif starter is None:
        for name in bank:
            source = submitted_program(f"write({name!r}, 1.0)", bank)
            if source is not None and source not in by_source:
                propose(source, "instruction_trial", [])
                if len(proposals) == cfg["seed_count"]:
                    break
    else:
        partner = choose_partner(cache, pool, starter, rng, grid_first=cfg.get("grid_first", False))
        if partner is None and constructs_programs:
            if cfg["crossovers"]:
                prompt = prompt_ids(writer, problem["statement"], bank, **context)
                requests += [("construct", [], prompt)] * cfg["crossovers"]
        elif partner is None:
            for name in bank:
                source = submitted_program(f"write({name!r}, 1.0)", bank)
                if source is not None and source not in by_source:
                    propose(source, "instruction_trial", [])
                    break
        if cfg["mutations"] and task_operators:
            children = list(instruction_mutations(cache[starter]["source"], bank, by_source, rng, cfg["mutations"]))
            for source in children:
                propose(source, "mutation", [starter])
            for _ in range(cfg["mutations"] - len(children)):
                propose(None, "mutation", [starter], "No unused valid single-instruction mutation")
        elif cfg["mutations"]:
            mutation = prompt_ids(writer, problem["statement"], bank, cache[starter], **context)
            requests += [("mutation", [starter], mutation)] * cfg["mutations"]
        if partner is not None and cfg["crossovers"]:
            remaining = cfg["crossovers"]
            limit = remaining if task_operators else min(cfg.get("conditional_crossovers", 0), remaining)
            if limit:
                candidates = conditional_candidates(cache[starter]["source"], cache[partner]["source"],
                                                    bank, by_source, rng, limit)
                for source in candidates:
                    propose(source, "crossover", [starter, partner])
                    proposals[-1]["mode"] = "conditional"
                    remaining -= 1
            if remaining and task_operators:
                for _ in range(remaining):
                    propose(None, "crossover", [starter, partner], "No unused valid conditional crossover")
            elif remaining:
                crossover = prompt_ids(writer, problem["statement"], bank, cache[starter], cache[partner], **context)
                requests += [("crossover", [starter, partner], crossover)] * remaining
    batch_size = cfg.get("batch_size", 1)
    for offset in range(0, len(requests), batch_size):
        batch = requests[offset:offset + batch_size]
        options = {"record_tokens": True} if cfg.get("record_tokens") else {}
        replies = writer.generate_batch([ids for _, _, ids in batch], cfg["program_tokens"], cfg["temperature"], **options)
        for (operator, parents, _), (reply, _, *token_ids) in zip(batch, replies, strict=True):
            error = None
            if operator == "mutation":
                reply = reply if reply.lstrip().startswith((DIFF_PREFIX, "```")) else DIFF_PREFIX + reply
                patched = apply_source_diff(cache[starter]["source"], reply)
                source, error = (validate_submission(patched, bank) if patched is not None else
                                 (None, "SEARCH/REPLACE patch did not match its parent"))
            else:
                reply = reply.strip()
                code = reply if reply.startswith("```") else reply.removesuffix("```")
                source, error = validate_submission(code, bank)
                if source is not None and operator == "crossover":
                    a, b = (set(cache[key]["active_features"]) for key in parents)
                    if a and b and a.isdisjoint(b):
                        targets = {op.name for op in compile_program(source, bank)}
                        if not (targets & a and targets & b):
                            source = None
                            error = "The crossover dropped all write targets from one parent."
            propose(source, operator, parents, error)
            if source is None and constructs_programs:
                proposals[-1]["writer_reply"] = reply
            if token_ids:
                proposals[-1]["token_ids"] = token_ids[0]

    if cfg.get("try_unused_instructions"):
        wasted_slots = [i for i, event in enumerate(proposals, 1) if event["status"] in {"invalid", "cached"}]
        if wasted_slots:
            tried = {op.name for source in by_source for op in compile_program(source, bank)}
            strengths = [(name, 1.0) for name in bank if name not in tried]
            strengths += [(name, strength) for strength in (-1.0, 0.5, -0.5, 1.0) for name in bank]
            trials = (f"write({name!r}, {strength})" for name, strength in dict.fromkeys(strengths))
            fresh = (source for source in trials if source not in by_source)
            for index, source in zip(wasted_slots, fresh):
                propose(source, "instruction_trial", [])
                proposals[-1]["replaces_proposal"] = index

    rows = (yield list(pending), None) if pending else []
    evaluated = list(zip(pending.items(), rows, strict=True))
    # A verified but inactive program is not evidence of steering robustness.
    passing = [source for ((source, _), row) in evaluated if row["passed"] and row["write_lines"]]
    probes = [(source, scale) for source in passing for scale in STRENGTH_SCALES] if cfg["robustness"] else []
    checks = (yield [source for source, _ in probes], [scale for _, scale in probes]) if probes else []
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
                route = result_of(row)["route"]
                if route and route not in verified_routes:
                    reasoning_reward = cfg.get("reasoning_diversity_weight", 0.0)
                    verified_routes.add(route)
            elif not solved and embed is not None:
                references = [baseline, *(cache[parent] for parent in proposal["parents"])]
                novelty_reward = cfg["novelty_weight"] * state_novelty(
                    result_of(row)["state"], (result_of(ref)["state"] for ref in references), embed)
        entry = individual(source, row, bank, source in stable, unchanged_writes,
                           cfg.get("unchanged_proof_cost", UNCHANGED_PROOF_COST),
                           novelty_reward=novelty_reward, reasoning_reward=reasoning_reward)
        if cfg.get("staged_fitness"):
            entry["staged_fitness"] = staged_grid_fitness(entry, baseline)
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
                problem, proposal["parents"], child["source"], child.get("lean", child), child["active_writes"], bank)
    generation = dict(number=len(problem["generations"]), starter=starter, proposals=proposals,
                      survivors=survivors(cache, next_pool, cfg["population"], grid_first=cfg.get("grid_first", False),
                                          exploration_slots=cfg.get("staged_exploration_slots", 0)),
                      robustness_checks=len(probes))
    if cfg.get("puzzle_metric") == "target_logprob_gain":
        generation["diversity"] = arc_diversity(problem, proposals)
    problem["generations"].append(generation)
    return generation


def schedule(jobs, generate, verify, workers):
    """Overlap independent verification with GPU work while retaining whole evaluation batches."""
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
    with ThreadPoolExecutor(max_workers=workers) as verifier:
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
            pending[verifier.submit(verify, name, generate(name, codes, scales))] = (name, work)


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


def require_bf16(live, mx):
    quantized = any(type(module).__name__.startswith("Quantized") for _, module in live.model.named_modules())
    if quantized or live.model.model.embed_tokens.weight.dtype != mx.bfloat16:
        raise ValueError("The frozen checkpoint is not unquantized BF16")


def load_arc_problems(pipeline, *, require_test_outputs=True, selection="statement_files"):
    files = pipeline["theorem_selection"][selection]
    if not files and selection == "statement_files":
        raise ValueError("Set tasks.arc.problem_selection.files or supply --problem-file")
    problems = {}
    for filename in files:
        path = Path(filename).expanduser()
        if path.stem in problems:
            raise ValueError(f"Duplicate ARC puzzle name: {path.stem}")
        problems[path.stem] = arc.load_problem(path, require_test_outputs=require_test_outputs)
    return problems


def run_arc_baseline(pipeline, fields):
    problems = load_arc_problems(pipeline)

    from ..model.live import Live

    model = checkpoint_path(fields["model"], fields["revision"])
    adapter = fields["prover_adapter"]
    live = Live(str(model), str(adapter) if adapter else None)
    if fields["require_bf16"]:
        import mlx.core as mx

        require_bf16(live, mx)
    live.model.freeze()
    live.model.eval()
    template = pipeline["prompts"]["prover"]
    generation = pipeline["steered_proof_generation"]
    budgets = {name: arc.output_budget(problem, generation["proof_tokens"], generation["tokens_per_test_grid"])
               for name, problem in problems.items()}
    prefix = generation["reply_prefix"]
    if not prefix:
        return {name: arc.attempt(live, problem, template, budgets[name]) for name, problem in problems.items()}
    results = {}
    for name, puzzle in problems.items():
        problem = arc.SteeringProblem(live, name, puzzle, template, prefix)
        row = run_proof(live, problem, {}, None, budgets[name])
        problem.verify([row])
        result = row["result"]
        results[name] = dict(passed=result["passed"], reply=result["output"], diagnostic=result["diagnostic"])
    return results


def run_arc_grid_programs(pipeline, fields, cfg):
    import mlx.core as mx
    from ..model.live import Live
    from ..tasks.arc.grid_search import search

    puzzles = load_arc_problems(pipeline, require_test_outputs=False)
    visible = {
        name: {"train": puzzle["train"], "test": [{"input": pair["input"]} for pair in puzzle["test"]]}
        for name, puzzle in puzzles.items()
    }
    model = checkpoint_path(fields["model"], fields["revision"])
    out = fields["out"]
    out.mkdir(parents=True, exist_ok=True)
    path = out / "evolution.json"
    generation = fields["generations"]
    prediction_path = out / f"predictions-generation-{generation}.json"
    if fields["prover_adapter"] or fields["writer_adapter"]:
        raise ValueError("Grid program search requires a base model without adapters")
    manifest = dict(config=cfg, model=fields["model"], checkpoint=str(model), pipeline=pipeline,
                    grid_search_version=1, statements={
                        name: hashlib.sha256(arc.prompt_input(puzzle).encode()).hexdigest()
                        for name, puzzle in visible.items()
                    })

    with lock_run(out):
        trace = json.loads(path.read_text()) if path.exists() else dict(version=1, manifest=manifest, problems=[])
        if trace["manifest"] != manifest:
            raise ValueError("Grid search inputs or settings changed. Use a new output directory.")
        if prediction_path.exists():
            predictions = json.loads(prediction_path.read_text())
        else:
            live = Live(str(model))
            if fields["require_bf16"]:
                require_bf16(live, mx)
            live.model.freeze()
            live.model.eval()
            round_number = len(trace["problems"][0]["generations"]) if trace["problems"] else 0

            def generate(prompts, tokens, temperature):
                width = cfg["batch_size"]
                for offset in range(0, len(prompts), width):
                    ids = [live.view([{"role": "user", "content": prompt}], think=False).ids
                           for prompt in prompts[offset:offset + width]]
                    for reply, _ in live.generate_batch(ids, tokens, temperature):
                        yield reply

            def propose(prompts):
                mx.random.seed(random.Random(f"{cfg['seed']}:{round_number}").randrange(2**32))
                return generate(prompts, cfg["program_tokens"], cfg["temperature"])

            def checkpoint(records, number):
                nonlocal round_number
                trace["problems"] = records
                atomic_trace(path, trace)
                round_number = number + 1
                log(f"ARC grid programs · generation {number} · {len(records)} puzzles · {path}")

            _, predictions = search(visible, propose, prompt=cfg["prompts"]["grid_program"], generations=generation,
                                    mutations=cfg["mutations"], crossovers=cfg["crossovers"],
                                    population=cfg["population"], checkpoint=checkpoint, completed=trace["problems"])
            baseline_groups = {}
            for name, puzzle in visible.items():
                baseline_groups.setdefault(arc_budget(puzzle, cfg), []).append(name)
            for budget, names in baseline_groups.items():
                baseline = [cfg["prompts"]["prover"].format(statement=arc.prompt_input(visible[name])) for name in names]
                for name, reply in zip(names, generate(baseline, budget, 0.0), strict=True):
                    predictions[name]["baseline"] = reply
            atomic_trace(prediction_path, predictions)

        scores = {}
        for name, row in predictions.items():
            puzzle = puzzles[name]
            if all("output" in pair for pair in puzzle["test"]):
                scores[name] = dict(grid=arc.grade(json.dumps(row["outputs"]), puzzle)["passed"],
                                    baseline=arc.grade(row["baseline"], puzzle)["passed"])
        trace["test_evaluation"] = dict(
            generation=generation, predictions=prediction_path.name, total=len(scores), problems=scores,
            grid_solved=sum(row["grid"] for row in scores.values()),
            baseline_solved=sum(row["baseline"] for row in scores.values()),
        )
        atomic_trace(path, trace)
        summary = trace["test_evaluation"]
        log(f"Final test: {summary['grid_solved']}/{len(scores)} solved by grid programs, "
            f"{summary['baseline_solved']}/{len(scores)} by direct Qwen; {len(predictions)} predictions")


PROMPT_EXTRACTORS = {
    "theorem_spans": SPAN_FEATURE_VERSION,
    "grid_role_contrasts": GRID_ROLE_FEATURE_VERSION,
}


def feature_version(cfg):
    return PROMPT_EXTRACTORS.get(cfg.get("feature_method"), FEATURE_VERSION)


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
    if cfg.get("task") == "arc":
        evaluator = dict(task="arc", verifier_version=arc.VERIFIER_VERSION)
    else:
        lean = {name: file_digest(Path(ROOT) / name)
                for name in ("lean-toolchain", "lake-manifest.json", "lakefile.lean", "lakefile.toml")
                if (Path(ROOT) / name).is_file()}
        evaluator = dict(verifier_version=VERIFIER_VERSION, lean_root=str(Path(ROOT).resolve()), lean=lean)
    device = mx.device_info()
    feature_limit = "max_spans" if cfg.get("feature_method") in PROMPT_EXTRACTORS else "features_per_layer"
    settings = {key: cfg[key] for key in ("layers", feature_limit, "proof_tokens", "batch_size", "robustness")}
    settings["record_tokens"] = cfg.get("record_tokens", False)
    settings["novelty_weight"] = cfg.get("novelty_weight", 0.0)
    settings["reasoning_diversity_weight"] = cfg.get("reasoning_diversity_weight", 0.0)
    if cfg.get("task") == "arc":
        settings["program_construction"] = "generation_budget"
        if cfg.get("fitness_scope") != "panel":
            settings["activation_coverage_version"] = 1
        if "tokens_per_test_grid" in cfg:
            settings["tokens_per_test_grid"] = cfg["tokens_per_test_grid"]
        if cfg.get("demonstration_partial_credit"):
            settings["demonstration_partial_credit"] = True
            settings["demonstration_fitness_version"] = 2
        if cfg.get("puzzle_metric"):
            settings["puzzle_metric"] = cfg["puzzle_metric"]
            settings["puzzle_operator_version"] = 1
        if cfg.get("arc_instruction_bank") == "random":
            settings["random_instruction_seed"] = cfg["seed"]
    return dict(model=str(model), weights=weights, model_metadata=metadata, adapter=adapter,
                evaluation=settings, fitness_version=FITNESS_VERSION,
                feature_version=feature_version(cfg), prompt=prover_prompt + cfg.get("reply_prefix", SUFFIX),
                cap=CAP, strength_scales=list(STRENGTH_SCALES),
                unchanged_proof_cost=cfg.get("unchanged_proof_cost", UNCHANGED_PROOF_COST),
                backend=[platform.system(), platform.machine(), str(mx.default_device()), version("mlx"), version("mlx-lm"),
                         {key: device[key] for key in ("device_name", "architecture", "name") if key in device}],
                **evaluator)


def seed_bank(prover, problem, baseline, cfg):
    bank, activation = discover_theorem(prover, problem, baseline["proof_token_ids"], cfg["layers"],
                                        cfg["features_per_layer"])
    # Interleave layers so that the initial writes test different points in the model.
    layers = [[name for name in sorted(bank, key=lambda key: -abs(activation[key])) if bank[name][0] == layer]
              for layer in cfg["layers"]]
    return {name: bank[name] for row in zip_longest(*layers) for name in row if name is not None}


def materialize_span_table(root, prover, problem, cfg, evaluator, destination):
    scope = {key: evaluator[key] for key in ("model", "weights", "model_metadata", "adapter",
                                             "feature_version", "backend", "prompt")}
    scope.update(layers=cfg["layers"], max_spans=cfg["max_spans"])
    options = {}
    if cfg["feature_method"] == "grid_role_contrasts":
        discover = discover_grid_roles
        if cfg.get("arc_instruction_bank") == "random":
            scope["random_instruction_seed"] = cfg["seed"]
            digest = hashlib.sha256(f"{cfg['seed']}:{problem.statement}".encode()).digest()
            options["control_rng"] = np.random.default_rng(int.from_bytes(digest, "big"))
        cache = TheoremCache(root / "grid-role-features", problem.statement, scope)
    else:
        scope["lean"] = evaluator["lean"]
        discover = discover_spans
        cache = TheoremCache(root / "span-features", problem.thm, scope)

    def build(path):
        bank, labels = discover(prover, problem, cfg["layers"], cfg["max_spans"], **options)
        if len(bank) < 2:
            raise ValueError(f"The prover produced fewer than two usable features for {problem.name}")
        save_table(bank, path, labels=labels)

    return cache.materialize_table(destination, build)


def arc_budget(puzzle, cfg):
    return arc.output_budget(puzzle, cfg["proof_tokens"], cfg.get("tokens_per_test_grid", 0))


def arc_prediction(row):
    return {key: row[key] for key in ("proof", "error", "proof_tokens", "activation_coverage") if key in row}


def evaluate_arc_test(prover, puzzles, saved, banks, cfg, out, generation):
    """Persist one prediction per strategy before scoring any real test output."""
    path = out / f"predictions-generation-{generation}.json"
    if path.exists():
        predictions = json.loads(path.read_text())
    else:
        predictions = {}
        template = cfg["prompts"]["prover"]
        prefix = cfg["reply_prefix"]
        for name, puzzle in puzzles.items():
            record = saved[name]
            survivors = record["generations"][generation]["survivors"]
            survivor = next((key for key in survivors if cfg.get("puzzle_metric") == "target_logprob_gain"
                             or record["individuals"][key]["active_writes"]), None)
            source = record["individuals"][survivor]["source"] if survivor else None
            inputs = {"train": puzzle["train"], "test": [{"input": pair["input"]} for pair in puzzle["test"]]}
            problem = arc.SteeringProblem(prover, name, inputs, template, prefix)
            budget = arc_budget(inputs, cfg)
            codes = [None, source] if source else [None]
            rows = generate_rollouts(prover, problem, codes, banks[name], budget, cfg["batch_size"],
                                     vectorized=True, measure_activations=True)
            baseline, steered = rows[0], rows[-1]
            predictions[name] = dict(program=survivor, token_budget=budget,
                                     baseline=arc_prediction(baseline), steered=arc_prediction(steered))
        atomic_trace(path, predictions)

    return score_arc_predictions(puzzles, predictions, path, generation)


def score_arc_predictions(puzzles, predictions, path, generation):
    scores = {}
    for name, predictions_for_puzzle in predictions.items():
        if any("output" not in pair for pair in puzzles[name]["test"]):
            continue
        scores[name] = {
            mode: not (reply := predictions_for_puzzle[mode])["error"] and arc.grade(reply["proof"], puzzles[name])["passed"]
            for mode in ("baseline", "steered")
        }
    return dict(generation=generation, predictions=path.name, total=len(scores), problems=scores,
                baseline_solved=sum(row["baseline"] for row in scores.values()),
                steered_solved=sum(row["steered"] for row in scores.values()))


def evaluate_shared_arc_test(prover, puzzles, bank, record, cfg, out, generation):
    path = out / f"predictions-generation-{generation}.json"
    if path.exists():
        predictions = json.loads(path.read_text())
    else:
        individual = next(iter(record["generations"][-1]["survivors"]), None)
        source = record["individuals"][individual]["source"] if individual else None
        predictions = {}
        for name, puzzle in puzzles.items():
            visible = {"train": puzzle["train"], "test": [{"input": pair["input"]} for pair in puzzle["test"]]}
            problem = arc.SteeringProblem(prover, name, visible, cfg["prompts"]["prover"], cfg["reply_prefix"])
            budget = arc_budget(visible, cfg)
            codes = [None, source] if source else [None]
            rows = generate_rollouts(prover, problem, codes, bank, budget, cfg["batch_size"], vectorized=True)
            baseline, steered = rows[0], rows[-1]
            predictions[name] = dict(program=individual, source=source, token_budget=budget,
                                     baseline=arc_prediction(baseline), steered=arc_prediction(steered))
        atomic_trace(path, predictions)
    return score_arc_predictions(puzzles, predictions, path, generation)


def score_arc_target(live, problem, codes, bank, cfg, scales=None):
    prefix = live.tok.encode('{"outputs":[\n', add_special_tokens=False)
    grid = problem.puzzle["test"][0]["output"]
    target = live.tok.encode(json.dumps(grid, separators=(",", ":")), add_special_tokens=False)
    return score_target_tokens(live, problem.ids + prefix, target, codes, bank,
                               problem.first, len(problem.ids), cfg["batch_size"], scales)


def record_arc_target_score(row, score, baseline=None):
    mean = score["logprob"]
    failure = score["error"] or (None if math.isfinite(mean) else "Non-finite grid token score")
    if failure:
        row.update(error=failure, passed=False)
        row["result"].update(passed=False, diagnostic=failure)
        return
    baseline = mean if baseline is None else baseline
    gain = mean - baseline
    result = row["result"]
    result["demonstration_logprob"] = dict(mean=mean, baseline=baseline, gain=gain)
    result["diagnostic"] += f"; target log probability {gain:+.4f} nats/token vs unsteered"


def generate_arc_scored_rollouts(prover, problem, codes, bank, cfg, scales=None):
    rows = generate_rollouts(prover, problem, codes, bank, arc_budget(problem.puzzle, cfg), cfg["batch_size"],
                             vectorized=True, steering_scales=scales,
                             record_tokens=cfg.get("record_tokens", False), measure_activations=True)
    scores = score_arc_target(prover, problem, codes, bank, cfg, scales)
    for row, score in zip(rows, scores, strict=True):
        row["target_score"] = score
    return rows


def verify_arc_scored_rollouts(problem, rows, baseline):
    verified = problem.verify(rows)
    for row in verified:
        score = row.pop("target_score")
        if not row["error"]:
            record_arc_target_score(row, score, baseline)
    return verified


def score_arc_practice(live, problems, codes, bank, cfg, scales=None, baseline=None):
    batches = {name: score_arc_target(live, problem, codes, bank, cfg, scales) for name, problem in problems.items()}
    results = []
    for batch in zip(*batches.values(), strict=True):
        result, error = summarize_logprob(dict(zip(batches, batch, strict=True)), baseline)
        if error:
            result = dict(passed=False, output="", state="", route="", diagnostic=error)
        executed = sorted({line for row in batch for line in row["write_lines"]})
        results.append(dict(result=result, passed=result["passed"], write_lines=executed, error=error))
    return results


def log_practice_guesses(live, puzzles, bank, source, cfg):
    guesses = {}
    for name, puzzle in puzzles.items():
        visible = {"train": puzzle["train"], "test": [{"input": puzzle["test"][0]["input"]}]}
        problem = arc.SteeringProblem(live, name, visible, cfg["prompts"]["prover"], cfg["reply_prefix"])
        prediction, = generate_rollouts(live, problem, [source], bank, arc_budget(visible, cfg),
                                        cfg["batch_size"], vectorized=True)
        score = arc.grade(prediction["proof"], puzzle, measure_cells=True)
        guesses[name] = dict(reply=prediction["proof"], error=prediction["error"],
                             passed=not prediction["error"] and score["passed"],
                             dimensions_correct=not prediction["error"] and score["dimensions_correct"],
                             cell_accuracy=0.0 if prediction["error"] else score["cell_accuracy"])
    return guesses


def run_arc_panel(pipeline, fields, cfg):
    import mlx.core as mx
    from ..model.live import Live

    practice_metric = cfg.get("panel_metric") == "practice_logprob"
    puzzles = load_arc_problems(pipeline, require_test_outputs=not practice_metric)
    evaluation = load_arc_problems(pipeline, require_test_outputs=False, selection="evaluation_files")
    held_out = (load_arc_problems(pipeline, require_test_outputs=False, selection="practice_log_files")
                if practice_metric else {})
    visible_inputs = {arc.prompt_input(puzzle) for puzzle in (*puzzles.values(), *held_out.values())}
    if (puzzles.keys() | held_out.keys()) & evaluation.keys() or any(
        arc.prompt_input(puzzle) in visible_inputs for puzzle in evaluation.values()
    ):
        raise ValueError("ARC search and final evaluation must use disjoint puzzles")
    if practice_metric:
        puzzles, held_out = practice_puzzles(puzzles, held_out)
    if fields["prover_adapter"] or fields["writer_adapter"]:
        raise ValueError("ARC panel steering requires a base model without adapters")
    model = checkpoint_path(fields["model"], fields["revision"])
    out = fields["out"]
    out.mkdir(parents=True, exist_ok=True)
    path = out / "evolution.json"
    destination = out / "panel-instructions.npz"
    manifest = dict(config=cfg, model=fields["model"], checkpoint=str(model), pipeline=pipeline,
                    panel_search_version=1, evaluator=cache_scope(model, None, cfg), statements={
                        name: hashlib.sha256(json.dumps(puzzle, sort_keys=True).encode()).hexdigest()
                        for name, puzzle in puzzles.items()
                    }, evaluation={
                        name: hashlib.sha256(arc.prompt_input(puzzle).encode()).hexdigest()
                        for name, puzzle in evaluation.items()
                    })
    if practice_metric:
        manifest["practice_log"] = {name: hashlib.sha256(json.dumps(puzzle, sort_keys=True).encode()).hexdigest()
                                    for name, puzzle in held_out.items()}
    generations = fields["generations"]
    with lock_run(out):
        trace = json.loads(path.read_text()) if path.exists() else dict(version=1, manifest=manifest, problems=[])
        if trace["manifest"] != manifest:
            raise ValueError("ARC panel inputs or settings changed. Use a new output directory.")
        if not path.exists():
            if destination.exists():
                raise ValueError("The shared instruction bank has no run manifest. Use a new output directory.")
            atomic_trace(path, trace)
        record = trace["problems"][0] if trace["problems"] else None
        if record and len(record["generations"]) > generations and (not evaluation or "test_evaluation" in trace):
            log(f"ARC panel search already complete: {path}")
            return

        live = Live(str(model))
        if fields["require_bf16"]:
            require_bf16(live, mx)
        live.model.freeze()
        live.model.eval()
        prompt = cfg["prompts"]["prover"]
        prefix = cfg["reply_prefix"]
        problems = {name: arc.SteeringProblem(live, name, puzzle, prompt, prefix, measure_cells=True)
                    for name, puzzle in puzzles.items()}
        budgets = {name: arc_budget(puzzle, cfg) for name, puzzle in puzzles.items()}
        if record is None:
            if not destination.exists():
                extraction = [
                    arc.SteeringProblem(live, name, {"train": puzzle["train"], "test": []}, prompt, prefix)
                    for name, puzzle in puzzles.items()
                ]
                bank, labels = discover_grid_role_panel(live, extraction, cfg["layers"], cfg["max_spans"])
                if len(bank) < 2:
                    raise ValueError("The ARC panel produced fewer than two usable instructions")
                pending = out / "panel-instructions.pending.npz"
                save_table(bank, pending, labels=labels)
                pending.replace(destination)
            bank, labels = load_table(destination, with_labels=True)
            if practice_metric:
                score, = score_arc_practice(live, problems, [None], {}, cfg)
                if score["error"]:
                    raise ValueError(score["error"])
                baseline = score["result"]
            else:
                baselines = {name: problem.verify([run_proof(live, problem, {}, None, budgets[name])])[0]
                             for name, problem in problems.items()}
                baseline = summarize_arc_panel(baselines)
            statement = cfg["prompts"]["panel_context"].format(size=len(problems))
            record = initial_problem("arc-panel", statement, destination.name, dict(result=baseline, passed=False))
            record["feature_labels"] = labels
            trace["problems"] = [record]
            atomic_trace(path, trace)
            log(f"Extracted {len(bank)} shared instructions from {len(problems)} ARC puzzles · {path}")
        else:
            bank = load_table(destination)
        baseline_stats = record["baseline"]["result"]["panel"]

        def evaluate(codes, scales=None):
            if practice_metric:
                return score_arc_practice(live, problems, codes, bank, cfg, scales, baseline_stats)
            batches = {
                name: problem.verify(generate_rollouts(live, problem, codes, bank, budgets[name],
                                                       cfg["batch_size"], vectorized=True, steering_scales=scales))
                for name, problem in problems.items()
            }
            results = []
            for batch in zip(*batches.values(), strict=True):
                result = summarize_arc_panel(dict(zip(batches, batch, strict=True)), baseline_stats)
                executed = sorted({line for row in batch for line in row["write_lines"]})
                error = "Steering failed on every puzzle" if all(row["error"] for row in batch) else None
                results.append(dict(result=result, passed=result["passed"], write_lines=executed, error=error))
            return results

        for number in range(len(record["generations"]), generations + 1):
            rng = random.Random(f"{cfg['seed']}:arc-panel:{number}")
            mx.random.seed(rng.randrange(2**32))
            generation = advance(record, bank, live, evaluate, cfg, rng)
            winner = next(iter(generation["survivors"]), None)
            if practice_metric:
                if "practice_baseline" not in trace:
                    trace["practice_baseline"] = log_practice_guesses(live, held_out, {}, None, cfg)
                guesses = next((item["practice_guesses"]["guesses"] for item in reversed(record["generations"][:-1])
                                if item["practice_guesses"]["program"] == winner), None)
                if guesses is None:
                    if winner:
                        source = record["individuals"][winner]["source"]
                        guesses = log_practice_guesses(live, held_out, bank, source, cfg)
                    else:
                        guesses = trace["practice_baseline"]
                generation["practice_guesses"] = dict(program=winner, guesses=guesses)
                cells = sum(row["cell_accuracy"] for row in guesses.values()) / len(guesses)
                dimensions = sum(row["dimensions_correct"] for row in guesses.values())
                log(f"Generation {number} held-out practice · {cells:.1%} cells · {dimensions}/{len(guesses)} dimensions correct")
            atomic_trace(path, trace)
            result = record["individuals"][winner]["result"]["diagnostic"] if winner else "no valid program"
            log(f"ARC panel generation {number} · {result} · {path}")
        if evaluation:
            trace["test_evaluation"] = evaluate_shared_arc_test(live, evaluation, bank, record, cfg, out, generations)
            atomic_trace(path, trace)
            final = trace["test_evaluation"]
            log(f"Frozen program · {final['steered_solved']}/{final['total']} solved with steering, "
                f"{final['baseline_solved']}/{final['total']} unsteered")


def run(args, statements, cfg):
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    path = out / "evolution.json"
    model = checkpoint_path(args.model, getattr(args, "revision", None))
    is_arc = cfg.get("task") == "arc"
    target_fitness = is_arc and cfg.get("puzzle_metric") == "target_logprob_gain"
    demonstration_credit = is_arc and (target_fitness or cfg.get("demonstration_partial_credit", False))
    test_puzzles = statements if demonstration_credit else None
    if test_puzzles is not None:
        statements = {name: arc.demonstration_fold(puzzle) for name, puzzle in test_puzzles.items()}
    identities = ({name: hashlib.sha256(json.dumps(puzzle, sort_keys=True).encode()).hexdigest()
                   for name, puzzle in statements.items()} if is_arc else statements)
    manifest = dict(search_version=SEARCH_VERSION, config=cfg, model=args.model, prover=adapter_digest(args.prover_adapter),
                    writer=adapter_digest(args.writer_adapter), features=feature_version(cfg),
                    verifier=arc.VERIFIER_VERSION if is_arc else VERIFIER_VERSION, statements=identities)
    if test_puzzles is not None:
        manifest["test_inputs"] = {name: hashlib.sha256(arc.prompt_input(puzzle).encode()).hexdigest()
                                   for name, puzzle in test_puzzles.items()}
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
        archives = {name: TheoremCache(args.cache_dir, identity, scope) for name, identity in identities.items()}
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
        search_complete = all(name in saved and len(saved[name]["generations"]) > args.generations
                              for name in statements)
        final_scored = trace.get("test_evaluation", {}).get("generation") == args.generations
        if search_complete and (test_puzzles is None or final_scored):
            log(f"Search already complete: {path}")
            return
        import mlx.core as mx
        from ..model.live import Live

        prover = Live(str(model), str(args.prover_adapter) if args.prover_adapter else None)
        embed = lru_cache(maxsize=512)(prover.embed_text) if cfg.get("novelty_weight", 0.0) and not target_fitness else None
        writer = prover if manifest["prover"] == manifest["writer"] else Live(
            str(model), str(args.writer_adapter) if args.writer_adapter else None)
        for live in dict.fromkeys((prover, writer)):
            if args.require_bf16:
                require_bf16(live, mx)
            live.model.freeze()
            live.model.eval()
        if args.require_bf16:
            log(f"Loaded unquantized BF16 checkpoints on {mx.default_device()}")
        problems, banks, verdict_caches = {}, {}, {}
        span_features = cfg.get("feature_method") in PROMPT_EXTRACTORS
        template = cfg.get("prompts", DEFAULT_PROMPTS)["prover"]
        prefix = cfg.get("reply_prefix", SUFFIX)
        for name, statement in statements.items():
            problem = (arc.SteeringProblem(prover, name, statement, template, prefix,
                                           demonstration_credit=demonstration_credit) if is_arc
                       else Problem(prover, name, HEADER + "\n" + statement,
                                    prompt_template=template, reply_prefix=prefix))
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
                            extraction_problem = problem
                            if is_arc:
                                extraction_problem = arc.SteeringProblem(
                                    prover, name, {"train": statement["train"], "test": []}, template, prefix)
                            feature_cache_hit = materialize_span_table(
                                args.cache_dir, prover, extraction_problem, cfg, scope, destination)
                        budget = arc_budget(statement, cfg) if is_arc else cfg["proof_tokens"]
                        baseline = run_proof(prover, problem, {}, None, budget, capture_tokens=True)
                        problem.verify([baseline])
                        if target_fitness and not baseline["error"]:
                            score, = score_arc_target(prover, problem, [None], {}, cfg)
                            record_arc_target_score(baseline, score)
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
                record = initial_problem(name, problem.statement, table_path, baseline)
                if labels:
                    record["feature_labels"] = labels
                    record["feature_cache_hit"] = feature_cache_hit
                if cached is not None:
                    record["baseline_cache_hit"] = True
                    if reuse_evaluations:
                        record["individuals"] = {f"p{i:05d}": entry for i, entry in enumerate(cached["individuals"].values(), 1)}
                    if record["individuals"]:
                        population = survivors(record["individuals"], record["individuals"], cfg["population"],
                                               grid_first=cfg.get("grid_first", False))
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
                if diversity := generation.get("diversity"):
                    log(f"{name} generation {number} diversity: {diversity['new_programs']} new programs, "
                        f"{diversity['duplicate_proposals']} duplicate proposals, "
                        f"{diversity['new_distinct_grids']} new grids, {diversity['total_distinct_grids']} distinct overall")
                    for alert in diversity["alerts"]:
                        kind = alert.removeprefix("no_new_")
                        log(f"WARNING: {name} generation {number}: no new {kind} for "
                            f"{diversity[f'rounds_without_new_{kind}']} generations")

        def generate(name, codes, scales):
            problem, bank = problems[name], banks[name]
            if target_fitness:
                return generate_arc_scored_rollouts(prover, problem, codes, bank, cfg, scales)
            budget = arc_budget(statements[name], cfg) if is_arc else cfg["proof_tokens"]
            return generate_rollouts(prover, problem, codes, bank, budget, cfg["batch_size"],
                                     vectorized=True, steering_scales=scales,
                                     record_tokens=cfg.get("record_tokens", False), measure_activations=is_arc)

        def verify(name, rows):
            if target_fitness:
                baseline = saved[name]["baseline"]["result"]["demonstration_logprob"]["mean"]
                return verify_arc_scored_rollouts(problems[name], rows, baseline)
            return problems[name].verify(rows, verdict_cache=verdict_caches[name])

        for _ in schedule([(name, work_for(name)) for name in statements], generate, verify, args.verify_workers):
            pass
        if test_puzzles is not None:
            trace["test_evaluation"] = evaluate_arc_test(prover, test_puzzles, saved, banks, cfg, out, args.generations)
            atomic_trace(path, trace)
            scores = trace["test_evaluation"]
            log(f"Final test grids: {scores['steered_solved']}/{scores['total']} solved with steering, "
                f"{scores['baseline_solved']}/{scores['total']} unsteered")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, argument_default=argparse.SUPPRESS)
    parser.add_argument("--config", type=Path, help="YAML configuration for the GA pipeline")
    parser.add_argument("--task", choices=("lean", "arc"), help="Select a task from the YAML (default: lean)")
    parser.add_argument("--baseline-only", action="store_true", help="Run the unsteered ARC baseline")
    parser.add_argument("--arc-mode", choices=("activation_steering", "grid_programs"),
                        help="Choose the ARC program representation")
    parser.add_argument("--arc-scope", choices=("panel", "puzzle"), help="Share ARC instructions and fitness across puzzles")
    parser.add_argument("--arc-staged", action="store_true", help="Train on isolated demos, select for visible reuse, then test frozen")
    parser.add_argument("--arc-zip-edits", action="store_true", help="Seed staged ARC from paired per-cell edit activations")
    parser.add_argument("--arc-instruction-bank", choices=("extracted", "random"),
                        help="Use extracted activation directions or their matched random control")
    parser.add_argument("--print-config", action="store_true", help="Show the resolved config and exit before loading models")
    parser.add_argument("--problem-file", "--statement-file", dest="statement_files", action="append",
                        help="Lean theorem file or labeled ARC JSON puzzle; may be repeated")
    parser.add_argument("--out")
    parser.add_argument("--cache-dir",
                        help="Shared per-theorem feature and evaluation cache")
    parser.add_argument("--model")
    parser.add_argument("--revision", help="Hugging Face model revision")
    parser.add_argument("--prover-adapter")
    parser.add_argument("--writer-adapter")
    parser.add_argument("--generations", type=int, help="Generations after the initial instruction trials")
    parser.add_argument("--instruction-count", type=int, help="Lean only: initial single-instruction trials per theorem")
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
        if overrides.get("arc_zip_edits") and not overrides.get("arc_staged"):
            parser.error("--arc-zip-edits requires --arc-staged")
        if {"arc_mode", "arc_scope", "arc_instruction_bank", "arc_staged"} & overrides.keys() and overrides.get("task") != "arc":
            parser.error("ARC mode, scope, and instruction bank options require --task arc")
        pipeline, run_fields, cfg = resolve_pipeline(overrides.get("config"), overrides)
        if overrides.get("arc_staged"):
            if (cfg.get("puzzle_metric") != "target_logprob_gain" or cfg.get("fitness_scope") == "panel"
                    or cfg.get("arc_mode") == "grid_programs" or overrides.get("baseline_only")
                    or cfg.get("arc_instruction_bank") == "random"):
                parser.error("--arc-staged requires puzzle-scope ARC activation steering with extracted directions and target_logprob_gain")
            cfg.update(staged_arc=True, grid_first=True, staged_fitness=True, staged_exploration_slots=2)
            pipeline["fitness_scoring"]["grid_first"] = True
            if overrides.get("arc_zip_edits"):
                cfg["arc_zip_edits"] = True
        if overrides.get("task") == "arc":
            if overrides.get("print_config"):
                print(yaml.safe_dump(pipeline, sort_keys=False), end="")
            elif overrides.get("arc_staged"):
                from .arc_staged import run_staged_arc

                run_staged_arc(pipeline, run_fields, cfg)
            elif overrides.get("baseline_only"):
                print(json.dumps(run_arc_baseline(pipeline, run_fields), indent=2))
            elif cfg.get("arc_mode") == "grid_programs":
                run_arc_grid_programs(pipeline, run_fields, cfg)
            elif cfg.get("fitness_scope") == "panel":
                run_arc_panel(pipeline, run_fields, cfg)
            else:
                puzzles = load_arc_problems(pipeline, require_test_outputs=not (
                    cfg.get("puzzle_metric") == "target_logprob_gain" or cfg.get("demonstration_partial_credit")))
                run(argparse.Namespace(**run_fields, pipeline=pipeline), puzzles, cfg)
            return
        if overrides.get("baseline_only"):
            parser.error("--baseline-only is currently available for --task arc")
        statements = load_statements(Path(filename).expanduser()
                                     for filename in pipeline["theorem_selection"]["statement_files"])
    except (OSError, ValueError, yaml.YAMLError) as error:
        parser.error(str(error))
    if overrides.get("print_config"):
        print(yaml.safe_dump(pipeline, sort_keys=False), end="")
        return
    run(argparse.Namespace(**run_fields, pipeline=pipeline), statements, cfg)


if __name__ == "__main__":
    main()
