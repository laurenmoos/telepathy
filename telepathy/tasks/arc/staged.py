"""Train on visible pairs, select a reusable program, then evaluate it frozen."""

import hashlib
import json
import random

from .features import discover_grid_roles
from ...instructions.table import load_table, prompt_view, save_table
from ...instructions.zip_edits import discover_zip_edits, grid_token_positions, zip_programs
from ...log import log
from . import search, task as arc
from ...finetune import evolution as ga


ISOLATED_COPY_PROMPT = (
    "Return only a two-dimensional JSON array of integers. No prose or code fences.\n\n"
    "Input grid:\n{statement}\nOutput grid:"
)


def isolated_prompt(task):
    grid = json.dumps(task["test"][0]["input"], separators=(",", ":"))
    prompt = ISOLATED_COPY_PROMPT.format(statement=grid)
    if task["train"]:
        prompt = "Visible input/output examples:\n" + json.dumps(task["train"], separators=(",", ":")) + "\n\n" + prompt
    return prompt, grid


class IsolatedCopyProblem(arc.SteeringProblem):
    def __init__(self, live, name, puzzle, prefix):
        self.name, self.puzzle, self.prefix = name, puzzle, prefix
        self.demonstration_credit, self.measure_cells = True, False
        self.statement = arc.prompt_input(puzzle)
        prompt, grid = isolated_prompt(puzzle)
        self.v, self.first = prompt_view(live, prompt, grid, prefix)
        if puzzle["train"]:
            anchor = "Input grid:\n" + grid
            self.first = self.v.position_of(self.v.text.rindex(anchor) + len("Input grid:\n"))
        self.ids = self.v.ids

    def verify(self, rows, *, verdict_cache=None):
        for row in rows:
            raw = row["proof"]
            if not row["error"]:
                try:
                    grid = json.loads(raw)
                except ValueError:
                    grid = None
                if arc.is_grid(grid):
                    row["proof"] = json.dumps([grid])
            super().verify([row], verdict_cache=verdict_cache)
            row["result"]["output"] = raw
        return rows


def isolated_rollouts(prover, problem, codes, bank, cfg, scales=None):
    rows = ga.generate_rollouts(prover, problem, codes, bank, search.arc_budget(problem.puzzle, cfg), cfg["batch_size"],
                                vectorized=True, steering_scales=scales,
                                record_tokens=cfg.get("record_tokens", False) or cfg.get("arc_zip_edits", False),
                                measure_activations=True)
    target = prover.tok.encode(json.dumps(problem.puzzle["test"][0]["output"], separators=(",", ":")),
                               add_special_tokens=False)
    scores = ga.score_target_tokens(prover, problem.ids, target, codes, bank, problem.first,
                                    len(problem.ids), cfg["batch_size"], scales)
    for row, score in zip(rows, scores, strict=True):
        row["target_score"] = score
    return rows


def is_identity_baseline(row, task):
    state = row["result"]["state"]
    return bool(not row["error"] and state and json.loads(state) == [pair["input"] for pair in task["test"]])


def evaluate_zip(prover, name, task, prefix, codes, bank, cfg, likelihood):
    """Keep the same one-grid reply format when adding demos or changing the query."""
    batches = []
    for pair in task["test"]:
        problem = IsolatedCopyProblem(prover, name, {"train": task["train"], "test": [pair]}, prefix)
        if likelihood:
            rows = isolated_rollouts(prover, problem, codes, bank, cfg)
            rows = search.verify_arc_scored_rollouts(problem, rows, rows[0]["target_score"]["logprob"])
        else:
            rows = problem.verify(ga.generate_rollouts(
                prover, problem, codes, bank, search.arc_budget(problem.puzzle, cfg), cfg["batch_size"],
                vectorized=True,
            ))
        batches.append(rows)
    if len(batches) == 1:
        return batches[0]
    combined = []
    for rows in zip(*batches, strict=True):
        results = [prediction(row) for row in rows]
        combined.append(dict(
            error=next((row["error"] for row in rows if row["error"]), None),
            result=dict(
                state=json.dumps([result["grids"][0] if result["grids"] else None for result in results]),
                passed=all(result["exact"] for result in results),
                cell_accuracy=sum(result["cell_accuracy"] for result in results) / len(results),
            ),
        ))
    return combined


def stage_tasks(puzzle):
    fold = arc.demonstration_fold(puzzle)
    visible = fold["train"]
    return {
        "isolated": [{"train": [], "test": [pair]} for pair in visible],
        "visible": [{"train": visible[:i] + visible[i + 1:], "test": [pair]} for i, pair in enumerate(visible)],
        "held_out": fold,
        "final": puzzle,
    }


def reuse_metrics(rows, baselines):
    results = [row["result"] if not row["error"] else {} for row in rows]
    refs = [row["result"] if not row["error"] else {} for row in baselines]
    deltas = [result.get("demonstration_accuracy", 0.0) - baseline.get("demonstration_accuracy", 0.0)
              for result, baseline in zip(results, refs, strict=True)]
    gains = [result.get("demonstration_logprob", {}).get("gain") for result in results]
    return dict(
        helped=sum(delta > 0 for delta in deltas),
        hurt=sum(delta < 0 for delta in deltas),
        exact=sum(result.get("passed") is True for result in results),
        cell_gain=sum(deltas),
        cell_accuracy=sum(result.get("demonstration_accuracy", 0.0) for result in results) / len(results),
        logprob_gain=sum(gains) / len(gains) if all(gain is not None for gain in gains) else None,
    )


def reuse_rank(metrics):
    gain = metrics["logprob_gain"]
    return metrics["helped"], -metrics["hurt"], metrics["exact"], metrics["cell_gain"], (
        gain if gain is not None else float("-inf"))


def prediction(row):
    result = row["result"]
    return dict(
        grids=json.loads(result["state"]) if result["state"] else [],
        exact=result["passed"],
        cell_accuracy=result.get("cell_accuracy", result.get("demonstration_accuracy", 0.0)),
        logprob_gain=result.get("demonstration_logprob", {}).get("gain"),
        error=row.get("error"),
    )


def comparisons(task, baseline, steered):
    return dict(examples=task["test"], baseline=prediction(baseline), steered=prediction(steered))


def continue_stages(tasks, candidates, state, evaluate, save):
    """Select using only visible scores and persist the winner before either transfer."""
    if "visible_reuse" not in state:
        entries = list(candidates.items())
        codes = [None, *(source for _, source in entries)]
        folds = []
        state["visible_progress"] = dict(completed=0, total=len(tasks["visible"]), candidates=len(entries))
        save()
        for task in tasks["visible"]:
            folds.append(evaluate(task, codes, likelihood=True))
            state["visible_progress"]["completed"] = len(folds)
            save()
        baselines = [rows[0] for rows in folds]
        scores = [reuse_metrics(rows, baselines) for rows in zip(*folds, strict=True)]
        best = max(range(1, len(codes)), key=lambda i: reuse_rank(scores[i]))
        state["visible_reuse"] = dict(
            program=entries[best - 1][0], source=codes[best],
            score=scores[best],
            candidates=[dict(program=name, **score) for (name, _), score in zip(entries, scores[1:], strict=True)],
            comparisons=[comparisons(task, rows[0], rows[best])
                         for task, rows in zip(tasks["visible"], folds, strict=True)],
        )
        del state["visible_progress"]
        save()
    winner = state["visible_reuse"]
    for task_key, stage in (("held_out", "held_out_transfer"), ("final", "final_evaluation")):
        if stage not in state:
            task = tasks[task_key]
            baseline, steered = evaluate(task, [None, winner["source"]], likelihood=False)
            state[stage] = dict(program=winner["program"], **comparisons(task, baseline, steered))
            save()


def run_staged_arc(pipeline, fields, cfg):
    import mlx.core as mx

    from ..model.live import Live

    puzzles = search.load_arc_problems(pipeline)
    tasks = {name: stage_tasks(puzzle) for name, puzzle in puzzles.items()}
    model = ga.checkpoint_path(fields["model"], fields["revision"])
    prover_adapter, writer_adapter = fields["prover_adapter"], fields["writer_adapter"]
    manifest = dict(
        model=fields["model"], revision=fields["revision"], config=cfg,
        isolated_prompt=ISOLATED_COPY_PROMPT,
        prover=ga.adapter_digest(prover_adapter), writer=ga.adapter_digest(writer_adapter),
        evaluator=ga.cache_scope(model, ga.adapter_digest(prover_adapter), cfg),
        puzzle_hashes={name: hashlib.sha256(json.dumps(puzzle, sort_keys=True).encode()).hexdigest()
                       for name, puzzle in puzzles.items()},
    )
    for role in ("prover", "writer"):
        expected = fields[f"{role}_sha256"]
        if expected and (manifest[role] or {}).get("adapters.safetensors") != expected:
            raise ValueError(f"The {role} adapter does not match the configured SHA-256 digest")
    out = fields["out"]
    out.mkdir(parents=True, exist_ok=True)
    path = out / "evolution.json"
    with ga.lock_run(out):
        trace = (json.loads(path.read_text()) if path.exists()
                 else dict(version=1, manifest=manifest, problems=[], staged_arc={}))
        if trace.get("version") != 1 or trace.get("manifest") != manifest or "staged_arc" not in trace:
            raise ValueError("Staged run inputs or settings changed. Use a new output directory.")

        def save():
            ga.atomic_trace(path, trace)

        save()
        if all("final_evaluation" in trace["staged_arc"].get(name, {}) for name in tasks):
            log(f"Staged ARC evaluation already complete: {path}")
            return
        prover = Live(str(model), str(prover_adapter) if prover_adapter else None)
        writer = prover if manifest["prover"] == manifest["writer"] else Live(
            str(model), str(writer_adapter) if writer_adapter else None)
        for live in dict.fromkeys((prover, writer)):
            live.model.freeze()
            live.model.eval()
            if fields["require_bf16"]:
                ga.require_bf16(live, mx)

        records = {record["id"]: record for record in trace["problems"]}
        template, prefix = cfg["prompts"]["prover"], cfg["reply_prefix"]
        zip_edits = cfg.get("arc_zip_edits", False)
        if zip_edits and prefix:
            raise ValueError("Paired edits require an empty reply prefix")
        if zip_edits and (min(cfg["layers"]) < 0 or max(cfg["layers"]) >= len(prover.layers)):
            raise ValueError("Paired edit extraction layers are out of range for this model")
        for name, stages in tasks.items():
            state = trace["staged_arc"].setdefault(
                name, {"isolated": [], "visible_demo_count": len(stages["isolated"])})
            if "final_evaluation" in state:
                continue
            if fields["generations"] > state.get("generation_budget", -1):
                state.pop("waiting_for_isolated_solves", None)
            state["generation_budget"] = fields["generations"]
            save()
            table_path = out / f"{name}-visible-directions.npz"
            if table_path.exists():
                bank, labels = load_table(table_path, with_labels=True)
            else:
                evidence = {"train": stages["held_out"]["train"], "test": []}
                if zip_edits:
                    bank, labels = discover_zip_edits(prover, evidence["train"], cfg["layers"])
                else:
                    extraction = arc.SteeringProblem(prover, name, evidence, template, prefix)
                    bank, labels = discover_grid_roles(prover, extraction, cfg["layers"], cfg["max_spans"])
                if len(bank) < 2:
                    raise ValueError(f"{name}: too few usable directions in the visible demos")
                save_table(bank, table_path, labels=labels)

            def evaluate(task, codes, *, likelihood):
                if zip_edits:
                    return evaluate_zip(prover, name, task, prefix, codes, bank, cfg, likelihood)
                problem = arc.SteeringProblem(prover, name, task, template, prefix,
                                              demonstration_credit=True, measure_cells=True)
                if likelihood:
                    rows = search.generate_arc_scored_rollouts(prover, problem, codes, bank, cfg)
                    return search.verify_arc_scored_rollouts(problem, rows, rows[0]["target_score"]["logprob"])
                rows = ga.generate_rollouts(prover, problem, codes, bank, search.arc_budget(task, cfg),
                                            cfg["batch_size"], vectorized=True)
                return problem.verify(rows)

            if "visible_reuse" not in state:
                solved_every_demo = True
                candidates = {}
                for index, task in enumerate(stages["isolated"], 1):
                    key = f"{name}/demo-{index}"
                    problem = IsolatedCopyProblem(prover, key, task, prefix)
                    record = records.get(key)
                    if record is None:
                        rows = isolated_rollouts(prover, problem, [None], bank, cfg)
                        baseline, = search.verify_arc_scored_rollouts(problem, rows, rows[0]["target_score"]["logprob"])
                        record = ga.initial_problem(key, problem.statement, table_path.name, baseline)
                        record["feature_labels"] = labels
                        record["baseline_identity"] = is_identity_baseline(baseline, task)
                        if zip_edits and record["baseline_identity"]:
                            tokens, positions = grid_token_positions(prover.tok, baseline["result"]["output"])
                            if tokens != baseline["proof_token_ids"]:
                                raise ValueError(f"{key}: could not align baseline output tokens with its grid")
                            record["seed_programs"] = zip_programs(bank, index, len(task["test"][0]["input"][0]), positions)
                            if not record["seed_programs"]:
                                raise ValueError(f"{key}: no usable paired directions for this demo")
                        records[key] = record
                        trace["problems"].append(record)
                        state["isolated"].append(dict(demo=index, record=key, **task["test"][0]))
                        save()
                    if not record["baseline_identity"]:
                        state["identity_control_failed"] = index
                        save()
                        raise ValueError(f"{key}: unsteered model did not return an exact copy of the input")

                    def evaluate_isolated(codes, scales=None):
                        rows = isolated_rollouts(prover, problem, codes, bank, cfg, scales)
                        return search.verify_arc_scored_rollouts(
                            problem, rows, record["baseline"]["result"]["demonstration_logprob"]["mean"])

                    for number in range(len(record["generations"]), fields["generations"] + 1):
                        if record["generations"] and any(
                            record["individuals"][pid]["result"]["passed"] and record["individuals"][pid]["active_writes"]
                            for pid in record["generations"][-1]["survivors"]
                        ):
                            break
                        rng = random.Random(f"{cfg['seed']}:{key}:{number}")
                        mx.random.seed(rng.randrange(2**32))
                        generation = ga.advance(record, bank, writer, evaluate_isolated, cfg, rng)
                        save()
                        log(f"{key}: isolated generation {generation['number']} · {path}")
                    last = record["generations"][-1]
                    exact = [pid for pid in last["survivors"]
                             if record["individuals"][pid]["result"]["passed"] and record["individuals"][pid]["active_writes"]]
                    solved_every_demo &= bool(exact)
                    for pid in exact:
                        source = record["individuals"][pid]["source"]
                        if source not in candidates.values():
                            candidates[f"{key}/{pid}"] = source
                if not solved_every_demo:
                    state["waiting_for_isolated_solves"] = True
                    save()
                    log(f"{name}: visible reuse waits until each isolated demo has an exact steering program")
                    continue
                state.pop("waiting_for_isolated_solves", None)
            else:
                candidates = {}
            continue_stages(stages, candidates, state, evaluate, save)
            log(f"{name}: frozen program {state['visible_reuse']['program']} finished both transfer stages")
