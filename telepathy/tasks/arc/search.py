"""ARC-specific search modes, fitness, and frozen puzzle evaluation."""

import hashlib
import json
import math
from pathlib import Path
import random

from ...finetune.theorem_cache import atomic_trace
from ...instructions.table import load_table, save_table
from ...log import log
from . import task as arc
from .features import discover_grid_role_panel
from .panel import practice_puzzles, summarize as summarize_arc_panel, summarize_logprob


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
    from ...finetune import evolution as ga

    problems = load_arc_problems(pipeline)

    from ...model.live import Live

    model = ga.checkpoint_path(fields["model"], fields["revision"])
    adapter = fields["prover_adapter"]
    live = Live(str(model), str(adapter) if adapter else None)
    if fields["require_bf16"]:
        import mlx.core as mx

        ga.require_bf16(live, mx)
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
        row = ga.run_proof(live, problem, {}, None, budgets[name])
        problem.verify([row])
        result = row["result"]
        results[name] = dict(passed=result["passed"], reply=result["output"], diagnostic=result["diagnostic"])
    return results


def run_arc_grid_programs(pipeline, fields, cfg):
    from ...finetune import evolution as ga

    import mlx.core as mx
    from ...model.live import Live
    from .grid_search import search

    puzzles = load_arc_problems(pipeline, require_test_outputs=False)
    visible = {
        name: {"train": puzzle["train"], "test": [{"input": pair["input"]} for pair in puzzle["test"]]}
        for name, puzzle in puzzles.items()
    }
    model = ga.checkpoint_path(fields["model"], fields["revision"])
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

    with ga.lock_run(out):
        trace = json.loads(path.read_text()) if path.exists() else dict(version=1, manifest=manifest, problems=[])
        if trace["manifest"] != manifest:
            raise ValueError("Grid search inputs or settings changed. Use a new output directory.")
        if prediction_path.exists():
            predictions = json.loads(prediction_path.read_text())
        else:
            live = Live(str(model))
            if fields["require_bf16"]:
                ga.require_bf16(live, mx)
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


def arc_budget(puzzle, cfg):
    return arc.output_budget(puzzle, cfg["proof_tokens"], cfg.get("tokens_per_test_grid", 0))


def arc_prediction(row):
    return {key: row[key] for key in ("proof", "error", "proof_tokens", "activation_coverage") if key in row}


def evaluate_arc_test(prover, puzzles, saved, banks, cfg, out, generation):
    from ...finetune import evolution as ga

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
            rows = ga.generate_rollouts(prover, problem, codes, banks[name], budget, cfg["batch_size"],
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
    from ...finetune import evolution as ga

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
            rows = ga.generate_rollouts(prover, problem, codes, bank, budget, cfg["batch_size"], vectorized=True)
            baseline, steered = rows[0], rows[-1]
            predictions[name] = dict(program=individual, source=source, token_budget=budget,
                                     baseline=arc_prediction(baseline), steered=arc_prediction(steered))
        atomic_trace(path, predictions)
    return score_arc_predictions(puzzles, predictions, path, generation)


def score_arc_target(live, problem, codes, bank, cfg, scales=None):
    from ...finetune import evolution as ga

    prefix = live.tok.encode('{"outputs":[\n', add_special_tokens=False)
    grid = problem.puzzle["test"][0]["output"]
    target = live.tok.encode(json.dumps(grid, separators=(",", ":")), add_special_tokens=False)
    return ga.score_target_tokens(live, problem.ids + prefix, target, codes, bank,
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
    from ...finetune import evolution as ga

    rows = ga.generate_rollouts(prover, problem, codes, bank, arc_budget(problem.puzzle, cfg), cfg["batch_size"],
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
    from ...finetune import evolution as ga

    guesses = {}
    for name, puzzle in puzzles.items():
        visible = {"train": puzzle["train"], "test": [{"input": puzzle["test"][0]["input"]}]}
        problem = arc.SteeringProblem(live, name, visible, cfg["prompts"]["prover"], cfg["reply_prefix"])
        prediction, = ga.generate_rollouts(live, problem, [source], bank, arc_budget(visible, cfg),
                                        cfg["batch_size"], vectorized=True)
        score = arc.grade(prediction["proof"], puzzle, measure_cells=True)
        guesses[name] = dict(reply=prediction["proof"], error=prediction["error"],
                             passed=not prediction["error"] and score["passed"],
                             dimensions_correct=not prediction["error"] and score["dimensions_correct"],
                             cell_accuracy=0.0 if prediction["error"] else score["cell_accuracy"])
    return guesses


def run_arc_panel(pipeline, fields, cfg):
    from ...finetune import evolution as ga

    import mlx.core as mx
    from ...model.live import Live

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
    model = ga.checkpoint_path(fields["model"], fields["revision"])
    out = fields["out"]
    out.mkdir(parents=True, exist_ok=True)
    path = out / "evolution.json"
    destination = out / "panel-instructions.npz"
    manifest = dict(config=cfg, model=fields["model"], checkpoint=str(model), pipeline=pipeline,
                    panel_search_version=1, evaluator=ga.cache_scope(model, None, cfg), statements={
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
    with ga.lock_run(out):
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
            ga.require_bf16(live, mx)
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
                baselines = {name: problem.verify([ga.run_proof(live, problem, {}, None, budgets[name])])[0]
                             for name, problem in problems.items()}
                baseline = summarize_arc_panel(baselines)
            statement = cfg["prompts"]["panel_context"].format(size=len(problems))
            record = ga.initial_problem("arc-panel", statement, destination.name, dict(result=baseline, passed=False))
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
                name: problem.verify(ga.generate_rollouts(live, problem, codes, bank, budgets[name],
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
            generation = ga.advance(record, bank, live, evaluate, cfg, rng)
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
