"""Puzzle setup, evaluation, and checkpoints for the ARC curriculum."""

from enum import StrEnum
from functools import partial
import hashlib
import json
import math
import random
import re
import time

import numpy as np

from .bound_instructions import extract_cell_instructions, initial_cell_programs
from .functions import function_definitions, promote_function
from .function_search import breed_functions
from .fitness import explore_survivors, genotype_summary, learning_candidates, phenotype
from .introspection import traced
from .library import Library
from . import regret
from .profiling import ArcProfile, TimedWriter
from .reporting import best_cells, comparison_summary, migration_summary, round_summary
from ...instructions.table import load_table, prompt_view, save_table
from ...finetune.program_cache import ProgramCache
from ...log import log
from . import evaluation, task as arc
from ...model.live import load_frozen_model
from ...finetune import evolution as ga
from ...search.fitness import ERROR_FITNESS


class CurriculumStage(StrEnum):
    LEARN = "isolated"
    MIGRATE = "visible_reuse"
    EVOLVE_HELD_OUT = "held_out_transfer"
    FINAL_TEST = "final_evaluation"


def isolated_prompt(task, template):
    grid = json.dumps(task["test"][0]["input"], separators=(",", ":"))
    return template.format(statement=grid), grid


class IsolatedCopyProblem(arc.SteeringProblem):
    bare_output = True

    def __init__(self, live, name, puzzle, prefix, template):
        self.name, self.puzzle, self.prefix = name, puzzle, prefix
        self.demonstration_credit, self.measure_cells = True, False
        self.statement = arc.prompt_input(puzzle)
        prompt, grid = isolated_prompt(puzzle, template)
        self.v, self.first = prompt_view(live, prompt, grid, prefix)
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
    rows = ga.generate_rollouts(prover, problem, codes, bank, evaluation.arc_budget(problem.puzzle, cfg), cfg["batch_size"],
                                vectorized=True, steering_scales=scales,
                                record_tokens=cfg.get("record_tokens", False),
                                measure_activations=traced(cfg, "activation_coverage"), fixed_batch=True,
                                ban_overlapping_writes=cfg.get("ban_overlapping_writes", False))
    target = prover.tok.encode(json.dumps(problem.puzzle["test"][0]["output"], separators=(",", ":")),
                               add_special_tokens=False)
    scores = ga.score_target_tokens(prover, problem.ids, target, codes, bank, problem.first,
                                    len(problem.ids), cfg["batch_size"], scales, output_context=problem.output_context, fixed_batch=True,
                                    ban_overlapping_writes=cfg.get("ban_overlapping_writes", False))
    for row, score in zip(rows, scores, strict=True):
        row["target_score"] = score
    return rows


def is_identity_baseline(row, task):
    state = row["result"]["state"]
    return bool(not row["error"] and state and json.loads(state) == [pair["input"] for pair in task["test"]])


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
    count = len(results)
    return dict(
        examples=count,
        helped=sum(delta > 0 for delta in deltas),
        helped_examples=[i for i, delta in enumerate(deltas) if delta > 0],
        hurt=sum(delta < 0 for delta in deltas),
        exact=sum(result.get("passed") is True for result in results),
        cell_gain=sum(deltas),
        cell_accuracy=sum(result.get("demonstration_accuracy", 0.0) for result in results) / count if count else None,
        baseline_cell_accuracy=sum(ref.get("demonstration_accuracy", 0.0) for ref in refs) / count if count else None,
        logprob_gain=sum(gains) / count if gains and all(gain is not None for gain in gains) else None,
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


def migration_scores(entries, folds):
    scores = []
    for column, (_, (_, origin)) in enumerate(entries, 1):
        others = [i for i in range(len(folds)) if i != origin]
        score = reuse_metrics([folds[i][column] for i in others], [folds[i][0] for i in others])
        score["helped_examples"] = [others[i] + 1 for i in score["helped_examples"]]
        scores.append(score)
    return scores


def function_tests(feedback, unsteered, origins):
    """Run the two function tests on each migrated program, from its visible results.

    Exact test: on which demos the program reproduces the grid exactly, including the demo
    it was learned on. Reuse test: on which other demos it gets more cells right than the
    unsteered model, and on which it gets fewer.
    """
    tests = []
    for item, origin in zip(feedback, origins, strict=True):
        exact, helps, hurts = [], [], []
        for demo, reference in zip(item["demos"], unsteered, strict=True):
            if demo["error"]:
                continue
            if demo["exact"]:
                exact.append(demo["demo"])
            if demo["demo"] == origin + 1:
                continue
            delta = demo["cell_accuracy"] - (0.0 if reference["error"] else reference["cell_accuracy"])
            if delta > 0:
                helps.append(demo["demo"])
            elif delta < 0:
                hurts.append(demo["demo"])
        tests.append(dict(source=item["source"], learned_on=origin + 1, exact_on=exact, helps=helps, hurts=hurts))
    return tests


def migrate_patterns(tasks, candidates, state, evaluate, save):
    if not candidates:
        raise ValueError("ARC migration requires at least one learned candidate")
    entries = list(candidates.items())
    codes = [None, *(source for _, (source, _) in entries)]
    folds = []
    state["visible_progress"] = dict(completed=0, total=len(tasks), candidates=len(entries))
    save()
    for task in tasks:
        folds.append(evaluate(task, codes, likelihood=True))
        state["visible_progress"]["completed"] = len(folds)
        save()
    scores = migration_scores(entries, folds)
    ranked = sorted(range(len(entries)), key=lambda i: reuse_rank(scores[i]), reverse=True)
    best = ranked[0]
    diverse = {}
    for i in ranked:
        diverse.setdefault(tuple(scores[i]["helped_examples"]), i)
    representatives = set(diverse.values())
    seed_order = [*diverse.values(), *(i for i in ranked if i not in representatives)]
    # Each program's result on each visible demo, computed once. The function tests read these.
    feedback = [
        dict(source=source, demos=[dict(demo=i + 1, **prediction(fold[column])) for i, fold in enumerate(folds)])
        for column, (_, (source, _)) in enumerate(entries, 1)
    ]
    unsteered = [prediction(fold[0]) for fold in folds]
    state[CurriculumStage.MIGRATE] = dict(
        program=entries[best][0], source=codes[best + 1],
        score=scores[best], summary=migration_summary(scores[best]),
        seeds=[codes[i + 1] for i in seed_order],
        candidates=[dict(program=name, **score) for (name, _), score in zip(entries, scores, strict=True)],
        parent_feedback=feedback,
        unsteered=unsteered,
        comparisons=[dict(demo=i + 1, **comparisons(task, rows[0], rows[best + 1]))
                     for i, (task, rows) in enumerate(zip(tasks, folds, strict=True)) if i != entries[best][1][1]],
        function_tests=[dict(program=name, **test) for (name, _), test in zip(
            entries, function_tests(feedback, unsteered, [origin for _, (_, origin) in entries]), strict=True)],
    )
    del state["visible_progress"]
    save()


def choose_across_demos(visible, held_out_record, entries, migrants, evaluate, population):
    """Compare finalists on several demos before choosing which to run on the final input."""
    usable = {entry["source"]: entry for entry in entries if entry["result"]["state"]}
    ranked = sorted(usable, key=lambda source: ga.rank(usable[source]), reverse=True)
    preferred = [source for source in migrants if source in usable][:max(1, population // 3)]
    finalists = list(dict.fromkeys([*ranked[:population], *preferred]))
    if not finalists:
        raise ValueError("Held-out evolution found no usable steering program")
    folds = [evaluate(task, [None, *finalists], likelihood=True) for task in visible]
    baselines = [fold[0] for fold in folds] + [held_out_record["baseline"]]
    scores = {source: reuse_metrics([fold[i + 1] for fold in folds] + [usable[source]], baselines)
              for i, source in enumerate(finalists)}
    winner = max(finalists, key=lambda source: (
        scores[source]["exact"], scores[source]["cell_gain"], scores[source]["helped"],
        -scores[source]["hurt"], ga.rank(usable[source]),
    ))
    return winner, scores[winner]


def cached_winner(cache, record, task, *, selected=None):
    entries = cache.read(verify_table=True)["individuals"].values()
    if selected is None:
        active = [entry for entry in entries if entry["active_writes"]]
        if not active:
            raise ValueError("Held-out evolution found no usable steering program")
        winner = max(active, key=ga.rank)
    else:
        winner = next(entry for entry in entries if entry["source"] == selected)
    source = winner["source"]
    program = next((key for key, entry in record["individuals"].items() if entry["source"] == source), None)
    program = program or f"cache-{hashlib.sha256(source.encode()).hexdigest()[:12]}"
    result = dict(record=record["id"], program=program, source=source,
                  fitness=winner["fitness"], **comparisons(task, record["baseline"], winner))
    result["summary"] = comparison_summary(result)
    return result


def migration_seeds(state):
    seeds = tuple(state[CurriculumStage.MIGRATE]["seeds"])
    if not seeds:
        raise ValueError("Completed ARC migration must have at least one candidate")
    return seeds


def exact_programs(record, population):
    individuals = record["individuals"]
    exact = (key for key, entry in individuals.items() if entry["result"]["passed"] and entry["active_writes"])
    return ga.survivors(individuals, exact, population, grid_first=True)


def flat_optimize_rounds(record):
    """Count the latest optimize rounds in a row that did not raise the best cell score."""
    count = 0
    for generation in reversed(record["generations"]):
        summary = generation.get("score_summary") or {}
        if generation.get("phase") != "exploit" or summary.get("best_cells") != summary.get("previous_best_cells"):
            break
        count += 1
    return count


def initial_directions(name, table_path, visible_demos, prover, cfg, profile):
    """The init bank: directions read from the visible demos, saved beside the trace and loaded on resume."""
    if table_path.exists():
        bank, labels = load_table(table_path, with_labels=True)
    else:
        bank, labels = profile.call(
            "instruction_extraction", extract_cell_instructions, prover, visible_demos, cfg["layers"],
            cfg["max_cells_per_demo"], cfg["prompts"]["prover"],
            color_directions=cfg.get("color_directions", False),
            write_directions=cfg.get("write_directions", False),
        )
        if len(bank) < 2:
            raise ValueError(f"{name}: too few usable directions in the visible demos")
        log(f"{name}: extracted {len(bank)} instructions from {len(visible_demos)} visible demos")
        save_table(bank, table_path, labels=labels)
    if cfg.get("regret", {}).get("derive") == "target_color":
        derived, derived_labels = regret.target_color_directions(bank, visible_demos)
        bank.update(derived)
        labels.update(derived_labels)
    return bank, labels


def load_fitted(path):
    """Fitted regret directions live beside the table, so a resumed run can compile programs that use them."""
    if path.exists():
        return load_table(path, with_labels=True)
    return {}, {}


def scored_rollouts(profile, prover, problem, generate, baseline_mean, codes, bank, cfg, scales=None):
    """Roll out and score the target. With no baseline mean, the first row is the reference."""
    label = "isolated_scored_rollout" if generate is isolated_rollouts else "grid_scored_rollout"
    rows = profile.call(label, generate, prover, problem, codes, bank, cfg, scales)
    if baseline_mean is None:
        baseline_mean = rows[0]["target_score"]["logprob"]
    return evaluation.verify_arc_scored_rollouts(problem, rows, baseline_mean)


def fit_need_direction(prover, problem, record, need, settings, bank, batch):
    """Fit one direction for a need, or return None.

    The direction is fitted under up to `programs` programs from the record's population,
    spread over the grids they wrote. It is added only at the need's own cells: it should
    raise the needed output there and leave that output's chance on the other cells where
    each program alone put it.
    """
    from ...instructions import fit
    from ...finetune.rollout import CAP
    from ...programs.vector import VectorBatch

    layer, strength = settings.get("layer", 27), settings.get("strength", 4.0)
    tok = prover.tok
    grid = problem.puzzle["test"][0]["output"]
    text = json.dumps(grid, separators=(",", ":"))
    encoded = tok(text, return_offsets_mapping=True, add_special_tokens=False)
    offsets = {tuple(span): i for i, span in enumerate(encoded["offset_mapping"])}
    digits = [offsets.get(match.span()) for match in re.finditer(r"[0-9]", text)]
    color = tok.encode(str(need.output), add_special_tokens=False)
    if None in digits or len(color) != 1:
        return None
    prefix = [] if problem.bare_output else tok.encode('{"outputs":[\n', add_special_tokens=False)
    prompt = list(problem.ids) + prefix
    target = list(encoded["input_ids"])
    sequence = prompt + target[:-1]
    reply_from = len(problem.ids)
    contexts = [(None, -1)] * (reply_from - 1)
    contexts += [problem.output_context(tok.decode(sequence[reply_from:end]))
                 for end in range(reply_from, len(sequence) + 1)]
    cells = [site for site, _ in contexts]
    colors = [value for _, value in contexts]
    width = len(grid[0])
    wanted = {row * width + col for row, col, *_ in need.cover}
    promote = [digits[i] for i in sorted(wanted)]
    hold = [digits[i] for i in range(len(digits)) if i not in wanted]
    # The push goes only to the need's own cells, so nothing here depends on how the need is described.
    sites = sorted({(row, col) for row, col, *_ in need.cover})
    where = [i >= problem.first and cells[i] in set(sites) for i in range(len(sequence))]

    entries = record["individuals"]
    by_grid = {}
    for key in ga.survivors(entries, entries, len(entries), grid_first=True):
        by_grid.setdefault(entries[key]["result"].get("state"), []).append(entries[key]["source"])
    programs, depth = [], 0
    while len(programs) < settings.get("programs", 16) and any(depth < len(group) for group in by_grid.values()):
        programs += [group[depth] for group in by_grid.values() if depth < len(group)]
        depth += 1
    programs = list(dict.fromkeys(programs))[:settings.get("programs", 16)]
    if not programs:
        return None
    batches = [programs[i:i + batch] for i in range(0, len(programs), batch)]

    def hook_for(sources):
        vector = VectorBatch(sources, bank, CAP, None)
        return vector.pass_(list(range(len(sources))), 0, len(sequence), problem.first, reply_from,
                            output_cells=[cells] * len(sources), input_colors=[colors] * len(sources))

    output_from = len(prompt) - 1
    states = fit.states_at(prover.model, batches, hook_for, sequence, layer,
                           [output_from + i for i in promote + hold])
    start = states[:, :len(promote)].mean(axis=(0, 1)) - states[:, len(promote):].mean(axis=(0, 1))
    norm = float(np.linalg.norm(start))
    if not np.isfinite(norm) or norm <= 1e-6:
        return None
    began = time.time()
    unit, history = fit.fit_direction(
        prover.model, batches, hook_for, sequence, output_from, where, layer, strength * norm, start,
        promote=promote, hold=hold, token=color[0], steps=settings.get("steps", 12))
    return dict(layer=layer, unit=unit, norm=norm, sites=sites, programs=len(programs), strength=strength,
                history=history, seconds=time.time() - began)


def store_fitted(fitted_bank, fitted_labels, fitted_path, problem, need, fitted):
    """Add one cell-bound entry per needed cell, all sharing the fitted direction, and save them."""
    stage = problem.name.rsplit("/", 1)[-1].replace("-", "")
    layer = fitted["layer"]
    names = []
    for site in fitted["sites"]:
        name = regret.fitted_name(stage, need, layer, site)
        fitted_bank[name] = (layer, fitted["unit"], 0.0, fitted["norm"], site)
        fitted_labels[name] = (f"Fitted for {regret.describe(need)} under {fitted['programs']} programs, "
                               f"at output cell ({site[0] + 1}, {site[1] + 1})")
        names.append(name)
    save_table(fitted_bank, fitted_path, labels=fitted_labels)
    return names


def fit_summary(need, fitted):
    history = fitted["history"]
    return (f"{regret.describe(need)} · {fitted['programs']} programs · objective {history[0]:.2f} → {history[-1]:.2f}"
            f" · {fitted['seconds']:.0f}s")


class PuzzleStages:
    """Bind one puzzle's stage operations to its models, directions, and trace."""

    def __init__(self, name, tasks, state, prover, writer, fields, cfg, trace, path, save, seed_model, profile):
        self.name, self.state = name, state
        self.prover, self.writer = prover, writer
        self.fields, self.cfg = fields, cfg
        self.trace, self.path, self.save = trace, path, save
        self.seed_model = seed_model
        self.profile = profile
        self.records = {record["id"]: record for record in trace["problems"]}
        self.template, self.prefix = cfg["prompts"]["prover"], cfg["reply_prefix"]
        self.table_path = path.parent / f"{name}-visible-directions.npz"
        self.bank, self.labels = initial_directions(name, self.table_path, tasks["held_out"]["train"], prover, cfg, profile)
        self.fitted_path = path.parent / f"{name}-fitted-directions.npz"
        self.fitted_bank, self.fitted_labels = load_fitted(self.fitted_path)
        self.fit_cache = {}
        self.bank.update(self.fitted_bank)
        self.labels.update(self.fitted_labels)
        self.visible_folds = tasks["visible"]
        scope = dict(evaluator=trace["manifest"]["evaluator"], feature_table=ga.file_digest(self.table_path),
                     functions_version=3)
        self.generalization_cache = ProgramCache(fields["cache_dir"] / "held-out", tasks["held_out"], scope)

    def prepare_generalization(self, candidates):
        programs = {name: (promote_function(source, self.bank), origin) for name, (source, origin) in candidates.items()}
        self.cache_functions(source for source, _ in programs.values())
        self.report("Migration", {"text": f"testing {len(programs)} callable programs on other demos"})
        return programs

    def cache_functions(self, programs):
        definitions = {}
        for source in programs:
            definitions.update(function_definitions(source))
        self.generalization_cache.publish_functions(definitions)
        self.state["function_cache"] = str(self.generalization_cache.functions)
        self.state["cached_functions"] = len(self.generalization_cache.read_functions())

    def record_function_tests(self, *, announce):
        """Save each migrated function's test results in the library, and log the ones that pass."""
        tests = self.state[CurriculumStage.MIGRATE].get("function_tests", [])
        fields, passing = {}, []
        for test in tests:
            names = list(function_definitions(test["source"]))
            if len(names) != 1:
                continue
            values = {key: test[key] for key in ("learned_on", "exact_on", "helps", "hurts")}
            fields[names[0]] = values
            if values["exact_on"] or values["helps"]:
                passing.append((names[0], test["program"], values))
        named, _ = self.named_effects(generalizing=True)
        for test in tests:
            names = list(function_definitions(test["source"]))
            if len(names) == 1 and names[0] in fields and test["source"] in named:
                fields[names[0]]["effects"] = [regret.describe(claim) for claim in named[test["source"]][:4]]
        self.generalization_cache.annotate_functions(fields)
        if not announce or not tests:
            return
        own = sum(test["learned_on"] in test["exact_on"] for test in tests)
        other = sum(any(demo != test["learned_on"] for demo in test["exact_on"]) for test in tests)
        reused = sum(bool(test["helps"]) for test in tests)
        harmful = sum(bool(test["hurts"]) for test in tests)
        self.report("Function tests", {"text": f"{len(tests)} functions · exact on own demo {own} · exact on another "
                                               f"demo {other} · helps another demo {reused} · hurts another demo {harmful}"})

        def demos(values):
            return ", ".join(map(str, values)) or "none"

        for name, program, values in passing:
            self.report("Function tests", {"text": (
                f"{name} ({program.split('/', 1)[-1]}) · learned on demo {values['learned_on']} · "
                f"exact on {demos(values['exact_on'])} · helps {demos(values['helps'])} · "
                f"hurts {demos(values['hurts'])} · does {' | '.join(fields[name].get('effects', [])[:2]) or 'nothing'}")})

    def named_effects(self, *, generalizing):
        """Names, from observed effects, for the instructions and functions regret may search."""
        settings, search = self.cfg.get("annotation", {}), self.cfg.get("regret", {}).get("search", ())
        general = settings.get("generalize", "least_general") == "least_general"
        named = {}
        learned = self.state.get(CurriculumStage.LEARN, [])
        if "instructions" in search and settings.get("instructions", "observed_effects") == "observed_effects":
            tasks = {item["record"]: {"test": [dict(input=item["input"], output=item["output"])]} for item in learned}
            named.update(regret.instruction_effects(self.records, tasks, generalizing=general))
            for record in self.records.values():
                for generation in record["generations"]:
                    for event in generation["proposals"]:
                        if event.get("operator") == "regret" and "instruction" in event and event.get("achieved"):
                            key = (event["instruction"][0], float(event["instruction"][1]))
                            named.setdefault(key, []).extend(map(regret.claim_from_json, event["achieved_claims"]))
        migrated = self.state.get(CurriculumStage.MIGRATE, {})
        if (generalizing and "functions" in search and "unsteered" in migrated
                and settings.get("functions", "observed_effects") == "observed_effects"):
            inputs = [item["input"] for item in learned]
            named.update(regret.function_effects(migrated["parent_feedback"], migrated["unsteered"], inputs,
                                                 generalizing=general))
        return named, general

    def regret_children(self, problem, record, cfg, rng, *, generalizing):
        """The backward pass: what the best program missed, and children that might fix it."""
        settings = cfg.get("regret", {})
        limit = min(settings.get("proposals_per_round", 0), cfg["mutations"])
        entries = record["individuals"]
        best = next(iter(ga.survivors(entries, entries, 1, grid_first=True)), None)
        if not limit or best is None or entries[best]["result"]["passed"]:
            return []
        pair = problem.puzzle["test"][0]
        named, general = self.named_effects(generalizing=generalizing)
        missing = regret.needs(pair["input"], pair["output"], regret.grid_of(entries[best]["result"]["state"]),
                               generalizing=general)
        strengths = [value for value in cfg["initial_strengths"] if value > 0] or [1.0]
        found = regret.ranked_matches(missing, named)
        unmatched = [need for need in missing if need not in {item[0] for item in found}]
        derive = settings.get("derive", "none")
        stems = {"write_color": "write", "target_color": "to_color"}
        if derive == "fit":
            derived = self.fitted(problem, record, unmatched[:limit], settings.get("fit", {}))
        elif derive in stems:
            derived = regret.color_names(unmatched, self.bank, rng, cfg["layers"], stems[derive])
        else:
            derived = {}
        children = regret.children(
            entries[best]["source"], best, found, derived, self.bank, rng, limit, strengths=strengths,
            colors=[-1, *sorted({cell for row in pair["input"] for cell in row})],
            write_once=cfg.get("ban_overlapping_writes", False),
            known={entry["source"] for entry in entries.values()},
            site_colors={(r, c): value for r, row in enumerate(pair["input"]) for c, value in enumerate(row)},
        )
        if missing:
            title = self.stage_title(problem)
            wrong = len(set().union(*(need.cover for need in missing)))
            proposed = "; ".join(child["details"]["via"] for child in children) or "nothing matched"
            self.report(f"{title} · gen {len(record['generations'])} · Regret", {"text": (
                f"{wrong} wrong cells · needs {' | '.join(map(regret.describe, missing[:3]))} · proposed {proposed}")})
        return children

    def fitted(self, problem, record, needs, settings):
        """A fitted direction per need, cached by stage and need.

        The direction is fitted under up to `programs` programs from this stage's population,
        spread over the grids they wrote. It is added only at the need's own cells: it should
        raise the needed output there and leave that output's chance on the other cells where
        each program alone put it.
        """
        found = {}
        for need in needs:
            key = (problem.name, need)
            if key not in self.fit_cache:
                self.fit_cache[key] = self.profile.call("regret_fit", self.fit_need, problem, record, need, settings)
            if self.fit_cache[key] is not None:
                found[need] = self.fit_cache[key]
        return found

    def fit_need(self, problem, record, need, settings):
        fitted = fit_need_direction(self.prover, problem, record, need, settings, self.bank, self.cfg["batch_size"])
        if fitted is None:
            return None
        names = store_fitted(self.fitted_bank, self.fitted_labels, self.fitted_path, problem, need, fitted)
        for name in names:
            self.bank[name], self.labels[name] = self.fitted_bank[name], self.fitted_labels[name]
        self.report(f"{self.stage_title(problem)} · Regret fit", {"text": fit_summary(need, fitted)})
        return tuple(names), f"fitted under {fitted['programs']} programs", fitted["strength"]

    def label_regret(self, problem, record, generation):
        """Give each evaluated regret child its achieved label and a verdict, and log them."""
        entries = record["individuals"]
        general = self.cfg.get("annotation", {}).get("generalize", "least_general") == "least_general"
        lines = []
        for event in generation["proposals"]:
            if event.get("operator") != "regret" or event.get("child") not in entries:
                continue
            input_grid = problem.puzzle["test"][0]["input"]
            child, parent = entries[event["child"]], entries.get(event["parents"][0])
            if child["error"] or parent is None:
                continue
            achieved, verdict = regret.hindsight(
                input_grid, regret.grid_of(child["result"]["state"]), regret.grid_of(parent["result"]["state"]),
                [tuple(cell) for cell in event["need_cells"]], generalizing=general)
            event["achieved"] = [regret.describe(claim) for claim in achieved]
            event["achieved_claims"] = [regret.claim_json(claim) for claim in achieved]
            event["verdict"] = verdict
            did = " | ".join(event["achieved"][:2]) or "nothing"
            lines.append(f"{event['via']}: meant {event['need']} · did {did} · {verdict}")
        if lines:
            self.save()
            self.report(f"{self.stage_title(problem)} · gen {generation['number']} · Regret labels",
                        {"text": " ‖ ".join(lines)})

    def stage_title(self, problem):
        stage = problem.name.rsplit("/", 1)[-1]
        if stage == "held-out":
            return f"Held-out · demo {len(problem.puzzle['train']) + 1}"
        return "Learn · demo " + stage.removeprefix("demo-")

    def stop_early(self, title, record):
        """Stop a search once enough optimize rounds in a row bring no gain in best cells."""
        limit = self.cfg.get("stop_after_flat_rounds", 0)
        flat = flat_optimize_rounds(record)
        if not limit or flat < limit:
            return False
        self.report(title, {"text": f"Stopping early · {flat} optimize rounds in a row with no gain in best cells"})
        return True

    def report(self, stage, summary):
        log(f"{self.name} · {stage} · {summary['text']}")

    def problem(self, name, task):
        return arc.SteeringProblem(self.prover, name, task, self.template, self.prefix,
                                   demonstration_credit=True, measure_cells=True)

    def evaluate(self, task, codes, *, likelihood):
        problem = self.problem(self.name, task)
        if likelihood:
            return self.scored_rollouts(problem, evaluation.generate_arc_scored_rollouts, None, codes)
        rows = self.profile.call(
            "final_rollout", ga.generate_rollouts, self.prover, problem, codes, self.bank,
            evaluation.arc_budget(task, self.cfg), self.cfg["batch_size"], vectorized=True, fixed_batch=True,
            ban_overlapping_writes=self.cfg.get("ban_overlapping_writes", False),
        )
        return problem.verify(rows)

    def scored_rollouts(self, problem, generate, baseline_mean, codes, scales=None):
        return scored_rollouts(self.profile, self.prover, problem, generate, baseline_mean, codes, self.bank,
                               self.cfg, scales)

    def new_record(self, problem, baseline):
        record = ga.initial_problem(problem.name, problem.statement, self.table_path.name, baseline)
        record["feature_labels"] = self.labels
        self.records[problem.name] = record
        self.trace["problems"].append(record)
        return record

    def advance(self, problem, record, generate, *, explore_rounds, seeds=(), generalizing=False):
        number = len(record["generations"])
        rng = random.Random(f"{self.cfg['seed']}:{problem.name}:{number}")
        self.seed_model(rng.randrange(2**32))
        baseline_mean = record["baseline"]["result"]["demonstration_logprob"]["mean"]
        evaluate = partial(self.scored_rollouts, problem, generate, baseline_mean)
        explore = number <= explore_rounds
        cfg = dict(self.cfg, explore=explore)
        entries = record["individuals"]
        select, parent_pool = None, None
        if explore:
            seen = {record["baseline"]["result"]["state"], *(phenotype(entry) for entry in entries.values())}
            select = partial(explore_survivors, seen=seen)
        elif number == explore_rounds + 1:
            # Exploitation starts with the strongest programs found in any round.
            parent_pool = ga.survivors(entries, entries, cfg["population"], grid_first=True)
        options = dict(seeds=seeds, select=select, parent_pool=parent_pool)
        if generalizing:
            cfg.update(function_generation=number, function_statement=problem.statement)
            if cfg.get("parsimony", {}).get("reuse_discount", True):
                # Reuse lowers what a function body costs: see instruction_count.
                cfg["function_reuse"] = {name: len(entry.get("helps", ()))
                                         for name, entry in self.generalization_cache.read_functions().items()}
            feedback = self.state[CurriculumStage.MIGRATE].get("parent_feedback", ())
            options["breed"] = partial(breed_functions, function_cache=self.generalization_cache,
                                       migration_feedback={item["source"]: item["demos"] for item in feedback})
            if number:
                ordered = parent_pool if parent_pool is not None else record["generations"][-1]["survivors"]
                available = {entry["source"]: key for key, entry in entries.items()
                             if not entry["error"] and entry["active_writes"]}
                migrants = [available[source] for source in seeds if source in available]
                options["parent_pool"] = list(dict.fromkeys([*ordered, *migrants[:max(1, cfg["population"] // 3)]]))
        if number and cfg.get("regret", {}).get("proposals_per_round"):
            children = self.regret_children(problem, record, cfg, rng, generalizing=generalizing)
            cfg["regret_children"] = children
            cfg["mutations"] = max(0, cfg["mutations"] - len(children))
        generation = self.profile.call("generation", ga.advance, record, self.bank, self.writer, evaluate, cfg, rng,
                                       **options)
        self.label_regret(problem, record, generation)
        if generalizing:
            proposals = [event for event in generation["proposals"] if event["status"] in {"evaluated", "cached"}]
            self.cache_functions(entries[event["child"]]["source"] for event in proposals)
        generation["phase"] = "seed" if number == 0 else "explore" if explore else "exploit"
        if cfg["log_genotype"]:
            evaluated = [entries[event["child"]] for event in generation["proposals"] if event["status"] == "evaluated"]
            generation["genotype"] = genotype_summary(evaluated, self.bank)
        generation["score_summary"] = round_summary(problem, record, generation, explore_rounds)
        self.save()
        stage = problem.name.rsplit("/", 1)[-1]
        if stage == "held-out":
            # The held-out demo is the one after the visible demos.
            title = f"Held-out · demo {len(problem.puzzle['train']) + 1}"
        else:
            title = "Learn · demo " + stage.removeprefix("demo-")
        self.report(f"{title} · gen {number}", generation["score_summary"])

    def learn_patterns(self, isolated):
        explore_rounds = self.cfg["learn_explore_rounds"]
        population = self.cfg["population"]
        candidates = {}
        sources = set()
        unsolved = []
        for index, task in enumerate(isolated, 1):
            key = f"{self.name}/demo-{index}"
            problem = IsolatedCopyProblem(self.prover, key, task, self.prefix, self.cfg["prompts"]["isolated_copy"])
            record = self.records.get(key)
            if record is None:
                baseline, = self.scored_rollouts(problem, isolated_rollouts, None, [None])
                record = self.new_record(problem, baseline)
                record["baseline_identity"] = is_identity_baseline(baseline, task)
                self.state[CurriculumStage.LEARN].append(dict(demo=index, record=key, **task["test"][0]))
                self.save()
            if not record["baseline"]["result"]["state"]:
                raise ValueError(f"{key}: unsteered model did not return a valid grid")

            while len(record["generations"]) <= self.fields["generations"]:
                if len(record["generations"]) > explore_rounds and exact_programs(record, population):
                    break
                if self.stop_early(f"Learn · demo {index}", record):
                    break
                programs = tuple(initial_cell_programs(self.bank, index, self.cfg["initial_strengths"])) if not record["generations"] else ()
                self.advance(problem, record, isolated_rollouts, explore_rounds=explore_rounds, seeds=programs)
            exact = exact_programs(record, population)
            if not exact:
                total = sum(map(len, task["test"][0]["output"]))
                score = best_cells(record["individuals"].values(), total)
                unsolved.append(f"demo {index} best {score}/{total}" if score is not None else f"demo {index} had no valid guess")
            for pid in learning_candidates(record, population):
                source = record["individuals"][pid]["source"]
                if source not in sources:
                    candidates[f"{key}/{pid}"] = (source, index - 1)
                    sources.add(source)
        if not candidates:
            self.state["learning_pause_summary"] = "No usable programs after isolated learning"
            self.save()
            self.report("Paused before migration", {"text": self.state["learning_pause_summary"]})
            return None
        self.state.pop("waiting_for_isolated_solves", None)
        self.state.pop("learning_pause_summary", None)
        if unsolved:
            self.report("Learning", {"text": "Carrying partial programs into migration · " + " · ".join(unsolved)})
        return candidates

    def evolve_held_out(self, task, seeds):
        key = f"{self.name}/held-out"
        problem = self.problem(key, task)
        record = self.records.get(key)
        generate = evaluation.generate_arc_scored_rollouts
        self.record_function_tests(announce=record is None)
        if record is None:
            baseline, = self.scored_rollouts(problem, generate, None, [None])
            if baseline["error"]:
                raise ValueError(f"{key}: {baseline['error']}")
            record = self.new_record(problem, baseline)
            self.state["held_out_record"] = key
            self.save()

        while len(record["generations"]) <= self.fields["generations"]:
            if self.stop_early(f"Held-out · demo {len(task['train']) + 1}", record):
                break
            self.advance(problem, record, generate, explore_rounds=self.cfg["held_out_explore_rounds"],
                         seeds=seeds[:self.cfg["population"]], generalizing=True)
        cache = self.generalization_cache
        with cache.locked():
            if cache.read(verify_table=True) is None:
                cache.initialize(record["baseline"], self.table_path)
        cache.publish(record["individuals"].values())
        selected, score = choose_across_demos(
            self.visible_folds, record, cache.read()["individuals"].values(),
            seeds, self.evaluate, self.cfg["population"],
        )
        winner = cached_winner(cache, record, task, selected=selected)
        winner["across_demos"] = score
        return winner


class ArcRunner:
    """Bind one puzzle to the models and the trace, and score programs for the generation loop.

    Demo numbers are 1-based indexes into `demos` (the puzzle's train pairs). The held-out
    demo is never scored here except through `rollout`, which the eval stage calls.
    """

    def __init__(self, name, demos, held_out, prover, writer, fields, cfg, trace, path, save, seed_model, profile):
        self.name, self.demos, self.held_out = name, list(demos), held_out
        self.prover, self.writer = prover, writer
        self.fields, self.cfg = fields, cfg
        self.trace, self.path, self.save = trace, path, save
        self.seed_model, self.profile = seed_model, profile
        self.state = trace.setdefault("staged_arc", {}).setdefault(name, {})
        self.template, self.prefix = cfg["prompts"]["prover"], cfg["reply_prefix"]
        visible = [pair for demo, pair in enumerate(self.demos, 1) if demo != held_out]
        self.table_path = path.parent / f"{name}-visible-directions.npz"
        self.init_bank, self.init_labels = initial_directions(name, self.table_path, visible, prover, cfg, profile)
        self.fitted_path = path.parent / f"{name}-fitted-directions.npz"
        self.fitted_bank, self.fitted_labels = load_fitted(self.fitted_path)
        self.fit_cache = {}
        # The library each demo's run scores against, so a fit compiles the run's programs.
        self.libraries = {}
        # Unsteered target score per folded demo, in its transfer task.
        self.transfer_baselines = {}

    def bank(self, library):
        """The init bank, then the library's directions, then the directions fitted in this puzzle."""
        return library.bank(self.init_bank) | self.fitted_bank

    @property
    def labels(self):
        return self.init_labels | self.fitted_labels

    def report(self, stage, summary):
        log(f"{self.name} · {stage} · {summary['text']}")

    def isolated(self, demo):
        """The run's own demo, in the isolated prompt: its input grid with no other demo as context."""
        task = {"train": [], "test": [self.demos[demo - 1]]}
        return IsolatedCopyProblem(self.prover, f"{self.name}/demo-{demo}", task, self.prefix,
                                   self.cfg["prompts"]["isolated_copy"])

    def problem(self, name, task):
        return arc.SteeringProblem(self.prover, name, task, self.template, self.prefix,
                                   demonstration_credit=True, measure_cells=True)

    def baseline(self, demo):
        """The unsteered entry on the run's own demo, cached in the trace state."""
        baselines = self.state.setdefault("baselines", {})
        if str(demo) not in baselines:
            row, = scored_rollouts(self.profile, self.prover, self.isolated(demo), isolated_rollouts, None, [None],
                                   self.init_bank, self.cfg)
            if row["error"] or "demonstration_logprob" not in row["result"]:
                raise ValueError(f"{self.name}/demo-{demo}: unsteered model has no target score: {row['error']}")
            baselines[str(demo)] = row
            self.save()
        return baselines[str(demo)]

    def evaluate_own(self, demo, library, folded):
        """The loop's `evaluate` for a run on `demo`: own score, then transfer to the other folded demos."""
        if self.held_out in folded:
            raise ValueError(f"{self.name}: the held-out demo {self.held_out} cannot be folded")
        self.libraries[demo] = library
        others = [other for other in folded if other != demo]
        reuse = {name: sum(1 for other, gain in function.gains.items()
                           if other in folded and other != function.learned_on and gain > 0)
                 for name, function in library.functions.items()}

        def evaluate(sources):
            bank = self.bank(library)
            mean = self.baseline(demo)["result"]["demonstration_logprob"]["mean"]
            rows = scored_rollouts(self.profile, self.prover, self.isolated(demo), isolated_rollouts, mean,
                                   list(sources), bank, self.cfg)
            entries = [own_entry(source, row, reuse) for source, row in zip(sources, rows, strict=True)]
            gaining = [entry for entry in entries if not entry["error"] and entry["own"]["gain"] > 0]
            for entry in gaining:
                entry["transfer"] = {}
            for other in others if gaining else ():
                gains = self.transfer(other, folded, [entry["source"] for entry in gaining], bank)
                for entry, gain in zip(gaining, gains, strict=True):
                    entry["transfer"][other] = gain
            return entries

        return evaluate

    def transfer(self, demo, folded, sources, bank):
        """Score sources on `demo` with the other folded demos as context: one forward pass, no generation."""
        task = {"train": [self.demos[other - 1] for other in folded if other != demo], "test": [self.demos[demo - 1]]}
        problem = self.problem(f"{self.name}/transfer-{demo}", task)
        cached = demo in self.transfer_baselines
        codes = list(sources) if cached else [None, *sources]
        scores = self.profile.call("transfer_score", evaluation.score_arc_target, self.prover, problem, codes, bank,
                                   self.cfg)
        if not cached:
            unsteered = scores.pop(0)
            if unsteered["error"] or not math.isfinite(unsteered["logprob"]):
                raise ValueError(f"{self.name}: unsteered model has no target score on demo {demo}")
            self.transfer_baselines[demo] = unsteered["logprob"]
        reference = self.transfer_baselines[demo]
        return [{"gain": ERROR_FITNESS, "exact": False}
                if score["error"] or not math.isfinite(score["logprob"])
                else {"gain": (score["logprob"] - reference) * score["tokens"], "exact": bool(score["exact"])}
                for score in scores]

    def rollout(self, sources, task, library=None):
        """Generate in full and score the target, with gains against the unsteered model on the same task."""
        rows = scored_rollouts(self.profile, self.prover, self.problem(self.name, task),
                               evaluation.generate_arc_scored_rollouts, None, [None, *sources],
                               self.bank(library or Library()), self.cfg)
        return rows[1:]

    def fit_need(self, demo, record, need, settings):
        """A fitted direction for a need on the run's own demo, cached by demo and need.

        The fitted directions join this runner's bank, so `bank(...)` returns them.
        Returns (direction names, note, strength) or None.
        """
        key = (demo, need)
        if key not in self.fit_cache:
            self.fit_cache[key] = self.profile.call("regret_fit", self.fit_own, demo, record, need, settings)
        return self.fit_cache[key]

    def fit_own(self, demo, record, need, settings):
        problem = self.isolated(demo)
        bank = self.bank(self.libraries.get(demo, Library()))
        fitted = fit_need_direction(self.prover, problem, record, need, settings, bank, self.cfg["batch_size"])
        if fitted is None:
            return None
        names = store_fitted(self.fitted_bank, self.fitted_labels, self.fitted_path, problem, need, fitted)
        self.report(f"Run · demo {demo} · Regret fit", {"text": fit_summary(need, fitted)})
        return tuple(names), f"fitted under {fitted['programs']} programs", fitted["strength"]


def own_entry(source, row, reuse):
    """A loop entry from a verified own-demo row. Transfer is filled later, for children that gain."""
    result = row["result"]
    logprob = result.get("demonstration_logprob")
    try:
        instructions = ga.instruction_count(source, reuse)
    except SyntaxError:
        instructions = 0.0
    return dict(
        source=source, error=row["error"], result=result, write_lines=row.get("write_lines", []),
        own=dict(gain=logprob["total_gain"] if logprob and not row["error"] else ERROR_FITNESS,
                 exact=bool(result.get("passed")), cells=result.get("demonstration_accuracy", 0.0)),
        transfer=None, instructions=instructions,
    )


def run_puzzles(puzzles, fields, cfg, *, run_curriculum, profile=False):
    timings = ArcProfile(fields["out"] / "profile.json" if profile else None)
    try:
        return timings.call("run", execute_puzzles, puzzles, fields, cfg, run_curriculum, timings)
    finally:
        timings.save()


def run_manifest(puzzles, fields, cfg, model):
    prover_adapter, writer_adapter = fields["prover_adapter"], fields["writer_adapter"]
    prompts = dict(cfg["prompts"])
    isolated_copy = prompts.pop("isolated_copy")
    # Existing traces already store this template in a separate manifest field.
    return dict(
        curriculum_version=8, model=fields["model"], revision=fields["revision"],
        config=dict(cfg, prompts=prompts), isolated_prompt=isolated_copy,
        prover=ga.adapter_digest(prover_adapter), writer=ga.adapter_digest(writer_adapter),
        evaluator=ga.cache_scope(model, ga.adapter_digest(prover_adapter), cfg),
        puzzle_hashes={name: hashlib.sha256(json.dumps(puzzle, sort_keys=True).encode()).hexdigest()
                       for name, puzzle in puzzles.items()},
    )


def execute_puzzles(puzzles, fields, cfg, run_curriculum, profile):
    import mlx.core as mx

    tasks = {name: stage_tasks(puzzle) for name, puzzle in puzzles.items()}
    model = profile.call("checkpoint_resolution", ga.checkpoint_path, fields["model"], fields["revision"])
    prover_adapter, writer_adapter = fields["prover_adapter"], fields["writer_adapter"]
    manifest = run_manifest(puzzles, fields, cfg, model)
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

        trace["run_settings"] = dict(
            generation_limit=fields["generations"], cache_dir=str(fields["cache_dir"]),
            prover_adapter=str(prover_adapter) if prover_adapter else None,
            writer_adapter=str(writer_adapter) if writer_adapter else None,
            require_bf16=fields["require_bf16"],
        )
        save = partial(ga.atomic_trace, path, trace)
        save()
        results = {}
        pending = {}
        for name, stages in tasks.items():
            state = trace["staged_arc"].setdefault(
                name, {CurriculumStage.LEARN: [], "visible_demo_count": len(stages["isolated"])})
            if CurriculumStage.FINAL_TEST in state:
                results[name] = migration_seeds(state)
            else:
                pending[name] = (stages, state)
        if not pending:
            log(f"Staged ARC evaluation already complete: {path}")
            return results

        log(f"ARC curriculum · {len(pending)} puzzle(s) to run · trace {path}")
        prover = profile.call("prover_load", load_frozen_model, model, prover_adapter, require_bf16=fields["require_bf16"])
        writer = prover if manifest["prover"] == manifest["writer"] else profile.call(
            "writer_load", load_frozen_model, model, writer_adapter, require_bf16=fields["require_bf16"])
        for name, (stages, state) in pending.items():
            if fields["generations"] > state.get("generation_budget", -1):
                state.pop("waiting_for_isolated_solves", None)
            state["generation_budget"] = fields["generations"]
            save()
            puzzle = PuzzleStages(name, stages, state, prover, TimedWriter(writer, profile), fields, cfg, trace, path, save,
                                  mx.random.seed, profile)
            results[name] = run_curriculum(
                stages, state, puzzle.learn_patterns, puzzle.evaluate, puzzle.evolve_held_out, save, report=puzzle.report,
                prepare_generalization=puzzle.prepare_generalization,
            )
        return results
