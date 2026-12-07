"""ARC's sequence: runs over the folds, then the eval stage (practice on the held-out demo, then the test).

The held-out demo's output reaches this file in one place only: the practice rollout.
"""

import random

from . import folds, probe, regret
from .curriculum_utils import prediction
from .eval_stage import final_test, finalists, practice
from .library import Library, promote
from .operators import RunContext, make_crossover, make_mutation, make_regret
from .reporting import ignore_summary, round_summary
from ...search import loop

# The spec's settings. Task 9 makes the config loader supply cfg["run"], cfg["across_runs"] and cfg["eval"].
DEFAULTS = {
    "run": {
        "breed": {
            "probe": {"budget": 2, "strengths": [0.5, 1.0, 2.0, -1.0]},
            "regret": {"budget": 2, "search": ["instructions", "functions"], "derive": "fit",
                       "fit": {"layer": 27, "strength": 4.0, "programs": 16, "steps": 12}},
            "mutation": {"budget": 3},
            "crossover": {"budget": 5, "conditional": 3, "writer_interval": 4},
        },
        "survivors": {"population": 10},
        "stop": {"generations": 10, "patience": 3, "min_gain": 0.5},
    },
    "eval": {"finalists": 10},
}

BREED_ORDER = ("probe", "regret", "mutation", "crossover")


def key_text(key):
    return "-".join(map(str, key))


def generalizing(cfg):
    return cfg.get("annotation", {}).get("generalize", "least_general") == "least_general"


def label_regret(record, generation, input_grid, *, generalizing):
    """Give each evaluated regret child its achieved label and a verdict. Return one log line per child."""
    entries = record["individuals"]
    lines = []
    for event in generation["proposals"]:
        if event.get("operator") != "regret" or event.get("child") not in entries:
            continue
        child, parent = entries[event["child"]], entries.get((event.get("parents") or [None])[0])
        if child.get("error") or parent is None or "need_cells" not in event:
            continue
        achieved, verdict = regret.hindsight(
            input_grid, regret.grid_of(child["result"]["state"]), regret.grid_of(parent["result"]["state"]),
            [tuple(cell) for cell in event["need_cells"]], generalizing=generalizing)
        event["achieved"] = [regret.describe(claim) for claim in achieved]
        event["achieved_claims"] = [regret.claim_json(claim) for claim in achieved]
        event["verdict"] = verdict
        did = " | ".join(event["achieved"][:2]) or "nothing"
        lines.append(f"{event['via']}: meant {event['need']} · did {did} · {verdict}")
    return lines


def library_for(key, runs):
    """The merged libraries of the runs on the key's proper prefixes, in order."""
    library = Library()
    for end in range(1, len(key)):
        library = library.merged(Library.from_json(runs[key_text(key[:end])]["library"]))
    return library


def open_record(runner, record_id, demo, key, save):
    """The run's record from the trace, or a new one with the unsteered baseline."""
    record = next((record for record in runner.trace["problems"] if record["id"] == record_id), None)
    if record is None:
        record = dict(id=record_id, demo=demo, run=list(key), baseline=runner.baseline(demo),
                      individuals={}, generations=[], labels={})
        runner.trace["problems"].append(record)
        save()
    return record


def one_run(key, puzzle, runner, cfg, library, layout, *, save, report):
    """Search on the key's last demo with the given library. Return the record and the stop reason."""
    demo = key[-1]
    pair = puzzle["train"][demo - 1]
    run = cfg.get("run", DEFAULTS["run"])
    breed = run["breed"]
    record_id = f"{runner.name}/run-{key_text(key)}"
    title = f"Run {key_text(key)} · demo {demo}"
    record = open_record(runner, record_id, demo, key, save)
    if not record["generations"]:
        report(title, {"text": f"start with {len(library.functions)} library functions"})

    def fit(need, record):
        result = runner.fit_need(key, record, need, breed["regret"]["fit"])
        ctx.bank.update(runner.bank(library, key))
        return result

    ctx = RunContext(demo, pair, runner.bank(library, key), library, runner.writer, dict(cfg, run=run), fit)
    strengths = breed["probe"]["strengths"]
    write_once = cfg.get("ban_overlapping_writes", False)
    operators = dict(
        probe=probe.make_probe(ctx.bank, library, demo, strengths, pair["input"], write_once=write_once),
        regret=make_regret(ctx), mutation=make_mutation(ctx), crossover=make_crossover(ctx))

    def seed(record, budget, rng):
        return probe.seed_children(ctx.bank, demo, strengths, library)

    def operators_for(number):
        runner.seed_model(random.Random(f"{cfg.get('seed', 0)}:{record_id}:{number}").randrange(2**32))
        if number == 0:
            return [("probe", seed, None)]
        return [(name, operators[name], breed[name]["budget"]) for name in BREED_ORDER]

    def after(record, generation):
        probe.record_labels(record, generation, pair["input"], generalizing=generalizing(cfg))
        lines = label_regret(record, generation, pair["input"], generalizing=generalizing(cfg))
        report(f"{title} · gen {generation['number']}", round_summary(pair["output"], record, generation))
        if lines:
            report(f"{title} · gen {generation['number']} · Regret labels", {"text": " ‖ ".join(lines)})

    reason = loop.run(record, operators_for, runner.evaluate_own(demo, library, layout.folded, run=key),
                      bank_size=lambda: len(ctx.bank), population=run["survivors"]["population"],
                      stop=run["stop"], seed=cfg.get("seed", 0), save=save, after=after)
    report(title, {"text": f"stopped: {reason}"})
    return record, reason


def grids_of(row):
    """A row in the shape `regret.function_effects` reads."""
    if row.get("error") or not (row.get("result") or {}).get("state"):
        return dict(error=row.get("error") or "no grid", grids=[])
    return dict(prediction(row), error=None)


def promote_survivors(key, record, puzzle, runner, library, layout, cfg):
    """Turn the run's survivors into functions, and run each fully once on the other folded demos."""
    demo = key[-1]
    survivors = record["generations"][-1]["survivors"] if record["generations"] else []
    bank = runner.bank(library, key)
    # Only the directions fitted in this run travel with its functions; later runs see them through the library.
    fitted_bank, fitted_labels = runner.fitted_for(key)
    kept = Library()
    for name in survivors:
        entry = record["individuals"][name]
        if entry.get("error") or not entry.get("write_lines"):
            continue
        try:
            function = promote(entry["source"], library, bank, learned_on=demo)
        except (ValueError, SyntaxError) as error:
            runner.report(f"Run {key_text(key)}", {"text": f"survivor {name} not promoted: {error}"})
            continue
        if function.name in kept.functions or function.name in library.functions:
            continue
        function.gains[demo] = entry["own"]["gain"]
        if entry["own"]["exact"]:
            function.exact.append(demo)
        function.directions = {direction: value for direction, value in function.directions.items()
                               if direction in fitted_bank}
        function.direction_labels = {direction: fitted_labels.get(direction, "") for direction in function.directions}
        kept.add(function)
    others = [other for other in layout.folded if other != demo]
    if not kept.functions or not others:
        return kept
    linked = library.merged(kept)
    names = list(kept.functions)
    sources = [linked.link(f"{name}(everywhere, 1.0)") for name in names]
    feedback = {source: [] for source in sources}
    unsteered, inputs = [], []
    for other in others:
        task = {"train": [puzzle["train"][d - 1] for d in layout.folded if d != other],
                "test": [puzzle["train"][other - 1]]}
        rows = runner.rollout(sources, task, linked, include_unsteered=True)
        unsteered.append(grids_of(rows[0]))
        inputs.append(task["test"][0]["input"])
        for name, source, row in zip(names, sources, rows[1:], strict=True):
            feedback[source].append(grids_of(row))
            if row.get("error"):
                continue
            result = row["result"]
            kept.functions[name].gains[other] = result["demonstration_logprob"]["total_gain"]
            if result.get("passed") is True:
                kept.functions[name].exact.append(other)
    named = regret.function_effects([dict(source=source, demos=demos) for source, demos in feedback.items()],
                                    unsteered, inputs, generalizing=generalizing(cfg))
    for name, source in zip(names, sources, strict=True):
        kept.functions[name].labels = [regret.describe(claim) for claim in named.get(source, [])][:4]
    return kept


def run_curriculum(puzzle, state, runner, cfg, *, save, report=ignore_summary):
    """Every run of every fold, then practice on the held-out demo, then the final test. Resumes from state."""
    layout = folds.layout(len(puzzle["train"]))
    if runner.held_out != layout.held_out:
        raise ValueError(f"The runner holds out demo {runner.held_out}, the layout demo {layout.held_out}")
    runs = state.setdefault("runs", {})
    for key in folds.run_keys(layout):
        if key_text(key) in runs:
            continue
        library = library_for(key, runs)
        record, reason = one_run(key, puzzle, runner, cfg, library, layout, save=save, report=report)
        kept = promote_survivors(key, record, puzzle, runner, library, layout, cfg)
        runs[key_text(key)] = dict(record=record["id"], library=kept.to_json(), reason=reason)
        save()
        report(f"Run {key_text(key)}", {"text": f"{len(kept.functions)} functions join the library"})

    pool = Library()
    for item in runs.values():
        pool = pool.merged(Library.from_json(item["library"]))
    folded = [puzzle["train"][demo - 1] for demo in layout.folded]
    if "practice" not in state:
        count = cfg.get("eval", DEFAULTS["eval"])["finalists"]
        held_out = {"train": folded, "test": [puzzle["train"][layout.held_out - 1]]}
        state["practice"] = practice(finalists(pool, count), pool,
                                     lambda sources: runner.rollout(sources, held_out, pool))
        save()
        report("Practice", {"text": f"winner {state['practice']['winner']} of {len(state['practice']['results'])}"})
    if "final_evaluation" not in state:
        task = {"train": list(puzzle["train"]), "test": puzzle["test"]}
        state["final_evaluation"] = final_test(
            state["practice"], pool, lambda sources: runner.rollout(sources, task, pool, include_unsteered=True),
            task=task)
        save()
        report("Final test", state["final_evaluation"]["summary"])
    return state["final_evaluation"]
