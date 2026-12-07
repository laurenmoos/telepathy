"""Puzzle setup, evaluation, and checkpoints for the ARC curriculum."""

from functools import partial
import hashlib
import json
import math
import re
import time

import numpy as np

from .bound_instructions import extract_cell_instructions
from .introspection import traced
from .library import Library
from . import regret
from .profiling import ArcProfile, TimedWriter
from ...instructions.table import load_table, prompt_view, save_table
from ...log import log
from . import evaluation, task as arc
from ...model.live import load_frozen_model
from ...finetune import evolution as ga
from ...search.fitness import ERROR_FITNESS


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
    if cfg["run"]["breed"]["regret"]["derive"] == "target_color":
        derived, derived_labels = regret.target_color_directions(bank, visible_demos)
        bank.update(derived)
        labels.update(derived_labels)
    return bank, labels


def load_fitted(path):
    """One run's fitted regret directions live beside the table, so a resumed run can compile programs that use them."""
    if path.exists():
        return load_table(path, with_labels=True)
    return {}, {}


def run_text(run):
    return "-".join(map(str, run))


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


def store_fitted(fitted_bank, fitted_labels, fitted_path, stage, need, fitted):
    """Add one cell-bound entry per needed cell, all sharing the fitted direction, and save them.

    `stage` goes into each name, so two runs never give one name to two vectors.
    """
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
        # Directions fitted in each run, by run key text, loaded from the run's own file on first use.
        self.fitted = {}
        # The library each run scores against, so a fit compiles the run's programs.
        self.libraries = {}
        # Unsteered target score per folded demo, in its transfer task.
        self.transfer_baselines = {}

    def fitted_path(self, run):
        return self.path.parent / f"{self.name}-fitted-run-{run_text(run)}.npz"

    def fitted_for(self, run):
        """(bank, labels) of the directions fitted in one run. Other runs get them only through the library."""
        if run_text(run) not in self.fitted:
            self.fitted[run_text(run)] = load_fitted(self.fitted_path(run))
        return self.fitted[run_text(run)]

    def bank(self, library, run=None):
        """The init bank, then the library's directions, then the directions fitted in this run only."""
        return library.bank(self.init_bank) | (self.fitted_for(run)[0] if run else {})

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

    def refuse_held_out(self, demo):
        if demo == self.held_out:
            raise ValueError(f"{self.name}: the held-out demo {self.held_out} cannot be a run's own demo")

    def baseline(self, demo):
        """The unsteered entry on the run's own demo, cached in the trace state."""
        self.refuse_held_out(demo)
        baselines = self.state.setdefault("baselines", {})
        if str(demo) not in baselines:
            row, = scored_rollouts(self.profile, self.prover, self.isolated(demo), isolated_rollouts, None, [None],
                                   self.init_bank, self.cfg)
            if row["error"] or "demonstration_logprob" not in row["result"]:
                raise ValueError(f"{self.name}/demo-{demo}: unsteered model has no target score: {row['error']}")
            baselines[str(demo)] = row
            self.save()
        return baselines[str(demo)]

    def evaluate_own(self, demo, library, folded, *, run=None):
        """The loop's `evaluate` for a run on `demo`: own score, then transfer to the other folded demos.

        `run` is the run's key, which ends with `demo`. It defaults to `(demo,)`.
        """
        run = tuple(run or (demo,))
        if run[-1] != demo:
            raise ValueError(f"{self.name}: run {run_text(run)} is not a run on demo {demo}")
        self.refuse_held_out(demo)
        if self.held_out in folded:
            raise ValueError(f"{self.name}: the held-out demo {self.held_out} cannot be folded")
        self.libraries[run] = library
        others = [other for other in folded if other != demo]
        reuse = {name: sum(1 for other, gain in function.gains.items()
                           if other in folded and other != function.learned_on and gain > 0)
                 for name, function in library.functions.items()}

        def evaluate(sources):
            bank = self.bank(library, run)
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

    def rollout(self, sources, task, library=None, *, include_unsteered=False):
        """Generate in full and score the target, with gains against the unsteered model on the same task.

        With `include_unsteered`, the unsteered row comes first.
        """
        rows = scored_rollouts(self.profile, self.prover, self.problem(self.name, task),
                               evaluation.generate_arc_scored_rollouts, None, [None, *sources],
                               self.bank(library or Library()), self.cfg)
        return rows if include_unsteered else rows[1:]

    def fit_need(self, run, record, need, settings):
        """A fitted direction for a need on the run's own demo, cached by run and need.

        The fitted directions join this run's bank only, so `bank(library, run)` returns them.
        The outcome is kept in the trace state, so a resumed run does not fit the need again.
        Returns (direction names, note, strength) or None.
        """
        run = tuple(run)
        self.refuse_held_out(run[-1])
        fits = self.state.setdefault("fits", {}).setdefault(run_text(run), {})
        key = json.dumps(regret.claim_json(need))
        if key not in fits:
            fitted = self.profile.call("regret_fit", self.fit_own, run, record, need, settings)
            fits[key] = list(fitted) if fitted is not None else None
            self.save()
        return None if fits[key] is None else (tuple(fits[key][0]), *fits[key][1:])

    def fit_own(self, run, record, need, settings):
        demo = run[-1]
        problem = self.isolated(demo)
        bank = self.bank(self.libraries.get(run, Library()), run)
        fitted = fit_need_direction(self.prover, problem, record, need, settings, bank, self.cfg["batch_size"])
        if fitted is None:
            return None
        fitted_bank, fitted_labels = self.fitted_for(run)
        names = store_fitted(fitted_bank, fitted_labels, self.fitted_path(run), "run" + run_text(run).replace("-", "_"),
                             need, fitted)
        self.report(f"Run {run_text(run)} · demo {demo} · Regret fit", {"text": fit_summary(need, fitted)})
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
        curriculum_version=9, model=fields["model"], revision=fields["revision"],
        config=dict(cfg, prompts=prompts), isolated_prompt=isolated_copy,
        prover=ga.adapter_digest(prover_adapter), writer=ga.adapter_digest(writer_adapter),
        evaluator=ga.cache_scope(model, ga.adapter_digest(prover_adapter), cfg),
        puzzle_hashes={name: hashlib.sha256(json.dumps(puzzle, sort_keys=True).encode()).hexdigest()
                       for name, puzzle in puzzles.items()},
    )


def execute_puzzles(puzzles, fields, cfg, run_curriculum, profile):
    import mlx.core as mx

    for name, puzzle in puzzles.items():
        if len(puzzle["train"]) < 2:
            raise ValueError(f"{name}: an ARC puzzle needs at least two demonstrations")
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
        for name, puzzle in puzzles.items():
            state = trace["staged_arc"].setdefault(name, {})
            if "final_evaluation" in state:
                results[name] = state["final_evaluation"]
            else:
                pending[name] = puzzle
        if not pending:
            log(f"Staged ARC evaluation already complete: {path}")
            return results

        log(f"ARC curriculum · {len(pending)} puzzle(s) to run · trace {path}")
        prover = profile.call("prover_load", load_frozen_model, model, prover_adapter, require_bf16=fields["require_bf16"])
        writer = prover if manifest["prover"] == manifest["writer"] else profile.call(
            "writer_load", load_frozen_model, model, writer_adapter, require_bf16=fields["require_bf16"])
        for name, puzzle in pending.items():
            # The held-out demo is the last one: its output stays out of every run.
            runner = ArcRunner(name, puzzle["train"], len(puzzle["train"]), prover, TimedWriter(writer, profile),
                               fields, cfg, trace, path, save, mx.random.seed, profile)
            results[name] = run_curriculum(puzzle, runner.state, runner, cfg, save=save, report=runner.report)
        return results
