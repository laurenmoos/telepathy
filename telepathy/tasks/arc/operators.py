"""Regret, mutation and crossover as operators for the generic loop.

Each operator reads the last generation's survivors from the record and returns children.
The starter is the first survivor. The crossover partner comes from `choose_partner` over the
survivors. Settings come from `cfg["run"]["breed"][operator]`.
"""
import ast
import json
from dataclasses import dataclass
from typing import Callable

from telepathy.finetune.evolution import choose_partner
from telepathy.finetune.program_search import conditional_candidates, instruction_mutations
from telepathy.programs.vector import compile_program, overlapping_writes
from telepathy.search.loop import Child
from telepathy.tasks.arc import regret
from telepathy.tasks.arc.function_search import (
    cross_calls, cross_conditions, interleave, mutate_conditions, mutate_numbers, mutate_writes,
    read_selected_operation, writer_candidate,
)
from telepathy.tasks.arc.functions import conditions_for, parse_operation_reply
from telepathy.tasks.arc.library import Library, called_names


@dataclass
class RunContext:
    demo: int
    pair: dict                    # {"input": grid, "output": grid} of the run's own demo
    bank: dict                    # init bank + library directions + this run's fitted directions
    library: Library
    writer: object | None
    cfg: dict                     # resolved settings; operator settings under cfg["run"]["breed"]
    # Regret fit, from ArcRunner.fit_need, per need: fit(need, record) returns
    # (direction names, note, strength) or None. It adds the fitted directions to `bank`.
    fit: Callable[[object, dict], object]


def _settings(ctx, operator):
    return ctx.cfg["run"]["breed"][operator]


def _survivors(record):
    history = record["generations"]
    entries = record["individuals"]
    keys = history[-1]["survivors"] if history else []
    return [key for key in keys if key in entries and not entries[key].get("error")]


def _partner(record, survivors, starter, rng):
    entries = record["individuals"]
    # `rank` in evolution.py reads `active_writes`, which the loop's entries do not carry.
    view = {key: dict(entries[key], active_writes=entries[key].get("active_writes", ())) for key in survivors}
    return choose_partner(view, survivors, starter, rng, grid_first=False)


def _known(record):
    return {entry["source"] for entry in record["individuals"].values()}


def _statement(ctx):
    """The run's own input as a puzzle statement. The target output stays out of it."""
    return json.dumps({"test": [{"input": ctx.pair["input"]}]})


def _colors(ctx):
    return [-1, *sorted({cell for row in ctx.pair["input"] for cell in row})]


def _overlaps(ctx, source):
    """With write-once on, a child whose writes can land on the same cell is dropped before its pass."""
    return (ctx.cfg.get("ban_overlapping_writes", False)
            and overlapping_writes(compile_program(source, ctx.bank), ctx.bank, _colors(ctx)) is not None)


def _calls_functions(source):
    return bool(called_names(ast.parse(source)))


def _limit(budget):
    """The `limit` argument for program_search generators: -1 never reaches 0, so it means no limit."""
    return -1 if budget is None else budget


def _collect(ctx, candidates, operator, parents, budget, seen, *, linked, details=None):
    """Take candidates until the budget is used. A linked child is relinked so equal programs match."""
    children = []
    for source in candidates:
        if budget is not None and len(children) >= budget:
            break
        if linked:
            try:
                source = ctx.library.link(source)
                if _overlaps(ctx, source):
                    continue
            except ValueError:
                continue
        if source in seen:
            continue
        seen.add(source)
        children.append(Child(source, operator, list(parents), dict(details or {})))
    return children


def instruction_labels(record, bank):
    """The probe labels of single instructions as {(name, strength): [Claim]}."""
    named = {}
    for key, items in record.get("labels", {}).items():
        name, at, strength = key.rpartition("@")
        if not at or name not in bank:
            continue          # a function name, or a direction this run does not have
        try:
            strength = float(strength)
        except ValueError:
            continue
        claims = named.setdefault((name, strength), [])
        for item in items:
            for value in item["claims"]:
                claim = regret.claim_from_json(value)
                if claim not in claims:
                    claims.append(claim)
    return {key: claims for key, claims in named.items() if claims}


def function_labels(record, library):
    """The probe labels of library functions as {linked call source: [Claim]}.

    The key is a program that calls the function once, which `regret.children` takes as a match.
    """
    named = {}
    for key, items in record.get("labels", {}).items():
        if key not in library.functions:
            continue
        claims = []
        for item in items:
            for value in item["claims"]:
                claim = regret.claim_from_json(value)
                if claim not in claims:
                    claims.append(claim)
        if claims:
            named[library.link(f"{key}(everywhere, 1.0)")] = claims
    return named


def make_regret(ctx):
    """Children that add one write aimed at what the best survivor got wrong."""

    def operator(record, budget, rng):
        settings = _settings(ctx, "regret")
        survivors = _survivors(record)
        if not survivors or budget == 0:
            return []
        entries = record["individuals"]
        best = survivors[0]
        if entries[best]["result"]["passed"]:
            return []
        general = ctx.cfg.get("annotation", {}).get("generalize", "least_general") == "least_general"
        search = settings.get("search", ())
        named = instruction_labels(record, ctx.bank) if "instructions" in search else {}
        if "functions" in search:
            named.update(function_labels(record, ctx.library))
        missing = regret.needs(ctx.pair["input"], ctx.pair["output"],
                               regret.grid_of(entries[best]["result"]["state"]), generalizing=general)
        found = regret.ranked_matches(missing, named)
        matched = {item[0] for item in found}
        unmatched = [need for need in missing if need not in matched]
        derive = settings.get("derive", "none")
        stems = {"write_color": "write", "target_color": "to_color"}
        derived = {}
        if derive == "fit":
            for need in unmatched if budget is None else unmatched[:budget]:
                fitted = ctx.fit(need, record)
                if fitted is not None:
                    derived[need] = fitted
        elif derive in stems:
            derived = regret.color_names(unmatched, ctx.bank, rng, ctx.cfg["layers"], stems[derive])
        strengths = [value for value in _settings(ctx, "probe").get("strengths", ()) if value > 0] or [1.0]
        made = regret.children(
            entries[best]["source"], best, found, derived, ctx.bank, rng, budget, strengths=strengths,
            colors=_colors(ctx), write_once=ctx.cfg.get("ban_overlapping_writes", False), known=_known(record),
            site_colors={(r, c): value for r, row in enumerate(ctx.pair["input"]) for c, value in enumerate(row)})
        return [Child(item["source"], "regret", item["parents"], item["details"]) for item in made]

    return operator


def make_mutation(ctx):
    """Edit one call argument or write of the best survivor."""

    def operator(record, budget, rng):
        survivors = _survivors(record)
        if not survivors or budget == 0:
            return []
        starter = survivors[0]
        source = record["individuals"][starter]["source"]
        seen = _known(record)
        if _calls_functions(source):
            conditions = conditions_for(_statement(ctx), ctx.bank, rng)
            candidates = interleave(mutate_conditions(source, ctx.bank, rng, conditions),
                                    mutate_numbers(source, ctx.bank, rng),
                                    mutate_writes(source, ctx.bank, rng))
            return _collect(ctx, candidates, "mutation", [starter], budget, seen, linked=True)
        candidates = instruction_mutations(source, ctx.bank, seen, rng, _limit(budget))
        return _collect(ctx, candidates, "mutation", [starter], budget, seen, linked=False)

    return operator


def _writer_child(ctx, record, survivors, conditions):
    """One crossover from the writer. Its reply is linked through the library before it is checked."""
    entries = record["individuals"]
    shortlist = {key: entries[key] for key in survivors}
    cfg = dict(ctx.cfg, function_statement=_statement(ctx))
    reply = writer_candidate(shortlist, None, ctx.writer, cfg, conditions, ctx.bank, library=ctx.library)
    details = {"writer": True, "shortlist": list(shortlist)}
    try:
        response = parse_operation_reply(reply)
        for field in ("replacement", "source"):
            if isinstance(response.get(field), str):
                ctx.library.link(response[field])
        selected, source = read_selected_operation(json.dumps(response), shortlist, ctx.bank, conditions)
        source = ctx.library.link(source)
        compile_program(source, ctx.bank)
        if _overlaps(ctx, source):
            raise ValueError("Two calls write the same cells. Give them conditions that cannot both hold.")
    except (ValueError, TypeError, SyntaxError, RecursionError) as error:
        return Child(None, "crossover", [], details | {"error": str(error)})
    return Child(source, "crossover", selected, details)


def make_crossover(ctx):
    """Combine the best survivor with a partner. On writer generations the writer proposes first."""

    def operator(record, budget, rng):
        settings = _settings(ctx, "crossover")
        survivors = _survivors(record)
        if not survivors or budget == 0:
            return []
        entries = record["individuals"]
        starter = survivors[0]
        partner = _partner(record, survivors, starter, rng)
        conditions = conditions_for(_statement(ctx), ctx.bank, rng)
        number = len(record["generations"])
        interval = settings.get("writer_interval", 4)
        seen = _known(record)
        children = []
        if (ctx.writer is not None and ctx.library.functions and interval and number > 0
                and number % interval == 0 and len(survivors) >= 2):
            child = _writer_child(ctx, record, survivors, conditions)
            children.append(child)
            if child.source is not None:
                seen.add(child.source)
        if partner is None:
            return children
        # The writer's child uses one crossover slot even when it is invalid.
        remaining = None if budget is None else max(0, budget - len(children))
        a, b = entries[starter]["source"], entries[partner]["source"]
        # The function crossovers also take raw writes, so one function parent is enough.
        # The conditional crossover reads plain write lines only.
        if _calls_functions(a) or _calls_functions(b):
            candidates = interleave(cross_conditions(a, b, ctx.bank, rng, conditions), cross_calls(a, b, ctx.bank, rng))
            return children + _collect(ctx, candidates, "crossover", [starter, partner], remaining, seen, linked=True)
        cap = settings.get("conditional")
        if cap is not None:
            remaining = cap if remaining is None else min(cap, remaining)
        if remaining == 0:
            return children
        candidates = conditional_candidates(a, b, ctx.bank, seen, rng, _limit(remaining))
        return children + _collect(ctx, candidates, "crossover", [starter, partner], remaining, seen, linked=False,
                                   details={"mode": "conditional"})

    return operator
