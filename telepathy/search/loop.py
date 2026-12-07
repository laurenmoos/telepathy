"""The generic generation loop. It knows nothing about ARC or Lean.

An operator proposes children. The loop evaluates the new ones, scores them with
the shared fitness, and keeps the survivors.
"""
import random
from dataclasses import dataclass, field
from typing import Callable

from telepathy.search.fitness import ERROR_FITNESS, keep, score_generation, stop_reason, watched


@dataclass
class Child:
    source: str | None            # None means an invalid proposal
    operator: str
    parents: list[str]
    details: dict = field(default_factory=dict)


Operator = Callable[[dict, "int | None", random.Random], "list[Child]"]


def _ordered_unique(keys):
    return list(dict.fromkeys(keys))


def generation(record, operators, evaluate, *, bank_size, population, rng):
    """Run one generation. Add the new individuals to the record and return the generation dict."""
    individuals = record["individuals"]
    history = record["generations"]
    previous = history[-1] if history else None
    by_source = {entry["source"]: key for key, entry in individuals.items()}
    proposals = []
    fresh = []            # (proposal, child) for children to evaluate
    cached = []           # (proposal, source) for children already known
    for name, operator, budget in operators:
        used = 0
        for child in operator(record, budget, rng):
            base = dict(operator=child.operator, parents=list(child.parents))
            if child.source is None:
                proposals.append(dict(base, status="invalid", child=None, **child.details))
            elif child.source in by_source:
                key = by_source[child.source]
                proposal = dict(base, status="cached", child=key, **child.details)
                proposals.append(proposal)
                cached.append((proposal, child.source))
            elif budget is not None and used >= budget:
                continue
            else:
                used += 1
                by_source[child.source] = None   # a later duplicate in this generation is cached
                proposal = dict(base, status="evaluated", child=None, **child.details)
                proposals.append(proposal)
                fresh.append((proposal, child))
    entries = evaluate([child.source for _, child in fresh]) if fresh else []
    number = len(history)
    new_keys = []
    for (proposal, child), entry in zip(fresh, entries):
        key = f"p{len(individuals) + 1:05d}"
        entry.update(operator=child.operator, parents=list(child.parents), generation=number)
        individuals[key] = entry
        by_source[child.source] = key
        proposal["child"] = key
        if entry.get("error"):
            proposal["status"] = "error"
        else:
            new_keys.append(key)
    cached_keys = []
    for proposal, source in cached:
        proposal["child"] = by_source[source]
        cached_keys.append(proposal["child"])
    survivors_before = list(previous["survivors"]) if previous else []
    # A cached child joins the count, so it is scored again with this generation's crowding.
    counted = _ordered_unique(survivors_before + new_keys
                              + [key for key in cached_keys if not individuals[key].get("error")])
    baseline = record.get("baseline") or {}
    score_generation(individuals, counted, bank_size,
                     baseline_grid=(baseline.get("result") or {}).get("state"))
    survivors = keep(individuals, counted, population)
    if survivors:
        best = max(watched(individuals[key]) for key in survivors)
    else:
        best = previous["best_watched"] if previous else ERROR_FITNESS
    return dict(number=number, proposals=proposals, survivors=survivors, best_watched=best)


def run(record, operators_for, evaluate, *, bank_size, population, stop, seed, save,
        after=lambda record, generation: None):
    """Run generations until a stop rule fires. Return the reason. Resume from the saved record."""
    while True:
        reason = stop_reason(record, **stop)
        if reason:
            return reason
        number = len(record["generations"])
        rng = random.Random(f"{seed}:{record['id']}:{number}")
        result = generation(record, operators_for(number), evaluate, bank_size=bank_size(),
                            population=population, rng=rng)
        record["generations"].append(result)
        after(record, result)
        save()
