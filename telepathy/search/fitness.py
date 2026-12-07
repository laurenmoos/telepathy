"""One fitness for every task: own gain, transfer gain, size cost, and crowding cost.

This file works on plain entry dicts. It knows nothing about ARC or Lean.
"""
import math
from collections import Counter

ERROR_FITNESS = -1e9


def fitness_parts(entry, *, crowd, bank_size):
    """Return the four parts of the fitness of one entry. An entry with an error gets one part."""
    if entry.get("error"):
        return {"error": ERROR_FITNESS}
    transfer = entry.get("transfer")
    return {
        "own": entry["own"]["gain"],
        "transfer": sum(demo["gain"] for demo in transfer.values()) if transfer else 0.0,
        "size": -math.log(max(2, bank_size)) * entry["instructions"],
        "crowding": -math.log(max(1, crowd)),
    }


def watched(entry):
    """Fitness without the crowding part."""
    if entry.get("error"):
        return ERROR_FITNESS
    parts = entry["components"]
    return sum(value for name, value in parts.items() if name != "crowding")


def score_generation(entries, keys, bank_size, *, baseline_grid=None):
    """Count grids over keys, then write components and fitness for each key.

    Errors are not counted. The unsteered grid (baseline_grid) counts as one program.
    """
    grids = Counter(entries[key]["result"]["state"] for key in keys
                    if not entries[key].get("error")
                    and entries[key].get("result") and entries[key]["result"].get("state"))
    if baseline_grid:
        grids[baseline_grid] += 1
    for key in keys:
        entry = entries[key]
        state = (entry.get("result") or {}).get("state")
        crowd = grids[state] if state else 1
        entry["components"] = fitness_parts(entry, crowd=crowd, bank_size=bank_size)
        entry["fitness"] = sum(entry["components"].values())


def _own_exact(entry):
    return not entry.get("error") and bool(entry["own"]["exact"])


def keep(entries, keys, population):
    """Every own-exact entry first, then the rest by fitness. Cut at population, but keep all own-exact."""
    by_fitness = sorted(keys, key=lambda key: entries[key].get("fitness", ERROR_FITNESS), reverse=True)
    exact = [key for key in by_fitness if _own_exact(entries[key])]
    rest = [key for key in by_fitness if not _own_exact(entries[key])]
    return (exact + rest)[:max(population, len(exact))]


def ranked(entries):
    """Every key whose entry has no error: own-exact first, then by fitness."""
    keys = [key for key, entry in entries.items() if not entry.get("error")]
    return keep(entries, keys, len(keys))


def _solved(entry):
    transfer = entry.get("transfer")
    return (_own_exact(entry) and transfer is not None
            and all(demo["exact"] for demo in transfer.values()))


def stop_reason(record, *, generations, patience, min_gain):
    """Return "solved", "limit", "flat", or None."""
    history = record["generations"]
    if not history:
        return None
    last = history[-1]
    individuals = record.get("individuals", {})
    if any(_solved(individuals[key]) for key in last["survivors"] if key in individuals):
        return "solved"
    if len(history) - 1 >= generations:
        return "limit"
    if len(history) > patience:
        recent = history[-(patience + 1):]
        if all(later["best_watched"] - earlier["best_watched"] < min_gain
               for earlier, later in zip(recent, recent[1:])):
            return "flat"
    return None
