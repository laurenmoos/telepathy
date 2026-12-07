import math

from telepathy.search.fitness import fitness_parts, keep, score_generation, stop_reason, watched


def entry(state, gain, *, exact=False, transfer=None, instructions=1.0):
    return dict(source=state + str(gain), error=None, result={"state": state, "passed": exact},
                own={"gain": gain, "exact": exact, "cells": 1.0 if exact else 0.5},
                transfer=transfer, instructions=instructions)


def test_fitness_adds_transfer_and_charges_size_and_crowding():
    e = entry("g", 10.0, transfer={2: {"gain": 4.0, "exact": False}, 3: {"gain": -1.0, "exact": False}}, instructions=2)
    parts = fitness_parts(e, crowd=5, bank_size=100)
    assert parts == {"own": 10.0, "transfer": 3.0, "size": -2 * math.log(100), "crowding": -math.log(5)}


def test_crowding_counts_only_the_given_keys_and_watched_ignores_it():
    entries = {k: entry("same", 5.0) for k in ("a", "b", "c")} | {"d": entry("new", 5.0)}
    score_generation(entries, ["a", "b", "d"], bank_size=2)
    assert entries["a"]["components"]["crowding"] == -math.log(2)
    assert entries["d"]["components"]["crowding"] == 0.0
    assert watched(entries["a"]) == watched(entries["d"])


def test_an_own_exact_program_always_survives():
    entries = {"best": entry("x", 50.0), "exact": entry("y", -5.0, exact=True)}
    score_generation(entries, list(entries), bank_size=2)
    assert keep(entries, list(entries), 1) == ["exact"]


def test_stop_rules():
    def record(values):
        return {"generations": [{"best_watched": v, "survivors": []} for v in values]}
    assert stop_reason(record([0, 1.0, 1.2, 1.4, 1.6]), generations=10, patience=3, min_gain=0.5) == "flat"
    assert stop_reason(record([0, 1.0, 1.2, 1.4, 2.0]), generations=10, patience=3, min_gain=0.5) is None
    assert stop_reason(record(range(11)), generations=10, patience=3, min_gain=0.5) == "limit"
    assert stop_reason({"generations": []}, generations=10, patience=3, min_gain=0.5) is None


def test_solved_when_a_survivor_is_exact_on_own_and_every_demo():
    done = entry("s", 9.0, exact=True, transfer={2: {"exact": True}, 3: {"exact": True}})
    record = {"individuals": {"k": done},
              "generations": [{"best_watched": 1.0, "survivors": ["k"]}]}
    assert stop_reason(record, generations=10, patience=3, min_gain=0.5) == "solved"
    done["transfer"][3]["exact"] = False
    assert stop_reason(record, generations=10, patience=3, min_gain=0.5) is None
    done["transfer"] = None
    assert stop_reason(record, generations=10, patience=3, min_gain=0.5) is None


def test_the_baseline_grid_counts_as_one_program():
    entries = {"a": entry("base", 5.0), "b": entry("other", 5.0)}
    score_generation(entries, ["a", "b"], bank_size=2, baseline_grid="base")
    assert entries["a"]["components"]["crowding"] == -math.log(2)
    assert entries["b"]["components"]["crowding"] == 0.0


def test_error_entries_are_not_counted_in_the_grid_counts():
    bad = entry("same", 5.0)
    bad["error"] = "boom"
    entries = {"bad": bad, "a": entry("same", 5.0)}
    score_generation(entries, ["bad", "a"], bank_size=2)
    assert entries["bad"]["components"] == {"error": -1e9}
    assert entries["a"]["components"]["crowding"] == 0.0
