from random import Random

import pytest

from telepathy.search.loop import Child, generation, run


def fake_evaluate(sources):
    return [dict(source=s, error=None, result={"state": s, "passed": False},
                 own={"gain": float(len(s)), "exact": False, "cells": 0.0}, transfer=None, instructions=1.0)
            for s in sources]


def fresh():
    return dict(id="r", baseline={}, individuals={}, generations=[])


def test_each_operator_gets_its_own_budget_and_duplicates_are_cached():
    record = fresh()
    seen = []

    def op(name, n):
        def make(rec, budget, rng):
            seen.append((name, budget))
            return [Child(f"{name}{i}", name, []) for i in range(n)] + [Child("dup", name, [])]
        return make
    g = generation(record, [("probe", op("p", 2), 3), ("regret", op("r", 2), 3)], fake_evaluate,
                   bank_size=2, population=10, rng=Random(0))
    assert seen == [("p", 3), ("r", 3)]
    assert [p["status"] for p in g["proposals"]].count("cached") == 1
    assert len(record["individuals"]) == 5
    cached = [p for p in g["proposals"] if p["status"] == "cached"][0]
    assert record["individuals"][cached["child"]]["source"] == "dup"


def test_operator_list_is_cut_at_its_budget():
    record = fresh()
    many = lambda rec, budget, rng: [Child(f"s{i}", "m", []) for i in range(5)]
    generation(record, [("m", many, 2)], fake_evaluate, bank_size=2, population=10, rng=Random(0))
    assert sorted(record["individuals"]) == ["p00001", "p00002"]


def test_invalid_children_are_recorded_and_use_no_budget():
    record = fresh()
    op = lambda rec, budget, rng: [Child(None, "m", [], {"error": "overlap"}), Child("a", "m", []),
                                   Child("b", "m", [])]
    g = generation(record, [("m", op, 2)], fake_evaluate, bank_size=2, population=10, rng=Random(0))
    assert [p["status"] for p in g["proposals"]] == ["invalid", "evaluated", "evaluated"]
    assert g["proposals"][0]["error"] == "overlap"


def test_errors_are_not_survivors_and_best_watched_is_set():
    record = fresh()
    def evaluate(sources):
        entries = fake_evaluate(sources)
        entries[0]["error"] = "boom"
        return entries
    op = lambda rec, budget, rng: [Child("a", "m", []), Child("bbb", "m", [])]
    g = generation(record, [("m", op, None)], evaluate, bank_size=2, population=10, rng=Random(0))
    assert g["proposals"][0]["status"] == "error"
    assert g["survivors"] == ["p00002"]
    assert g["best_watched"] == pytest.approx(
        record["individuals"]["p00002"]["fitness"] - record["individuals"]["p00002"]["components"]["crowding"])


def test_generation_with_no_valid_child_still_counts_toward_stopping():
    record = fresh()
    def nothing(rec, budget, rng):
        return [Child(None, "mutation", [], {"error": "overlap"})]
    reason = run(record, lambda n: [("mutation", nothing, 3)], fake_evaluate, bank_size=lambda: 2,
                 population=10, stop=dict(generations=10, patience=3, min_gain=0.5), seed="0", save=lambda: None)
    assert reason == "flat" and len(record["generations"]) == 4


def test_run_resumes_after_a_failed_save():
    record = fresh()
    counter = iter(range(1000))
    def op(rec, budget, rng):
        return [Child(f"s{next(counter)}", "m", [])]
    def save():
        if len(record["generations"]) == 3:
            raise RuntimeError("disk")
    stop = dict(generations=5, patience=50, min_gain=0.0)
    args = (record, lambda n: [("m", op, 1)], fake_evaluate)
    kwargs = dict(bank_size=lambda: 2, population=10, stop=stop, seed="0", save=save)
    with pytest.raises(RuntimeError):
        run(*args, **kwargs)
    assert len(record["generations"]) == 3
    kwargs["save"] = lambda: None
    assert run(*args, **kwargs) == "limit"
    assert [g["number"] for g in record["generations"]] == [0, 1, 2, 3, 4, 5]


def test_a_cached_child_is_scored_again_with_this_generations_crowding():
    import math

    states = {"aaaaa": "S", "bb": "T", "c": "T"}

    def evaluate(sources):
        entries = fake_evaluate(sources)
        for entry in entries:
            entry["result"]["state"] = states[entry["source"]]
        return entries

    record = fresh()
    first = lambda rec, budget, rng: [Child("aaaaa", "m", []), Child("bb", "m", [])]
    record["generations"].append(generation(record, [("m", first, None)], evaluate, bank_size=2, population=1,
                                            rng=Random(0)))
    by_source = {entry["source"]: key for key, entry in record["individuals"].items()}
    assert record["generations"][0]["survivors"] == [by_source["aaaaa"]]
    assert record["individuals"][by_source["bb"]]["components"]["crowding"] == 0.0
    # "bb" comes back cached next to a new child with the same grid, so the two crowd each other.
    second = lambda rec, budget, rng: [Child("bb", "m", []), Child("c", "m", [])]
    generation(record, [("m", second, None)], evaluate, bank_size=2, population=10, rng=Random(0))
    cached = record["individuals"][by_source["bb"]]
    assert cached["components"]["crowding"] == pytest.approx(-math.log(2))
    assert cached["fitness"] == pytest.approx(sum(cached["components"].values()))
