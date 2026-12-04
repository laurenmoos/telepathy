import json
from pathlib import Path

from telepathy.eval.evolution_dashboard import snapshot


def test_evolution_snapshot_counts_cached_proposals_and_keeps_parentage(tmp_path):
    path = tmp_path / "evolution.json"
    proposal = {"operator": "crossover", "parents": ["a", "b"], "child": "c", "status": "evaluated"}
    problem = {
        "id": "theorem",
        "individuals": {"a": {"fitness": 1.0}, "b": {"fitness": 0.1}, "c": {"fitness": 1.5}},
        "generations": [{"number": 1, "starter": "a", "survivors": ["a", "c"], "robustness_checks": 2, "proposals": [
            proposal,
            {"operator": "mutation", "parents": ["a"], "child": "a", "status": "cached"},
            {"operator": "mutation", "parents": ["a"], "status": "invalid"},
        ]}],
    }
    path.write_text(json.dumps({"version": 1, "problems": [problem]}))

    data = snapshot(path)
    generation, = data["problems"][0]["generations"]
    assert generation["proposals"][0] == proposal
    assert generation["metrics"] == {"best": 1.5, "median": 1.25, "rollouts": 3, "cache_hits": 1, "invalid": 1}


def test_evolution_snapshot_distinguishes_waiting_from_invalid_trace(tmp_path):
    path = tmp_path / "evolution.json"
    assert snapshot(path)["status"] == "waiting"
    path.write_text('{"rounds": []}')
    assert snapshot(path)["status"] == "error"
    path.write_text('{"version": 1, "problems": []}')
    assert snapshot(path)["status"] == "ready"


def test_dashboard_panel_uses_each_theorems_best_and_shows_partial_coverage(tmp_path):
    def theorem(name, baseline, survivors):
        return {
            "id": name,
            "baseline": {"passed": baseline},
            "individuals": {
                "weak": {"fitness": -0.25, "lean": {"passed": False}},
                "seed": {"fitness": 0.25, "lean": {"passed": False}},
                "solved": {"fitness": 1.0, "lean": {"passed": True}},
            },
            "generations": [
                {"number": n, "survivors": keys, "proposals": []}
                for n, keys in enumerate(survivors)
            ],
        }

    path = tmp_path / "evolution.json"
    path.write_text(json.dumps({
        "version": 1,
        "manifest": {"statements": {"a": "A", "b": "B", "c": "C"}},
        "problems": [
            theorem("a", False, [["weak", "seed"], ["solved"], ["solved"]]),
            theorem("b", True, [["solved"]]),
        ],
    }))

    assert snapshot(path)["panel"] == {
        "theorems": 3,
        "baseline_checked": 2,
        "baseline_verified": 1,
        "previously_cracked": [],
        "generations": [
            {"number": 0, "completed": 2, "scored": 2, "verified": 1, "mean_best": 0.625, "newly_cracked": []},
            {"number": 1, "completed": 1, "scored": 1, "verified": 1, "mean_best": 1.0, "newly_cracked": ["a"]},
            {"number": 2, "completed": 1, "scored": 1, "verified": 1, "mean_best": 1.0, "newly_cracked": []},
        ],
    }


def test_dashboard_distinguishes_imported_proofs_from_new_solves(tmp_path):
    path = tmp_path / "evolution.json"
    path.write_text(json.dumps({"version": 1, "problems": [{
        "id": "cached_theorem",
        "baseline": {"passed": False},
        "individuals": {"a": {"fitness": 1.0, "lean": {"passed": True}}},
        "generations": [
            {"number": 0, "survivors": ["a"],
             "proposals": [{"operator": "archive", "status": "cached", "child": "a"}]},
            {"number": 1, "survivors": ["a"], "proposals": []},
        ],
    }]}))

    panel = snapshot(path)["panel"]
    assert panel["previously_cracked"] == ["cached_theorem"]
    assert [g["newly_cracked"] for g in panel["generations"]] == [[], []]
    assert [g["verified"] for g in panel["generations"]] == [1, 1]


def test_evolution_snapshot_shows_applied_changes_for_old_traces():
    data = snapshot(Path(__file__).resolve().parents[1] / "telepathy/eval/evolution_demo.json")
    proposal = data["problems"][0]["generations"][-1]["proposals"][0]
    assert "output" not in proposal
    against_a, against_b = proposal["changes"]
    assert against_a["reference"] == "p03"
    assert "+positivity" in against_a["proof_diff"]
    assert against_b["lean_verified_before"] is False
    assert against_b["lean_verified_after"] is True
