import json
from types import SimpleNamespace

import numpy as np
import pytest

from telepathy.instructions import table
from telepathy.finetune import rl


def test_build_resumes_at_first_unfinished_proof(monkeypatch, tmp_path):
    examples = [("theorem a", "first"), ("theorem b", "second")]
    calls = []

    def contribution(live, statement, proof, words, layers):
        calls.append(proof)
        if proof == "second" and calls == ["first", "second"]:
            raise InterruptedError("simulated interruption")
        states = {3: np.array([[1., 0.], [3., 0.]])}
        directions = {"simp@3": np.array([1., 0.])}
        return states, directions

    monkeypatch.setattr(table, "proof_contribution", contribution, raising=False)
    with pytest.raises(InterruptedError):
        table.build_table(None, examples, ["simp"], [3], checkpoint_dir=tmp_path)
    assert {path.name for path in tmp_path.iterdir()} == {"00001.npz"}
    result = table.build_table(None, examples, ["simp"], [3], checkpoint_dir=tmp_path)
    assert calls == ["first", "second", "second"]
    layer, direction, mean, spread = result["simp@3"]
    assert (layer, mean, spread) == (3, 2.0, 1.0)
    assert direction.tolist() == [1.0, 0.0]


def test_writer_warmup_resumes_even_when_a_theorem_had_no_example(monkeypatch, tmp_path):
    entries = [("a", "statement A", "A", "B"), ("b", "statement B", "A", "B"),
               ("c", "statement C", "A", "B")]
    calls = []

    def collect(prover, entry, instructions, cfg):
        name = entry[0]
        calls.append(name)
        if name == "b" and calls == ["a", "b"]:
            raise InterruptedError("simulated interruption")
        record = None if name == "a" else dict(prompt=name, completion="program")
        return record, [{"theorem": name}]

    monkeypatch.setattr(rl, "collect_warmup_theorem", collect, raising=False)
    cfg = dict(warmup_theorems=3, warmup_candidates=2, proof_tokens=100)
    with pytest.raises(InterruptedError):
        rl.warmup(None, entries, {}, cfg, str(tmp_path))
    rl.warmup(None, entries, {}, cfg, str(tmp_path))
    assert calls == ["a", "b", "b", "c"]
    assert (tmp_path / "warmup.jsonl").read_text().count("\n") == 3


def test_completed_table_round_trips_without_a_sidecar(tmp_path):
    path = tmp_path / "table.npz"
    table.save_table({"simp@3": (3, np.array([1., 0.]), 2.0, 1.0)}, path)
    assert set(tmp_path.iterdir()) == {path}
    layer, direction, mean, spread = table.load_table(path)["simp@3"]
    assert (layer, direction.tolist(), mean, spread) == (3, [1.0, 0.0], 2.0, 1.0)


def test_warmup_relabels_verified_c_but_not_the_plain_proof(monkeypatch):
    problem = SimpleNamespace(name="t", thm="theorem t : True := by",
                              A="trivial", B="exact True.intro")
    prover = SimpleNamespace(view=lambda msgs, think: SimpleNamespace(text=msgs[0]["content"]))
    monkeypatch.setattr(rl, "Problem", lambda *args: problem)
    monkeypatch.setattr(rl, "run_proof", lambda *args: dict(proof="rfl"))
    attempts = [
        dict(passed=True, follows_target=False, error=None, proof="rfl", code="plain"),
        dict(passed=False, follows_target=False, error=None, proof="omega", code="unverified"),
        dict(passed=True, follows_target=False, error=None, proof="simp", code="steered"),
    ]
    select = getattr(rl, "select_warmup_record", None)
    assert select is not None
    record = select(prover, ("t", problem.thm, problem.A, problem.B), {}, {"proof_tokens": 60}, attempts)
    assert record["target"] == "C"
    assert "B:\nsimp" in record["prompt"] and "steered" in record["completion"]
    assert select(prover, ("t", problem.thm, problem.A, problem.B), {}, {"proof_tokens": 60}, attempts[:2]) is None


def test_warmup_upgrades_saved_attempts_without_collecting_again(monkeypatch, tmp_path):
    entries = [("a", "theorem a", "A", "B"), ("b", "theorem b", "A", "B")]
    cfg = dict(warmup_theorems=2, warmup_candidates=2, proof_tokens=60)
    monkeypatch.setattr(rl, "collect_warmup_theorem",
                        lambda _, entry, *args: (dict(prompt=entry[0]), [dict(proof="simp")]))
    rl.warmup(None, entries, {}, cfg, str(tmp_path))
    path = tmp_path / "warmup-progress/00001.json"
    old = json.loads(path.read_text())
    old.pop("selection_version")
    old["record"] = None
    path.write_text(json.dumps(old))

    def must_not_collect(*args):
        pytest.fail("the already saved attempts should not be generated again")

    monkeypatch.setattr(rl, "collect_warmup_theorem", must_not_collect)
    monkeypatch.setattr(rl, "select_warmup_record",
                        lambda _, entry, table, cfg, attempts: dict(prompt=attempts[0]["proof"], target="C"))
    rl.warmup(None, entries, {}, cfg, str(tmp_path))
    assert json.loads(path.read_text())["record"] == {"prompt": "simp", "target": "C"}
