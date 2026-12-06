import hashlib
import json
import shutil
from types import SimpleNamespace

import numpy as np
import pytest

from telepathy.finetune import evolution
from telepathy.finetune.program_cache import ProgramCache


def test_two_runs_reuse_the_exact_table_baseline_and_individuals(tmp_path, monkeypatch):
    from telepathy.model import live

    class Frozen:
        def freeze(self):
            pass

        def eval(self):
            pass

    class FrozenLive:
        def __init__(self, *args):
            self.model = Frozen()

    monkeypatch.setattr(live, "Live", FrozenLive)
    from telepathy.tasks.lean import adapter

    monkeypatch.setattr(adapter, "Problem", lambda model, name, text, **kwargs:
                        SimpleNamespace(name=name, thm=text, statement=text, verify=lambda rows, **options: rows,
                                        **kwargs))
    calls = []

    def unsteered(*args, **kwargs):
        calls.append("baseline")
        return {"error": None, "proof": "simp", "passed": False, "lean": "unsolved",
                "error_lines": [0], "proof_token_ids": [23]}

    def discover(*args):
        calls.append("features")
        return {"b": (2, np.array([3, 5], dtype=np.float32), 0.3, 0.7),
                "a": (1, np.array([4, 9], dtype=np.float32), 0.2, 0.5)}

    def rollouts(prover, problem, codes, bank, *args, **kwargs):
        calls.append("rollouts")
        assert list(bank) == ["b", "a"]
        return [dict(passed=False, family=[], lean="unsolved", proof="simp", error=None,
                     error_lines=[0], write_lines=[1]) for _ in codes]

    monkeypatch.setattr(evolution, "run_proof", unsteered)
    monkeypatch.setattr(evolution, "seed_bank", discover)
    monkeypatch.setattr(evolution, "generate_rollouts", rollouts)
    model = tmp_path / "model"
    model.mkdir()
    (model / "model.safetensors").write_bytes(b"test checkpoint")
    cfg = dict(seed_count=2, population=2, mutations=1, crossovers=1, batch_size=2,
               program_tokens=120, proof_tokens=128, temperature=0.55, robustness=False, seed=0,
               layers=[1, 2], features_per_layer=1)
    args = SimpleNamespace(model=str(model), prover_adapter=None, writer_adapter=None, require_bf16=False,
                           generations=0, verify_workers=0, cache_dir=tmp_path / "cache", out=tmp_path / "first")
    statements = {"example": "theorem example : True := by"}
    evolution.run(args, statements, cfg)
    trace_path = args.out / "evolution.json"
    trace = json.loads(trace_path.read_text())
    first = trace["problems"][0]
    original_table = (args.out / first["feature_table"]).read_bytes()
    # A finished trace from before this feature can seed the shared cache.
    shutil.rmtree(args.cache_dir)
    del trace["manifest"]["evaluator"]
    trace_path.write_text(json.dumps(trace))
    evolution.run(args, statements, cfg)
    args.out = tmp_path / "second"
    evolution.run(args, statements, {**cfg, "population": 4, "temperature": 0.7})
    second = json.loads((args.out / "evolution.json").read_text())["problems"][0]

    assert calls == ["baseline", "features", "rollouts"]
    assert second["baseline"] == first["baseline"]
    assert second["individuals"] == first["individuals"]
    assert (args.out / second["feature_table"]).read_bytes() == original_table
    assert second["generations"][0]["baseline_rollouts"] == 0
    assert all(p["status"] == "cached" for p in second["generations"][0]["proposals"])

    args.out = tmp_path / "different-budget"
    evolution.run(args, statements, {**cfg, "proof_tokens": 256})
    assert calls == ["baseline", "features", "rollouts"] * 2

    args.out = tmp_path / "fresh-evaluations"
    evolution.run(args, statements, {**cfg, "reuse_evaluations": False})
    fresh = json.loads((args.out / "evolution.json").read_text())["problems"][0]
    assert fresh["baseline_cache_hit"] is True
    assert all(p["status"] == "evaluated" for p in fresh["generations"][0]["proposals"])
    assert calls == ["baseline", "features", "rollouts"] * 2 + ["rollouts"]

    def discover_spans(prover, problem, layers, count):
        table = discover()
        return table, {"b": "Goal: True", "a": "Binder: h"}

    from telepathy.tasks.lean import adapter

    monkeypatch.setattr(adapter, "discover_spans", discover_spans)
    calls.clear()
    span_cfg = {key: value for key, value in cfg.items() if key != "features_per_layer"}
    span_cfg.update(feature_method="theorem_spans", max_spans=2)
    for limit in (64, 96):
        args.out = tmp_path / f"spans-{limit}"
        evolution.run(args, statements, {**span_cfg, "proof_tokens": limit})
        record = json.loads((args.out / "evolution.json").read_text())["problems"][0]
        assert record["feature_labels"]["b"] == "Goal: True"
        assert record["feature_cache_hit"] is (limit == 96)
    assert calls == ["features", "baseline", "rollouts", "baseline", "rollouts"]

    args.out = tmp_path / "different-prompt"
    prompts = {**evolution.DEFAULT_PROMPTS, "prover": "Prove this theorem: {statement}"}
    evolution.run(args, statements, {**span_cfg, "proof_tokens": 96, "prompts": prompts})
    changed = json.loads((args.out / "evolution.json").read_text())
    assert changed["manifest"]["evaluator"]["prompt"].startswith("Prove this theorem: {statement}")
    assert changed["problems"][0]["feature_cache_hit"] is False
    assert changed["problems"][0]["generations"][0]["baseline_rollouts"] == 1


@pytest.mark.parametrize("identity", ["theorem example : True := by", "0" * 64])
def test_program_cache_separates_contexts_and_merges_publishers(tmp_path, identity):
    evaluator = {"proof_tokens": 128}
    cache = ProgramCache(tmp_path, identity, evaluator)
    competing = ProgramCache(tmp_path, identity, evaluator)
    changed_tokens = ProgramCache(tmp_path, identity, {"proof_tokens": 256})
    other_problem = ProgramCache(tmp_path, "other input", evaluator)
    legacy_key = json.dumps({"version": 1, "statement": identity, "evaluator": evaluator}, sort_keys=True)
    assert cache.directory.name == hashlib.sha256(legacy_key.encode("utf-8")).hexdigest()
    assert len({cache.directory, changed_tokens.directory, other_problem.directory}) == 3
    table = tmp_path / "original.npz"
    table.write_bytes(b"exact feature table")
    with cache.locked():
        cache.initialize({"proof": "simp"}, table)
    assert competing.feature_table.read_bytes() == table.read_bytes()
    assert not changed_tokens.feature_table.exists()
    a = dict(source="a", error=None, fitness=0.2)
    b = dict(source="b", error=None, fitness=1.0)
    cache.publish([a])
    competing.publish([b, dict(a, fitness=0.1), {"source": "error", "error": "rollout failed"}])
    assert cache.read()["individuals"] == {"a": a, "b": b}
    cache.feature_table.write_bytes(b"different feature table")
    with pytest.raises(ValueError, match="Feature table changed"):
        cache.read(verify_table=True)
