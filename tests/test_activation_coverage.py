import sys
from types import SimpleNamespace

import numpy as np

from telepathy.programs.vector import VectorBatch


def test_activation_coverage_counts_net_changes_after_masking_and_rounding(monkeypatch):
    mx = SimpleNamespace(**vars(np))
    mx.eval = lambda *arrays: None
    monkeypatch.setitem(sys.modules, "mlx", SimpleNamespace(core=mx))
    monkeypatch.setitem(sys.modules, "mlx.core", mx)
    table = {
        "readout": (0, np.array([1, 0], dtype=np.float32), 0.0, 1.0),
        "target": (1, np.array([1, 0], dtype=np.float32), 0.0, 1.0),
    }
    codes = [
        'write("target", [1 if x > 0 else 0 for x in read("readout")])',
        'write("target", 1)\nwrite("target", -1)',
        'write("target", 0.00001)',
    ]
    batch = VectorBatch(codes, table, cap=4, measure_activations=True)
    audits = [{}, {}, {}]
    hidden = np.array([[[1, 0], [1, 1], [-1, 1]]] * 3, dtype=np.float16)
    turn = batch.pass_([0, 1, 2], start=0, length=3, first=1, reply_from=2)
    actual = turn(1, turn(0, hidden))
    turn.finish(actual, audits)
    expected = {"eligible_vectors": 2, "changed_vectors": 1, "eligible_values": 4, "changed_values": 1}
    assert audits[0]["activation_counts"] == {1: expected}
    for audit in audits[1:]:
        assert audit["activation_counts"] == {1: dict(expected, changed_vectors=0, changed_values=0)}

    turn = batch.pass_([2, 0], start=3, length=1, first=1, reply_from=2)
    hidden = np.array([[[1, 1]], [[1, 1]]], dtype=np.float16)
    turn.finish(turn(1, turn(0, hidden)), [audits[2], audits[0]])
    assert audits[0]["activation_counts"] == {1: {
        "eligible_vectors": 3, "changed_vectors": 2, "eligible_values": 6, "changed_values": 2,
    }}
