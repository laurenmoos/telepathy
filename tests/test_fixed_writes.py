import numpy as np
import pytest

from telepathy.finetune.fixed_writes import FixedWrites


def test_fixed_writes_add_at_their_layer_and_position():
    mx = pytest.importorskip("mlx.core")
    h = mx.zeros((1, 4, 3))
    fw = FixedWrites([(2, 1, np.array([1.0, 0, 0])), (2, 1, np.array([0, 2.0, 0])), (5, 3, np.ones(3))])
    assert np.array_equal(np.array(fw(0, h)), np.zeros((1, 4, 3)))
    out = np.array(fw(2, h))
    assert out[0, 1].tolist() == [1.0, 2.0, 0.0] and out[0, [0, 2, 3]].sum() == 0
    assert np.array(fw(5, h))[0, 3].tolist() == [1.0, 1.0, 1.0]


@pytest.mark.model
def test_replay_matches_the_program():
    from telepathy.setup.settings import settings, load_live
    from telepathy.programs.runtime import Program
    cfg, _ = settings([])
    live = load_live(cfg)
    v = live.view([{"role": "user", "content": "Prove that 71 % 3 = 2."}])
    last = len(v.ids) - 1
    d = np.random.default_rng(0).standard_normal(live.model.args.hidden_size).astype(np.float32)
    d /= np.linalg.norm(d)
    table = {"a": (12, d, 0.0, 5.0)}
    prog = Program('write("a", last, 2.0)\nwrite("a", 3, -1.0)', v, 0, last, table, len(live.layers))
    a = np.array(live.prefill(v.ids, prog))
    b = np.array(live.prefill(v.ids, FixedWrites(prog.deltas)))
    assert len(prog.deltas) == 2
    assert np.abs(a - b).max() < 1e-3
