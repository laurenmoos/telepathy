import numpy as np

from telepathy.programs.stream import Stream


def table():
    e = np.eye(4, dtype=np.float32)
    return {"a@1": (1, e[0], 0.0, 1.0), "b@2": (2, e[1], 0.0, 1.0)}


def run(code, h0, lenient=False, cap=None):
    import mlx.core as mx
    s = Stream(code, table(), 3, 0, h0.shape[0], 1, 2, lenient, cap)
    h = mx.array(h0[None])
    for L in range(3):
        h = s(L, h)
    return np.array(h[0]), s


def test_vm_rejects_unbounded_while_loops():
    s = Stream("while True:\n    pass", table(), 3, 0, 1, 0, 1)
    assert s.errors and "while" in s.errors[0]
