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


def test_lines_in_any_order():
    h0 = np.zeros((3, 4), dtype=np.float32)
    h0[:, 1] = [0, 5, 5]
    # the write at layer 1 comes after a read at layer 2 in the code: allowed
    out, s = run('v = read("b@2")\nwrite("a@1", 2.0)\nwrite("b@2", [x for x in v])', h0)
    assert not s.errors
    assert out[0, 0] == 0 and list(out[1:, 0]) == [2, 2]        # only current tokens (from first=1)
    assert list(out[1:, 1]) == [10, 10]                         # b read 5 at layer 2, wrote +5


def test_higher_layer_reads_zero_before_its_layer():
    h0 = np.zeros((2, 4), dtype=np.float32)
    h0[:, 1] = 3
    out, s = run('v = read("b@2")\nwrite("a@1", v)', h0)
    assert not s.errors and list(out[1:, 0]) == [0]             # at layer 1, b@2 read as 0


def test_unknown_name_suggests():
    _, s = run('write("a@12", 1.0)', np.zeros((2, 4), dtype=np.float32))
    assert "did you mean 'a@1'" in s.errors[0]


def test_in_reply():
    out, s = run('write("a@1", [1.0 if r else 0.0 for r in in_reply])', np.zeros((4, 4), dtype=np.float32))
    assert list(out[:, 0]) == [0, 0, 1, 1]


def test_imports_are_dropped():
    out, s = run('import numpy as np\nfrom itertools import chain\nwrite("a@1", 1.0)', np.zeros((2, 4), dtype=np.float32))
    assert not s.errors and out[1, 0] == 1


def test_lenient_unknown_name_does_nothing():
    out, s = run('x = read("zz@1")\nwrite("zz@1", 5.0)\nwrite("a@1", 1.0 + x[0])', np.zeros((2, 4), dtype=np.float32), lenient=True)
    assert not s.errors and s.unknown == {"zz@1"} and out[1, 0] == 1 and out[1].sum() == 1


def test_cap_clips_the_summed_writes():
    out, s = run('write("a@1", 3.0)\nwrite("a@1", 3.0)\nwrite("b@2", -1.0)', np.zeros((2, 4), dtype=np.float32), cap=4.0)
    assert not s.errors and out[1, 0] == 4 and out[1, 1] == -1


def test_vm_rejects_unbounded_while_loops():
    s = Stream("while True:\n    pass", table(), 3, 0, 1, 0, 1)
    assert s.errors and "while" in s.errors[0]
