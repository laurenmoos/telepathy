import mlx.core as mx
import numpy as np

from telepathy.programs.vector import VectorBatch


def test_rejects_two_active_writes_at_the_same_layer_and_cell():
    direction = np.array([1.0], dtype=np.float32)
    bank = {"a@0": (0, direction, 0.0, 1.0, (0, 0)),
            "b@0": (0, direction, 0.0, 1.0, (0, 0))}
    codes = ["write('a@0', 1)\nwrite('b@0', 1)", "write('a@0', 1)\nwrite('a@0', -1)"]
    vector = VectorBatch(codes, bank, 4, ban_overlapping_writes=True)
    hook = vector.pass_([0, 1], 0, 1, 0, 0, output_cells=[[(0, 0)], [(0, 0)]])
    output = hook(0, mx.zeros((2, 1, 1)))
    assert output.reshape(-1).tolist() == [0.0, 0.0]
    status = hook.finish(output, [{}, {}])
    assert all(not applied and error == "Overlapping steering writes" for applied, error in status)
