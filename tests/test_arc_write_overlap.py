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


def test_allows_non_overlapping_tokens_layers_and_mutually_exclusive_conditions():
    direction = np.array([1.0], dtype=np.float32)
    bank = {"a@0": (0, direction, 0.0, 1.0, (0, 0)),
            "b@0": (0, direction, 0.0, 1.0, (0, 1)),
            "c@1": (1, direction, 0.0, 1.0, (0, 0)),
            "d@0": (0, direction, 0.0, 1.0, (0, 0))}
    code = "\n".join([
        "write('a@0', [1 if color == 2 else 0 for color in input_color])",
        "write('d@0', [1 if color == 3 else 0 for color in input_color])",
        "write('b@0', 1)",
        "write('c@1', 1)",
    ])
    vector = VectorBatch([code], bank, 4, ban_overlapping_writes=True)
    hook = vector.pass_([0], 0, 2, 0, 0, output_cells=[[(0, 0), (0, 1)]], input_colors=[[2, 0]])
    output = hook(1, hook(0, mx.zeros((1, 2, 1))))
    assert output.reshape(-1).tolist() == [2.0, 1.0]
    assert hook.finish(output, [{}]) == [(True, None)]
