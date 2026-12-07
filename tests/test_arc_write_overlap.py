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


def test_static_check_uses_the_bound_cells_input_color():
    from telepathy.programs.vector import compile_program, overlapping_writes

    direction = np.array([1.0], dtype=np.float32)
    bank = {"cell@0": (0, direction, 0.0, 1.0, (0, 0)), "free@0": (0, direction, 0.0, 1.0)}
    code = "write('cell@0', 1.0)\nwrite('free@0', [2.0 if color == 1 else 0 for color in input_color])"
    writes = compile_program(code, bank)
    # Without the bound cell's color, the check must assume the cell could have input 1.
    assert overlapping_writes(writes, bank, [-1, 1, 3]) is not None
    # The bound cell has input 3, so the two writes never meet.
    assert overlapping_writes(writes, bank, [-1, 1, 3], {(0, 0): 3}) is None
    assert overlapping_writes(writes, bank, [-1, 1, 3], {(0, 0): 1}) is not None
