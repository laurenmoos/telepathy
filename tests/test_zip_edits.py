import numpy as np
import pytest

from telepathy.instructions.zip_edits import edit_steps, zip_programs
from telepathy.programs.vector import VectorBatch, compile_program


def test_edit_trajectory_groups_uniform_columns_and_keeps_heterogeneous_cells_separate():
    steps = list(edit_steps([[3, 1], [3, 2]], [[4, 5], [4, 6]]))
    assert [(step.cells, step.before, step.after) for step in steps] == [
        (((0, 0), (1, 0)), 3, 4), (((0, 1),), 1, 5), (((1, 1),), 2, 6),
    ]
    assert steps[1].grid == [[4, 1], [4, 2]]
    assert steps[2].grid == [[4, 5], [4, 2]]
    with pytest.raises(ValueError, match="same shape"):
        list(edit_steps([[1]], [[2, 3]]))


def test_constructed_programs_use_only_the_selected_demos_cells_and_one_layer():
    bank = {"zip_d1_r0_c0@18": (18,), "zip_d1_r0_c1@18": (18,), "zip_d2_r0_c0@18": (18,)}
    programs = zip_programs(bank, 1, 2, [1, 3])
    assert len(programs) == 3
    assert "p == 1" in programs[0] and "p == 3" in programs[0]
    assert "zip_d2" not in programs[0]
    assert len(compile_program(programs[0], bank)) == 2
    with pytest.raises(ValueError, match="cannot redefine"):
        compile_program("reply_position = in_reply\nwrite('zip_d1_r0_c0@18', 1)", bank)


def test_reply_position_targets_same_next_token_in_prefill_and_cached_decode():
    mx = pytest.importorskip("mlx.core", exc_type=ImportError)
    bank = {"edit": (0, np.array([1.0], dtype=np.float32), 0.0, 1.0)}
    batch = VectorBatch(["write('edit', [2 if p == 1 else 0 for p in reply_position])"], bank, cap=4)
    full = batch.pass_([0], start=0, length=5, first=0, reply_from=3)
    incremental = batch.pass_([0], start=3, length=1, first=0, reply_from=3)
    assert np.asarray(full(0, mx.zeros((1, 5, 1)))).ravel().tolist() == [0, 0, 0, 2, 0]
    assert np.asarray(incremental(0, mx.zeros((1, 1, 1)))).ravel().tolist() == [2]
