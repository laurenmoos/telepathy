import pytest

from telepathy.finetune.program_search import (
    apply_diff, changed_lines, submitted_program, validate_submission,
)


def test_action_can_rewrite_several_writes_and_bind_shared_reads():
    bank = {"a": (0,), "b": (1,), "c": (2,)}
    parent = 'write("a", 1.0)\nwrite("b", 0.5)'
    child = submitted_program(
        '```python\nsignal = read("a")\nwrite("a", -1.0)\n'
        'write("b", [2 if x > 0 else 0 for x in signal])\nwrite("c", 1.0)\n```', bank)
    assert changed_lines(parent, child, bank) == [2, 3, 4]
    assert submitted_program('write("a", [x for x in read("c")])', bank) is None


def test_diff_preserves_unmentioned_lines_and_rejects_ambiguous_matches():
    bank = {"a": (0,), "b": (1,), "c": (2,)}
    parent = "write('a', 1.0)\nwrite('b', 1.0)\nwrite('c', 1.0)"
    patch = ("<<<<<<< SEARCH\nwrite('a', 1.0)\n=======\nwrite('a', -1.0)\n>>>>>>> REPLACE\n"
             "<<<<<<< SEARCH\nwrite('c', 1.0)\n=======\n>>>>>>> REPLACE")
    assert apply_diff(parent, patch, bank) == "write('a', -1.0)\nwrite('b', 1.0)"
    assert apply_diff(parent + "\nwrite('a', 1.0)", patch, bank) is None
    assert apply_diff(parent, patch.replace("write('c', 1.0)", "write('c', 2.0)"), bank) is None
    assert apply_diff(parent, patch + "\n" + patch, bank) is None
    assert apply_diff(parent, "write('a', -1.0)", bank) is None


def test_validation_exposes_why_a_program_was_rejected():
    bank = {"early": (6,), "late": (12,)}
    source, reason = validate_submission('write("early", [x for x in read("late")])', bank)
    assert source is None
    assert reason == "a write cannot read a later layer"


def test_vectorized_robustness_scales_each_program_independently():
    mx = pytest.importorskip("mlx.core", exc_type=ImportError)
    import numpy as np
    from telepathy.programs.vector import VectorBatch

    table = {"a": (0, np.array([1, 0], dtype=np.float32), 0., 1.)}
    batch = VectorBatch(['write("a", 2.0)'] * 2, table, cap=2, scales=[0.8, 1.2])
    result = batch.pass_([0, 1], 0, 1, 0, 1)(0, mx.zeros((2, 1, 2)))
    assert np.array(result) == pytest.approx(np.array([[[1.6, 0.]], [[2., 0.]]]))
