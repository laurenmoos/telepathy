import pytest

from telepathy.tasks.arc.folds import layout, run_keys


def test_four_demos_hold_out_the_last_and_fold_the_rest():
    lay = layout(4)
    assert lay.held_out == 4 and lay.folded == (1, 2, 3)
    assert [(f.runs, f.left_out) for f in lay.folds] == [((1, 2), 3), ((1, 3), 2), ((2, 3), 1)]
    assert run_keys(lay) == [(1,), (1, 2), (1, 3), (2,), (2, 3)]


def test_small_puzzles():
    assert [(f.runs, f.left_out) for f in layout(3).folds] == [((1,), 2), ((2,), 1)]
    assert [(f.runs, f.left_out) for f in layout(2).folds] == [((1,), None)]
    with pytest.raises(ValueError, match="at least two demonstrations"):
        layout(1)


def test_five_demos_share_the_runs_on_common_prefixes():
    lay = layout(5)
    assert lay.held_out == 5 and len(lay.folds) == 4
    assert run_keys(lay) == [(1,), (1, 2), (1, 2, 3), (1, 2, 4), (1, 3), (1, 3, 4), (2,), (2, 3), (2, 3, 4)]
