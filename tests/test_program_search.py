import random
from types import SimpleNamespace

import pytest

from telepathy.finetune.program_search import apply_diff, changed_lines, completion_training_items, search, submitted_program


def test_action_can_rewrite_several_writes_and_bind_shared_reads():
    bank = {"a": (0,), "b": (1,), "c": (2,)}
    parent = 'write("a", 1.0)\nwrite("b", 0.5)'
    child = submitted_program(
        '```python\nsignal = read("a")\nwrite("a", -1.0)\n'
        'write("b", [2 if x > 0 else 0 for x in signal])\nwrite("c", 1.0)\n```', bank)
    assert changed_lines(parent, child, bank) == [2, 3, 4]
    assert submitted_program('write("a", [x for x in read("c")])', bank) is None


def test_training_uses_the_sampled_program_tokens_and_rewards_its_ancestors():
    groups = [
        ("root", [1, 2], [("first", [22, 23], 0.0), ("second", [44], 0.0)]),
        ("first", [3], [("solution", [55, 56], 1.0), (None, [77], -0.05)]),
    ]
    items = completion_training_items(groups)
    coefficients = {tuple(ids): (prompt_len, weight) for ids, prompt_len, weight in items}
    assert coefficients[(1, 2, 22, 23)] == pytest.approx((2, 0.8 - 0.8 / 3))
    assert coefficients[(1, 2, 44)] == pytest.approx((2, -0.8 / 3))
    assert coefficients[(3, 55, 56)][1] > 0
    assert coefficients[(3, 77)][1] < 0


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


def test_search_scores_the_patched_program_and_trains_on_diff_tokens():
    bank = {"a": (0,), "b": (1,)}
    seed = 'write("a", 1.0)'
    patch = ('<<<<<<< SEARCH\nwrite("a", 1.0)\n=======\n'
             'write("a", -1.0)\nwrite("b", [x for x in read("a")])\n>>>>>>> REPLACE')

    class Writer:
        tok = SimpleNamespace(encode=lambda text, **kwargs: [7])

        def view(self, messages, **kwargs):
            assert "<<<<<<< SEARCH" in messages[-1]["content"]
            return SimpleNamespace(ids=[9, 8])

        def generate_batch(self, prompts, max_tokens, temperature, return_token_ids):
            assert prompts == [[9, 8, 7]]
            assert return_token_ids
            return [(patch.split("\n", 1)[1], 3, [10, 11, 12])]

    baseline = dict(error=None, passed=False, family=(), proof="bad", lean="unsolved")
    starter = dict(baseline, code=seed)
    record = dict(baseline=baseline, starter=starter, rounds=[])

    def run(codes, scales=None):
        assert scales is None
        assert len(codes) == 1
        assert changed_lines(seed, codes[0], bank) == [1, 2]
        return [dict(error=None, passed=True, family=("simp",), proof="simp", lean="",
                     write_lines=[1, 2], code=codes[0])]

    cfg = dict(archive_trials=1, archive_width=1, group=1, rollout_batch=1, temperature=1.0)
    result, examples = search(Writer(), SimpleNamespace(thm="theorem a : True := by", name="a"),
                              cfg, random.Random(0), bank, [], seed, record, run, lambda _: None)
    assert result["policy_mode"] == "program_diff"
    assert result["rounds"][0]["trials"][0]["edit"] == patch
    assert len(result["archive"]) == 1 and len(result["archive"][0]["source"].splitlines()) == 2
    assert len(examples) == 1
    assert examples[0][:2] == ([9, 8, 7, 10, 11, 12], 3)
    assert examples[0][2] > 0


def test_vectorized_robustness_scales_each_program_independently():
    mx = pytest.importorskip("mlx.core", exc_type=ImportError)
    import numpy as np
    from telepathy.programs.vector import VectorBatch

    table = {"a": (0, np.array([1, 0], dtype=np.float32), 0., 1.)}
    batch = VectorBatch(['write("a", 2.0)'] * 2, table, cap=2, scales=[0.8, 1.2])
    result = batch.pass_([0, 1], 0, 1, 0, 1)(0, mx.zeros((2, 1, 2)))
    assert np.array(result) == pytest.approx(np.array([[[1.6, 0.]], [[2., 0.]]]))
