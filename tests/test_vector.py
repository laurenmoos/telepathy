import numpy as np
import pytest

mx = pytest.importorskip("mlx.core", exc_type=ImportError)

from telepathy.programs import vector
from telepathy.programs.stream import Stream, generate_many
from telepathy.finetune import program_search


def test_reply_position_targets_same_next_token_in_prefill_and_cached_decode():
    table = {"a": (0, np.array([1.0], dtype=np.float32), 0.0, 1.0)}
    batch = vector.VectorBatch(["write('a', [2 if p == 1 else 0 for p in reply_position])"], table, cap=4)
    full = batch.pass_([0], start=0, length=5, first=0, reply_from=3)
    incremental = batch.pass_([0], start=3, length=2, first=0, reply_from=3)
    assert np.asarray(full(0, mx.zeros((1, 5, 1)))).ravel().tolist() == [0, 0, 0, 2, 0]
    assert np.asarray(incremental(0, mx.zeros((1, 2, 1)))).ravel().tolist() == [2, 0]


def test_batched_rules_match_interpreter_with_aliases_gates_caps_and_prompt_boundary():
    table = {"a": (0, np.array([1, 0], dtype=np.float32), 0.0, 1.0),
             "b": (1, np.array([0, 1], dtype=np.float32), 0.0, 0.5)}
    codes = [
        'a = read("a")\namount = [6 if x > 0 and not reply else -0.5 for x, reply in zip(a, in_reply)]\n'
        'write("b", amount)\nwrite("b", 0.25)',
        'write("b", [2 * x if x < 0 else 0 for x in read("a")])',
    ]
    h = mx.array([[[9., 2.], [1., 0.], [-1., 0.]], [[9., 3.], [-1., 0.], [2., 1.]]])
    audits = [{}, {}]
    batch = vector.VectorBatch(codes, table, cap=4)
    turn = batch.pass_([0, 1], start=0, length=3, first=1, reply_from=2)
    actual = turn(1, turn(0, h))
    assert turn.finish(actual, audits) == [(True, None), (True, None)]
    expected = []
    for i, code in enumerate(codes):
        audit = {}
        vm = Stream(code, table, 2, 0, 3, 1, 2, cap=4, audit=audit)
        expected.append(vm(1, vm(0, h[i:i+1])))
        assert audits[i]["writes"] == audit["writes"]
    assert np.array(actual) == pytest.approx(np.array(mx.concatenate(expected)))


@pytest.mark.parametrize("code", [
    'write("a", [x for x in read("b")])',
    'write("b", [x for x in read("a") if x > 0])',
    'import os\nwrite("b", 1.0)',
    'write("b", exec("42"))',
])
def test_compiler_rejects_programs_outside_the_supported_subset(code):
    table = {"a": (0,), "b": (1,)}
    with pytest.raises(ValueError):
        vector.compile_program(code, table)


def test_vectorized_generation_matches_the_interpreter_including_fired_writes():
    from test_gpu_batch import tiny_qwen

    live = tiny_qwen()
    direction = np.arange(32, dtype=np.float32) / 32
    table = {"a": (0, direction, 0.0, 0.1), "b": (1, direction[::-1].copy(), 0.0, 0.1)}
    codes = ['write("a", 1.0)', 'write("b", [2.0 if a > 0 else -1.0 for a in read("a")])']
    old_audits, new_audits = [{}, {}], [{}, {}]
    old = generate_many(live, [1, 2, 3], codes, table, 1, 4, audits=old_audits, capture_tokens=True)
    new = generate_many(live, [1, 2, 3], codes, table, 1, 4, audits=new_audits,
                        capture_tokens=True, vectorized=True, measure_activations=True)
    assert new == old
    assert [audit.get("writes") for audit in new_audits] == [audit.get("writes") for audit in old_audits]
    assert [set(audit["activation_counts"]) for audit in new_audits] == [{0}, {1}]
    for audit in new_audits:
        counts, = audit["activation_counts"].values()
        assert 0 < counts["changed_vectors"] <= counts["eligible_vectors"]
        assert 0 < counts["changed_values"] <= counts["eligible_values"]


def test_conditional_crossover_selects_the_correct_parent_at_each_token():
    table = {"gate": (0, np.array([1., 0.]), 0.0, 1.0),
             "a": (1, np.array([1., 0.]), 0.0, 1.0),
             "b": (1, np.array([0., 1.]), 0.0, 1.0)}
    parent_a = "amount = read('gate')\nwrite('a', amount)"
    parent_b = "amount = [x + 3 for x in read('gate')]\nwrite('b', amount)\nwrite('b', 1)"
    child = program_search.conditional_crossover(parent_a, parent_b, table, "gate", 0)
    x = mx.array([[[2., 0.], [-1., 0.]]])
    batch = vector.VectorBatch([child], table, cap=4)
    turn = batch.pass_([0], start=0, length=2, first=0, reply_from=0)
    result = turn(1, turn(0, x))
    assert np.array(result) == pytest.approx(np.array([[[4., 0.], [-1., 3.]]]))


BANK = {"a@0": (0,), "b@0": (0,)}


def test_a_function_can_call_another_function():
    code = ("def fn_inner(where, strength):\n    write('a@0', [strength if here else 0 for here in where])\n"
            "def fn_outer(where, strength):\n    fn_inner(where, strength)\n    write('b@0', strength)\n"
            "fn_outer(everywhere, 1.0)")
    assert [op.name for op in vector.compile_program(code, BANK)] == ["a@0", "b@0"]


def test_a_call_cycle_is_rejected():
    code = ("def fn_one(x):\n    fn_two(x)\n    write('a@0', x)\n"
            "def fn_two(x):\n    fn_one(x)\nfn_one(1.0)")
    with pytest.raises(ValueError, match="cannot call themselves"):
        vector.compile_program(code, BANK)
