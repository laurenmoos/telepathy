from collections import defaultdict

from telepathy.finetune.edit_editor import edit_cases, grade_edit


def test_edit_examples_have_disjoint_parents_and_valid_target_patches():
    train, held_out = edit_cases("train"), edit_cases("test")
    assert train and held_out
    assert {c.parent for c in train}.isdisjoint(c.parent for c in held_out)
    for case in train + held_out:
        assert grade_edit(case, case.patch) == "correct"


def test_grade_distinguishes_target_mismatch_from_invalid_patch():
    case = next(c for c in edit_cases("test") if c.kind == "replace")
    wrong = case.patch.replace(">>>>>>> REPLACE", case.parent.splitlines()[1] + "\n>>>>>>> REPLACE")
    assert grade_edit(case, wrong) == "target_mismatch"
    assert grade_edit(case, "write('unknown', 1)") == "invalid"


def test_request_arguments_change_the_answer_for_the_same_parent_and_edit_kind():
    for split in ("train", "test"):
        answers = defaultdict(set)
        for case in edit_cases(split):
            answers[case.parent, case.kind].add(case.expected)
        assert all(len(targets) > 1 for targets in answers.values())
