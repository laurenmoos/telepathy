from random import Random

import numpy as np

from telepathy.tasks.arc import regret


def test_least_general_generalization_stops_at_the_first_counterexample():
    # Two 3 -> 4 effects in the same column free only the row: the evidence never varied the column.
    same_column = [(0, 0, 3, 4), (1, 0, 3, 4)]
    claims = regret.generalize(same_column, regret.cells([[3, 1], [3, 2]], [[4, 1], [4, 2]]))
    assert [regret.describe(claim) for claim in claims] == ["(row *, col 1, input 3) → 4 · 2 cells"]
    # Effects that differ in row and column give the universal claim, if no cell contradicts it.
    effects = [(0, 0, 3, 4), (1, 1, 3, 4), (1, 0, 2, 6)]
    input_grid, output = [[3, 1], [2, 3]], [[4, 1], [6, 4]]
    claims = regret.generalize(effects, regret.cells(input_grid, output))
    assert [regret.describe(claim) for claim in claims] == [
        "(row *, col *, input 3) → 4 · 2 cells", "(row 2, col 1, input 2) → 6 · 1 cell"]
    # A cell with input 3 that kept its color is a counterexample, so the claim stays specific.
    contradicted = regret.generalize(effects[:2], regret.cells([[3, 3], [2, 3]], [[4, 3], [6, 4]]))
    assert len(contradicted) == 2
    # With generalization off, every effect stays its own claim.
    assert len(regret.generalize(effects, regret.cells(input_grid, output), enabled=False)) == 3


def test_needs_are_the_wrong_cells_generalized_against_the_target():
    missing = regret.needs([[3, 1], [3, 1]], [[4, 5], [4, 5]], [[4, 7], [4, 7]])
    assert [regret.describe(need) for need in missing] == ["(row *, col 2, input 1) → 5 · 2 cells"]
    # A grid of the wrong shape misses every cell.
    assert sum(len(need.cover) for need in regret.needs([[3]], [[4]], [[4, 4]])) == 1


def test_regret_proposes_a_matching_instruction_then_a_derived_direction():
    bank = {name: (0, np.ones(2, dtype=np.float32), 0.0, 1.0) for name in ("a@0", "to_color_5@0", "to_color_9@0")}
    missing = regret.needs([[3, 1]], [[4, 5]], [[3, 1]])
    named = {("a@0", 2.0): [regret.Claim(None, None, 3, 4, frozenset({(0, 0, 3, 4)}))]}
    found = regret.ranked_matches(missing, named)
    assert [(key, covered) for _, key, _, covered in found] == [(("a@0", 2.0), 1)]
    unmatched = [need for need in missing if need not in {item[0] for item in found}]
    derived = regret.color_names(unmatched, bank, Random(0), [0], "to_color")
    children = regret.children("write('a@0', 0.5)", "p1", found, derived, bank, Random(0), 2,
                               strengths=[1.0], colors=[-1, 1, 3], write_once=False, known=set())
    assert [child["details"]["via"] for child in children] == ["a@0 at 2.0 (1 cells)", "to_color_5@0 at 1.0 (derived)"]
    assert "[color == 3 for color in input_color]" in children[0]["source"]
    assert all(child["parents"] == ["p1"] for child in children)
    # A child that was already evaluated is not proposed again.
    again = regret.children("write('a@0', 0.5)", "p1", found, {}, bank, Random(0), 2,
                            strengths=[1.0], colors=[-1], write_once=False, known={children[0]["source"]})
    assert again == []


def test_target_color_directions_average_the_contrasts_of_cells_with_that_output():
    unit = np.array([1.0, 0.0], dtype=np.float32)
    other = np.array([0.0, 1.0], dtype=np.float32)
    bank = {
        "demo_1_cell_1_1@6": (6, unit, 0.0, 2.0, (0, 0)),
        "demo_2_cell_1_1@6": (6, other, 0.0, 2.0, (0, 0)),
        "demo_1_color_3_to_4@6": (6, unit, 0.0, 1.0),
    }
    demos = [{"input": [[3]], "output": [[4]]}, {"input": [[1]], "output": [[4]]}]
    derived, labels = regret.target_color_directions(bank, demos)
    assert list(derived) == ["to_color_4@6"]
    layer, direction, _, norm = derived["to_color_4@6"]
    assert layer == 6 and np.allclose(direction, [0.70710677, 0.70710677]) and np.isclose(norm, 2 ** 0.5)
    assert labels["to_color_4@6"] == "Mean contrast over 2 demo cell(s) whose output is 4"


def test_hindsight_keeps_what_a_child_did_even_when_it_missed():
    need_cells = [(0, 1, 1, 5), (1, 1, 1, 5)]
    parent = [[4, 1], [4, 1]]
    # Meant to write 5 in column 2; wrote 9 there instead.
    achieved, verdict = regret.hindsight([[3, 1], [3, 1]], [[4, 9], [4, 9]], parent, need_cells)
    assert verdict == "relabeled"
    assert [regret.describe(claim) for claim in achieved] == ["(row *, col 2, input 1) → 9 · 2 cells"]
    assert regret.hindsight([[3, 1], [3, 1]], [[4, 5], [4, 9]], parent, need_cells)[1] == "partly"
    assert regret.hindsight([[3, 1], [3, 1]], [[4, 5], [4, 5]], parent, need_cells)[1] == "confirmed"
    # Labels survive a round trip through the JSON trace.
    assert regret.claim_from_json(regret.claim_json(achieved[0])) == achieved[0]


def test_write_directions_compare_states_before_one_digit_with_states_before_others():
    from telepathy.tasks.arc.bound_instructions import add_write_directions

    before_5 = np.array([1.0, 0.0], dtype=np.float32)
    before_7 = np.array([0.0, 1.0], dtype=np.float32)
    bank, labels = {}, {}
    add_write_directions(bank, labels, {6: [(5, before_5), (5, before_5), (7, before_7)]})
    layer, direction, _, norm = bank["write_5@6"]
    assert layer == 6 and np.allclose(direction * norm, [1.0, -1.0])
    assert np.allclose(bank["write_7@6"][1] * bank["write_7@6"][3], [-1.0, 1.0])
    assert labels["write_5@6"].startswith("Before writing 5, minus before other digits, over 2 and 1")


def test_a_fitted_need_becomes_one_unconditioned_write_per_cell():
    direction = np.ones(2, dtype=np.float32)
    bank = {"a@1": (1, direction, 0.0, 1.0),
            "fit_cell_1_2@0": (0, direction, 0.0, 1.0, (0, 1)),
            "fit_cell_2_2@0": (0, direction, 0.0, 1.0, (1, 1))}
    need = regret.Claim(None, 1, 1, 5, frozenset({(0, 1, 1, 5), (1, 1, 1, 5)}))
    derived = {need: (("fit_cell_1_2@0", "fit_cell_2_2@0"), "fitted under 4 programs", 4.0)}
    child, = regret.children("write('a@1', 0.5)", "p1", [], derived, bank, Random(0), 2,
                             strengths=[1.0], colors=[-1, 1], write_once=True, known=set(),
                             site_colors={(0, 1): 1, (1, 1): 1})
    assert "write('fit_cell_1_2@0', 4.0)" in child["source"]
    assert "write('fit_cell_2_2@0', 4.0)" in child["source"]
    assert "input_color" not in child["source"]
    assert child["details"]["via"] == "fit_cell_1_2@0 and 1 more at 4.0 (fitted under 4 programs)"
    assert "instruction" not in child["details"]


def test_two_needs_that_differ_only_in_cover_get_different_fitted_names():
    from telepathy.tasks.arc.regret import Claim, fitted_name, is_fitted_name

    one = Claim(None, 0, 1, 5, frozenset({(0, 0, 1, 5)}))
    two = Claim(None, 0, 1, 5, frozenset({(0, 0, 1, 5), (1, 0, 1, 5)}))
    first, second = fitted_name("run1", one, 6, (0, 0)), fitted_name("run1", two, 6, (0, 0))
    assert first != second
    assert is_fitted_name(first) and is_fitted_name(second)
    assert fitted_name("run1", one, 6, (0, 0)) == first
