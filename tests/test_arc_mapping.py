from types import SimpleNamespace

from telepathy.tasks.arc.fitness import learning_candidates


def test_partial_and_distinct_programs_can_migrate():
    def entry(state, gain, fitness, *, passed=False):
        return dict(error=None, active_writes=[1], fitness=fitness,
                    result=dict(state=state, passed=passed),
                    staged_fitness=dict(cell_gain=gain, changed=True))

    individuals = {
        "copy": entry("input", 0, 10),
        "partial": entry("one", 0.5, 1),
        "same_partial": entry("one", 0.5, 0),
        "different": entry("two", 0, 2),
    }
    record = {"individuals": individuals, "baseline": {"result": {"state": "input"}}}
    assert learning_candidates(record, 3) == ["partial", "different", "copy"]


def test_cross_demo_selection_values_transfer_over_one_held_out_win():
    from telepathy.tasks.arc.curriculum_utils import choose_across_demos

    def row(source, accuracy):
        return dict(source=source, error=None, active_writes=[1], fitness=accuracy,
                    result=dict(state="grid", passed=accuracy == 1, demonstration_accuracy=accuracy))

    baseline = row(None, 0)
    entries = [row("single", 1), row("reusable", 0.6)]
    task = {}
    winner, metrics = choose_across_demos([task, task], {"baseline": baseline}, entries, (),
        lambda task, codes, likelihood: [baseline, row("single", 0), row("reusable", 1)], population=2)
    assert winner == "reusable"
    assert metrics["exact"] == 2


def test_a_baseline_and_last_wave_keep_the_full_batch(monkeypatch):
    from telepathy.finetune.rollout import generate_rollouts

    waves = []

    def mocked(prover, ids, codes, bank, first, limit, **kwargs):
        assert kwargs["fixed_batch"]
        waves.append(codes)
        return [("grid", [], {}) for _ in codes]

    monkeypatch.setattr("telepathy.finetune.rollout.generate_many", mocked)
    problem = SimpleNamespace(name="demo", ids=[1], first=0, prefix="", parse_reply=lambda text: text)
    baseline = generate_rollouts(None, problem, [None], {}, 128, 3, fixed_batch=True)
    candidates = generate_rollouts(None, problem, ["a", "b", "c", "d"], {}, 128, 3, fixed_batch=True)
    assert waves == [[None, None, None], ["a", "b", "c"], ["d", None, None]]
    assert len(baseline) == 1 and len(candidates) == 4


def test_a_program_does_not_get_transfer_credit_for_its_own_demo():
    from telepathy.tasks.arc.curriculum_utils import migration_scores

    def row(accuracy):
        return dict(error=None, result=dict(demonstration_accuracy=accuracy, passed=accuracy == 1))

    entries = [("learned-program", ("program", 0))]
    scores = migration_scores(entries, [[row(0), row(1)], [row(0), row(0)]])
    assert scores[0]["cell_gain"] == 0
    assert scores[0]["helped"] == 0
