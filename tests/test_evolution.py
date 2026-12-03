import json
import random
from threading import Event
from types import SimpleNamespace

from telepathy.finetune.evolution import advance, initial_problem, schedule


def test_scheduler_keeps_gpu_busy_during_lean_and_returns_full_batches_in_order():
    second_submitted = Event()
    received = {}

    def work(name):
        rows = yield [f"{name}-1", f"{name}-2"], None
        received[name] = rows
        return name

    def submit(name, codes, scales):
        assert scales is None
        if name == "b":
            second_submitted.set()
        return codes

    def verify(name, rows):
        if name == "a":
            assert second_submitted.wait(5), "GPU did not submit the second batch while Lean waited"
        return [f"checked {row}" for row in rows]

    finished = list(schedule([(name, work(name)) for name in "ab"], submit, verify, workers=2))
    assert sorted(finished) == [("a", "a"), ("b", "b")]
    assert received == {name: [f"checked {name}-1", f"checked {name}-2"] for name in "ab"}


def test_generation_reuses_cache_and_merges_two_evaluated_parents():
    bank = {"a": (1,), "b": (2,)}
    problem = initial_problem("test", "theorem test : True := by", "features.npz", {})
    executions = []
    merged = "write('a', 1.0)\nwrite('b', 1.0)"

    def evaluate(sources, scales=None):
        executions.append((sources, scales))
        return [dict(passed=source == merged, family=["tactic:trivial"] if source == merged else [],
                     lean="Proof checked" if source == merged else f"Feedback for {source}", proof="trivial",
                     error=None, error_lines=[], write_lines=list(range(1, len(source.splitlines()) + 1)))
                for source in sources]

    class Writer:
        tok = SimpleNamespace(encode=lambda text, **kwargs: [])

        def view(self, messages, **kwargs):
            content = messages[-1]["content"]
            assert "Program A" in content and "Feedback for write('a', 1.0)" in content
            if "Program B" in content:
                assert "Merge these two programs into one" in content
                assert "Feedback for write('b', 1.0)" in content
            return SimpleNamespace(ids=[1 if "Program B" in content else 0])

        def generate_batch(self, prompts, *args):
            targets = ["write('a', 1.0)", merged, merged, "write('b', 2.0)"]
            return [(target if prompt == [1] else f"write('a', 1.0)\n=======\n{target}\n>>>>>>> REPLACE", 20)
                    for prompt, target in zip(prompts, targets, strict=True)]

    settings = dict(seed_count=2, population=2, mutations=1, crossovers=3, batch_size=4,
                    program_tokens=128, temperature=0.55, robustness=True)
    writer = Writer()
    advance(problem, bank, writer, evaluate, settings, random.Random(1))
    problem = json.loads(json.dumps(problem))  # Simulate restarting the process.
    advance(problem, bank, writer, evaluate, settings, random.Random(2))
    seeded, generation = problem["generations"]
    assert executions == [(["write('a', 1.0)", "write('b', 1.0)"], None),
                          ([merged], None), ([merged, merged], [0.8, 1.2])]
    assert [proposal["status"] for proposal in generation["proposals"]] == ["cached", "evaluated", "cached", "invalid"]
    assert generation["proposals"][-1]["error"] == "The crossover dropped all write targets from one parent."
    child = generation["survivors"][0]
    individual = problem["individuals"][child]
    assert individual["source"] == merged and individual["fitness"] > 1
    assert generation["proposals"][1]["parents"] == seeded["survivors"]
    assert len(problem["individuals"]) == 3
