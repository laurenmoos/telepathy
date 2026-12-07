"""The eval stage: practice the pooled functions on the held-out demo, then run the winner on the test.

No search happens here. The held-out output scores the finalists and nothing else.
"""

from typing import Callable

from .curriculum_utils import comparisons
from .library import Library
from .reporting import comparison_summary


def transfer_gain(function):
    """Mean gain on the folded demos other than the one the function was learned on, or None."""
    gains = [gain for demo, gain in function.gains.items() if demo != function.learned_on]
    return sum(gains) / len(gains) if gains else None


def finalists(library: Library, count: int) -> list[str]:
    """The `count` functions with the highest transfer gain. A function with none ranks last. Ties go by name."""
    def order(name):
        gain = transfer_gain(library.functions[name])
        return (gain is None, -(gain or 0.0), name)

    return sorted(library.functions, key=order)[:count]


def call(name):
    return f"{name}(everywhere, 1.0)"


def practice(names: list[str], library: Library, rollout_held_out: Callable[[list[str]], list[dict]]) -> dict:
    """Run each finalist once on the held-out demo. Pick by exact, then cell accuracy, then transfer gain."""
    if not names:
        raise ValueError("The eval stage has no functions to practice")
    sources = [library.link(call(name)) for name in names]
    rows = rollout_held_out(sources)
    results = []
    for name, source, row in zip(names, sources, rows, strict=True):
        result = {} if row.get("error") else row.get("result") or {}
        gain = transfer_gain(library.functions[name])
        results.append(dict(
            name=name, source=source, error=row.get("error"), exact=result.get("passed") is True,
            cell_accuracy=result.get("demonstration_accuracy", 0.0), transfer_gain=gain,
            logprob_gain=(result.get("demonstration_logprob") or {}).get("total_gain")))
    best = max(results, key=lambda item: (item["exact"], item["cell_accuracy"],
                                          item["transfer_gain"] if item["transfer_gain"] is not None
                                          else float("-inf")))
    return dict(winner=best["name"], source=best["source"], results=results)


def final_test(winner: dict, library: Library, rollout_final: Callable[[list[str]], list[dict]], *, task) -> dict:
    """Run the winner once, unchanged, on the puzzle's test. `rollout_final` returns the unsteered row first."""
    baseline, steered = rollout_final([library.link(winner["source"])])
    final = dict(program=winner["winner"], source=winner["source"], **comparisons(task, baseline, steered))
    final["summary"] = comparison_summary(final)
    return final
