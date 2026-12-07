"""Which demos the runs see: the last demo is held out, and each fold leaves one folded demo without a run."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Fold:
    runs: tuple[int, ...]         # 1-based demos, in order
    left_out: int | None


@dataclass(frozen=True)
class Layout:
    held_out: int
    folded: tuple[int, ...]
    folds: tuple[Fold, ...]


def layout(demo_count: int) -> Layout:
    """Hold out the last demo. With one folded demo there is one run and no demo left out."""
    if demo_count < 2:
        raise ValueError("An ARC puzzle needs at least two demonstrations: one folded and one held out")
    folded = tuple(range(1, demo_count))
    if len(folded) == 1:
        return Layout(demo_count, folded, (Fold(folded, None),))
    folds = tuple(Fold(tuple(demo for demo in folded if demo != left_out), left_out)
                  for left_out in reversed(folded))
    return Layout(demo_count, folded, folds)


def run_keys(layout: Layout) -> list[tuple[int, ...]]:
    """Each distinct run prefix, first seen first. A prefix's earlier runs come before it."""
    keys = {}
    for fold in layout.folds:
        for end in range(1, len(fold.runs) + 1):
            keys.setdefault(fold.runs[:end], None)
    return list(keys)
