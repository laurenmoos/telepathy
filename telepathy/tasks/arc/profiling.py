"""Opt-in elapsed-time profiling for an ARC run."""

from time import perf_counter

from ...finetune.program_cache import atomic_trace


class ArcProfile:
    def __init__(self, path=None):
        self.path = path
        self.timings = {}

    def call(self, label, function, *args, **kwargs):
        if self.path is None:
            return function(*args, **kwargs)
        start = perf_counter()
        try:
            return function(*args, **kwargs)
        finally:
            elapsed = perf_counter() - start
            timing = self.timings.setdefault(label, dict(calls=0, seconds=0.0, max_seconds=0.0))
            timing["calls"] += 1
            timing["seconds"] += elapsed
            timing["max_seconds"] = max(timing["max_seconds"], elapsed)

    def save(self):
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            atomic_trace(self.path, dict(clock="elapsed wall time", nested_timings=True, timings=self.timings))
