"""Collect residual-stream states at selected layers and token positions."""
import numpy as np


class Record:
    def __init__(self, layers, positions, inner=None):
        self.layers, self.positions, self.inner = set(layers), list(positions), inner
        self.states = {}

    def __call__(self, L, h):
        import mlx.core as mx
        if self.inner is not None:
            h = self.inner(L, h)
        if L in self.layers:
            self.states[L] = np.array(h[0, mx.array(self.positions)].astype(mx.float32))
        return h


def gather(live, ids, layers, positions, program=None):
    """The states at `layers` and `positions` after one prompt pass, and the next-token
    log-probabilities. With `program` (a hook), the program runs in the same pass."""
    rec = Record(layers, positions, program)
    lp = live.logprobs(live.prefill(ids, rec))
    return rec.states, lp
