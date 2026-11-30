"""A program's writes, replayed as fixed vectors, for training through the prompt pass.

Program (programs/runtime.py) runs in a thread and reads the states as they come, so it cannot run
inside a gradient computation. Its writes, once recorded (Program.deltas), can: FixedWrites adds the
same vectors at the same layers and positions, and the forward pass stays differentiable.

    FixedWrites(program.deltas)    a hook for live.prefill, or for a training forward pass
"""
import numpy as np


class FixedWrites:
    def __init__(self, deltas):
        self.by_layer = {}
        for L, pos, v in deltas:
            self.by_layer.setdefault(L, []).append((pos, np.asarray(v, dtype=np.float32)))

    def __call__(self, L, h):
        import mlx.core as mx
        if L not in self.by_layer:
            return h
        delta = np.zeros(h.shape[1:], dtype=np.float32)
        for pos, v in self.by_layer[L]:
            delta[pos] += v
        return h + mx.array(delta)[None].astype(h.dtype)
