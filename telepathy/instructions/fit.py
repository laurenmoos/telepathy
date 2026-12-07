"""Fit one steering direction that adds to many programs.

The direction is added at one layer, with a fixed size, at the positions a caller marks. Each
program runs as a hook in the same pass, so the direction is fitted to the states those
programs produce, not to the unsteered model. The objective, summed over programs:

  - raise log P(token) at the `promote` output positions
  - keep log P(token) at the `hold` output positions where the program alone put it

Nothing here knows the task: positions and tokens come from the caller.
"""
import numpy as np


def output_logprobs(model, sequences, hook, output_from, positions, token):
    """log P(token) at `positions` (indices into the outputs from `output_from`), per sequence."""
    import mlx.core as mx

    from ..model.forward import forward_batch

    logits = forward_batch(model, sequences, hook, output_from=output_from).astype(mx.float32)
    logp = logits[:, mx.array(positions), token] - mx.logsumexp(logits[:, mx.array(positions)], axis=-1)
    return logp


def fit_direction(model, batches, hook_for, sequence, output_from, where, layer, size, start, *, promote, hold,
                  token, steps=12, rate=0.15, hold_weight=1.0):
    """A unit direction of fixed `size`, turned by gradient steps on the sphere.

    batches: lists of programs; hook_for(programs) makes a fresh hook that runs them, or None.
    where: bool per sequence position, where the direction is added.
    promote, hold: output indices (offsets from `output_from`). token: the token to raise.
    Returns (unit direction, objective per step).
    """
    import mlx.core as mx

    mask = mx.array(where)[None, :, None]
    positions = list(promote) + list(hold)
    up, kept = slice(0, len(promote)), slice(len(promote), len(positions))

    def logprobs(programs, vector):
        program = hook_for(programs)

        def hook(L, h):
            if program is not None:
                h = program(L, h)
            if vector is not None and L == layer:
                h = h + mx.where(mask, vector.astype(h.dtype), 0)
            return h

        return output_logprobs(model, [sequence] * len(programs), hook, output_from, positions, token)

    bases = [logprobs(programs, None)[:, kept] for programs in batches]
    mx.eval(*bases)
    unit = mx.array(start, dtype=mx.float32)
    unit = unit / mx.linalg.norm(unit)
    history = []
    for _ in range(steps):
        grad, total = mx.zeros_like(unit), 0.0
        for programs, base in zip(batches, bases, strict=True):
            def loss(u, programs=programs, base=base):
                out = logprobs(programs, size * u / mx.linalg.norm(u))
                held = ((out[:, kept] - base) ** 2).mean() if len(hold) else 0.0
                return -out[:, up].mean() + hold_weight * held

            value, g = mx.value_and_grad(loss)(unit)
            mx.eval(value, g)
            grad, total = grad + g, total + value.item()
        history.append(total / len(batches))
        tangent = grad - (grad @ unit) * unit
        unit = unit - rate * tangent / (mx.linalg.norm(tangent) + 1e-8)
        unit = unit / mx.linalg.norm(unit)
        mx.eval(unit)
    return np.array(unit, dtype=np.float32), history


def states_at(model, batches, hook_for, sequence, layer, positions):
    """Residual states at `layer` and sequence `positions`, one row block per program."""
    import mlx.core as mx

    from ..model.forward import forward_batch

    rows = []
    for programs in batches:
        program, seen = hook_for(programs), {}

        def hook(L, h, program=program, seen=seen):
            if program is not None:
                h = program(L, h)
            if L == layer:
                seen["h"] = np.array(h[:, mx.array(positions)].astype(mx.float32))
            return h

        forward_batch(model, [sequence] * len(programs), hook, output_from=len(sequence) - 1)
        rows.extend(seen["h"])
    return np.array(rows)
