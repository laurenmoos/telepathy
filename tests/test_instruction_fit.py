from types import SimpleNamespace

import numpy as np
import pytest


def fake_model(width=16):
    mx = pytest.importorskip("mlx.core")
    pytest.importorskip("mlx_lm")

    def identity(h, *_):
        return h

    return SimpleNamespace(model=SimpleNamespace(embed_tokens=lambda ids: mx.eye(width)[ids] * 4.0,
                                                 layers=[identity, identity], norm=identity), lm_head=identity)


def test_fit_turns_the_direction_toward_the_promoted_token_and_leaves_held_positions():
    from telepathy.instructions import fit

    model = fake_model()
    sequence = [1, 2, 3, 4, 5, 6]
    # Outputs start at position 2: output index i is the state at position 2 + i.
    where = [False, False, False, True, False, False]
    start = np.zeros(16, dtype=np.float32)
    start[9], start[7] = 1.0, 0.3
    unit, history = fit.fit_direction(model, [[None, None]], lambda programs: None, sequence, 2, where, 1, 6.0, start,
                                      promote=[1], hold=[2], token=7, steps=15, rate=0.3)
    assert history[-1] < history[0]
    assert int(np.argmax(unit)) == 7
    states = fit.states_at(model, [[None]], lambda programs: None, sequence, 0, [3, 4])
    assert states.shape == (1, 2, 16)
