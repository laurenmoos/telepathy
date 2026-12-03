import numpy as np
import pytest

mx = pytest.importorskip("mlx.core", exc_type=ImportError)

from mlx_lm.models.qwen3 import Model, ModelArgs
from telepathy.instructions import jlens
from telepathy.model.live import Live
from telepathy.programs import stream


class NumericTokenizer:
    def decode(self, ids):
        return " ".join(str(token) for token in ids)


def tiny_qwen():
    mx.random.seed(17)
    live = Live.__new__(Live)
    live.model = Model(ModelArgs(model_type="qwen3", hidden_size=32, num_hidden_layers=2,
                                intermediate_size=64, num_attention_heads=4, num_key_value_heads=2,
                                head_dim=8, rms_norm_eps=1e-6, vocab_size=32,
                                max_position_embeddings=128, tie_word_embeddings=False, rope_theta=10000.0))
    live.layers, live.tok, live.stop = live.model.model.layers, NumericTokenizer(), {31}
    return live


def test_gpu_proof_batch_matches_independent_lanes():
    live = tiny_qwen()
    codes = ["write('a@0', 1.5)", None, "while True:\n    pass"]
    table = {"a@0": (0, np.arange(32, dtype=np.float32), 0.0, 0.1)}
    batch = getattr(stream, "generate_many", None)
    assert batch is not None
    rows = batch(live, [1, 2, 3], codes, table, 1, 4)
    for i, code in enumerate(codes):
        stats = {}
        text, errors = stream.generate(live, [1, 2, 3], code, table, 1, 4, stats=stats)
        assert rows[i] == (text, errors, stats)
    assert rows[0][2]["applied"] and not rows[1][2]["applied"]
    assert rows[2][2]["tokens"] == 0 and rows[2][1]


def test_greedy_decode_drops_finished_rows_and_keeps_their_remaining_cache():
    from mlx_lm.models.cache import KVCache

    class TwoProofs:
        layers = [object()]
        model = type("Model", (), {"layers": layers})()
        stop = {31}
        tok = NumericTokenizer()

        def __init__(self):
            self.widths = []
            self.remaining = []

        def prefill_batch(self, ids, hook, cache):
            assert isinstance(cache[0], KVCache)
            width = len(ids)
            self.widths.append(width)
            first = cache[0].keys is None
            if first:
                state = mx.arange(width).reshape(width, 1, 1, 1)
                cache[0].state = state, state, 1
            else:
                self.remaining = cache[0].keys.reshape(-1).tolist()
            next_tokens = [31, 4] if first else [31] * width
            return mx.arange(32)[None, :] == mx.array(next_tokens)[:, None]

    live = TwoProofs()
    rows = stream.generate_many(live, [1, 2, 3], [None, None], {}, 1, 4)
    assert [row[0] for row in rows] == ["", "4"]
    assert live.widths == [2, 1]
    assert live.remaining == [1]


def test_single_backward_pass_matches_layerwise_directional_derivatives():
    live = tiny_qwen()
    ids = [1, 2, 3]
    u = jlens.unembed(live, [4])[0]
    vjp = getattr(jlens, "layer_directions", None)
    assert vjp is not None
    gradients = vjp(live, ids, [0, 1], u)
    direction = np.random.default_rng(9).normal(size=32).astype(np.float32)
    direction /= np.linalg.norm(direction)
    epsilon = 0.002
    for layer, grad in gradients.items():
        def target_logit(change):
            def hook(L, h):
                if L == layer:
                    at_last = mx.arange(h.shape[1]) == h.shape[1] - 1
                    h = h + at_last[None, :, None] * mx.array(change * direction)[None, None, :]
                return h
            return live.prefill(ids, hook)[0, 4].item()
        measured = (target_logit(epsilon) - target_logit(-epsilon)) / (2 * epsilon)
        assert np.dot(grad, direction) == pytest.approx(measured, abs=0.002)
