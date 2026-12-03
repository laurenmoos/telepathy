import pytest

mx = pytest.importorskip("mlx.core", exc_type=ImportError)
import mlx.nn as nn

from telepathy.model.forward import nll


class Layer(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.lin = nn.Linear(d, d)

    def __call__(self, h, mask, cache):
        return h + self.lin(h)


class Inner(nn.Module):
    def __init__(self, v, d):
        super().__init__()
        self.embed_tokens = nn.Embedding(v, d)
        self.layers = [Layer(d), Layer(d)]
        self.norm = nn.RMSNorm(d)


class Toy(nn.Module):
    def __init__(self, v=11, d=8):
        super().__init__()
        self.model = Inner(v, d)
        self.lm_head = nn.Linear(d, v)


def test_nll_counts_only_the_reply():
    mx.random.seed(0)
    m = Toy()
    ids = [1, 2, 3, 4, 5, 6]
    x = m.model.embed_tokens(mx.array([ids[:-1]]))
    for layer in m.model.layers:
        x = layer(x, None, None)
    logits = m.lm_head(m.model.norm(x))[0]
    lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    want = -(lp[3, 5] + lp[4, 6]) / 2
    assert abs(nll(m, ids, 4).item() - want.item()) < 1e-5


def test_writes_change_the_loss_and_flow_gradients_to_later_layers():
    mx.random.seed(0)
    m = Toy()
    ids = [1, 2, 3, 4, 5, 6]
    def w(layer, h):
        if layer == 0:
            h = h + 3 * (mx.arange(h.shape[1]) == 3)[None, :, None]
        return h
    assert abs(nll(m, ids, 4, w).item() - nll(m, ids, 4).item()) > 1e-4
    m.freeze()
    m.model.layers[1].unfreeze()
    _, g = nn.value_and_grad(m, lambda mm: nll(mm, ids, 4, w))(m)
    assert float(mx.abs(g["model"]["layers"][1]["lin"]["weight"]).sum()) > 0


def test_batched_writer_loss_preserves_per_reply_weight_and_mask():
    from telepathy.model import forward

    m = Toy()
    rows = [([1, 2, 3, 4, 5], 2, 0.5), ([6, 7, 8], 2, -1.0)]
    expected = 0.5 * nll(m, rows[0][0], 2) - nll(m, rows[1][0], 2)
    loss = getattr(forward, "batched_nll", None)
    assert loss is not None
    assert abs(loss(m, rows).item() - expected.item()) < 1e-5
    _, grads = nn.value_and_grad(m, loss)(m, rows)
    assert float(mx.abs(grads["lm_head"]["weight"]).sum()) > 0.0


def test_menu_loss_uses_only_legal_logits_at_each_prompt_end():
    from telepathy.model.forward import forward, menu_nll

    model = Toy()
    items = [([1, 2, 3], [4, 5], [1.0, -0.25]), ([2, 4], [1, 6, 7], [0.0, 0.5, 0.0])]
    expected = 0.0
    for ids, legal, weights in items:
        logits = forward(model, ids)[0, -1][mx.array(legal)]
        expected -= float(((logits - mx.logsumexp(logits)) * mx.array(weights)).sum())
    assert menu_nll(model, items).item() == pytest.approx(expected, abs=1e-5)
    _, grads = nn.value_and_grad(model, menu_nll)(model, items)
    assert bool(mx.all(mx.isfinite(grads["lm_head"]["weight"])))
