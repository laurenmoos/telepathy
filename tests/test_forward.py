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
