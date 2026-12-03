"""Last-token gradients for named activation directions."""
import contextlib

import numpy as np


@contextlib.contextmanager
def plain_attention(live):
    """MLX's fused attention for one query has no gradient. Inside this, attention is written out."""
    import mlx.core as mx
    mod = __import__(type(live.layers[0]).__module__, fromlist=["x"])
    fused = mod.scaled_dot_product_attention

    def sdpa(q, k, v, cache=None, scale=1.0, mask=None, **kw):
        rep = q.shape[1] // k.shape[1]
        if rep > 1:
            k, v = mx.repeat(k, rep, axis=1), mx.repeat(v, rep, axis=1)
        s = (q * scale) @ k.transpose(0, 1, 3, 2)
        return mx.softmax(s.astype(mx.float32), axis=-1).astype(v.dtype) @ v
    mod.scaled_dot_product_attention = sdpa
    try:
        yield
    finally:
        mod.scaled_dot_product_attention = fused


def layer_directions(live, ids, layers, unembedding):
    """Differentiate one next-token logit against additive writes at all requested layers."""
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache
    model = live.model.model
    cache = make_prompt_cache(live.model)
    if len(ids) > 1:
        live.prefill(ids[:-1], cache=cache)
        mx.eval([c.state for c in cache])
    last = model.embed_tokens(mx.array([[ids[-1]]]))
    which = {layer: i for i, layer in enumerate(layers)}
    zeros = [mx.zeros_like(last) for _ in layers]

    def with_writes(*writes):
        h = last
        for layer, block in enumerate(live.layers):
            h = block(h, None, cache[layer])
            if layer in which:
                h = h + writes[which[layer]]
        return model.norm(h)

    target = mx.array(unembedding).reshape(last.shape).astype(last.dtype)
    with plain_attention(live):
        _, gradients = mx.vjp(with_writes, zeros, [target])
        mx.eval(gradients)
    return {layer: np.array(gradient.astype(mx.float32)).reshape(-1)
            for layer, gradient in zip(layers, gradients)}


def unembed(live, tokens):
    """The unembedding rows of tokens, [len(tokens), d]."""
    import mlx.core as mx
    head = live.model.lm_head
    t = mx.array(list(tokens))
    if hasattr(head, "scales"):
        w = mx.dequantize(head.weight[t], head.scales[t], head.biases[t], head.group_size, head.bits)
    else:
        w = head.weight[t]
    return np.array(w.astype(mx.float32))
