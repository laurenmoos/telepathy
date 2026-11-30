"""Step 0 by the J-lens (Gurnee et al. 2026): candidate instructions that steer what the model says.

The J-lens at layer L maps a change in the state at layer L to the change in the final state
(after the last norm, which the unembedding reads): J_L = d h_final / d h_L. The lens vector of
token t is J_L^T u_t (u_t: the unembedding row of t). Pushing along it makes the model more ready
to say t.

The paper averages J over positions and a corpus. Here the write is at the last prompt token
only, so J is taken exactly there, on the problem at hand: the earlier tokens are fixed in the KV
cache, and J v (JVP) or J^T u (VJP) is one pass of one token through the later layers.

    forward(live, ids, hook)        the final states [B, T, d] after the last norm
    states(live, ids, layers)       the state at the last token at each layer
    LastToken(live, ids)            .jvp(L, v) = J_L v, .vjp(L, u) = J_L^T u, at the last token
    candidates(live, lt, diffs, k)  for each state difference and layer, the k tokens the
                                    difference most raises in the lens, and their lens vectors

The state differences come from three prompt passes: empty, the task's instructions only, and the
instructions with the problem. Their last tokens are the same text, so their states compare.
"""
import contextlib

import numpy as np


def forward(live, ids, hook=None):
    import mlx.core as mx
    from mlx_lm.models.base import create_attention_mask
    m = live.model.model
    h = m.embed_tokens(mx.array([ids]) if isinstance(ids, list) else ids)
    mask = create_attention_mask(h, None)
    for L, layer in enumerate(live.layers):
        h = layer(h, mask, None)
        if hook is not None:
            h = hook(L, h)
    return m.norm(h)


def states(live, ids, layers):
    """{layer: the state at the last token [d]}."""
    import mlx.core as mx
    out = {}

    def hook(L, h):
        if L in layers:
            out[L] = np.array(h[0, -1].astype(mx.float32))
        return h
    mx.eval(forward(live, ids, hook))
    return out


def states_at(live, ids, layer, positions):
    """The states at one layer and several positions, [len(positions), d]."""
    import mlx.core as mx
    out = {}

    def hook(L, h):
        if L == layer:
            out["x"] = np.array(h[0, mx.array(list(positions))].astype(mx.float32))
        return h
    mx.eval(forward(live, ids, hook))
    return out["x"]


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


class LastToken:
    """The exact J-lens at the last prompt token, on the problem at hand."""

    def __init__(self, live, ids, layers):
        import mlx.core as mx
        from mlx_lm.models.cache import make_prompt_cache
        self.live, self.n = live, len(ids) - 1
        self.cache = make_prompt_cache(live.model)
        live.prefill(ids[:-1], cache=self.cache)
        st = {}

        def hook(L, h):
            if L in layers:
                st[L] = h[:, -1:]
            return h
        forward(live, ids, hook)
        mx.eval(st, [c.state for c in self.cache])
        self.x = st

    def _f(self, L):
        m = self.live.model.model

        def f(x):
            h = x
            for l in range(L + 1, len(self.live.layers)):
                h = self.live.layers[l](h, None, self.cache[l])
            return m.norm(h)
        return f

    def _run(self, fn):
        import mlx.core as mx
        with plain_attention(self.live):
            out = fn()
            mx.eval(out)
        for c in self.cache:
            if c.offset > self.n:
                c.trim(c.offset - self.n)
        return out

    def jvp(self, L, v):
        import mlx.core as mx
        x = self.x[L]
        _, (t,) = self._run(lambda: mx.jvp(self._f(L), [x], [mx.array(v).reshape(x.shape).astype(x.dtype)]))
        return np.array(t.astype(mx.float32)).reshape(-1)

    def vjp(self, L, u):
        import mlx.core as mx
        x = self.x[L]
        _, (g,) = self._run(lambda: mx.vjp(self._f(L), [x], [mx.array(u).reshape(x.shape).astype(x.dtype)]))
        return np.array(g.astype(mx.float32)).reshape(-1)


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


def lens(live, y):
    """Logits of a change y in the final state, [vocab]."""
    import mlx.core as mx
    return np.array(live.model.lm_head(mx.array(y[None], dtype=mx.float32)).astype(mx.float32))[0]


def vocabulary(live, ids, n, top, temperature, seed):
    """The tokens a reply uses: the union of the top tokens at each position of one sampled reply
    of n tokens. Without it, the lens favours rare tokens, whose rise moves almost no probability."""
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache
    from mlx_lm.sample_utils import make_sampler
    mx.random.seed(seed)
    cache = make_prompt_cache(live.model)
    logits = live.model(mx.array([ids]), cache=cache)[:, -1]
    sample, vocab = make_sampler(temp=temperature, top_p=0.95, top_k=20), set()
    for _ in range(n):
        vocab |= set(np.argsort(-np.array(logits.astype(mx.float32))[0])[:top].tolist())
        y = sample(logits - mx.logsumexp(logits, axis=-1, keepdims=True)).item()
        logits = live.model(mx.array([[y]]), cache=cache)[:, -1]
    return np.array(sorted(vocab))


def candidates(live, lt, diffs, k, vocab=None):
    """[dict(layer, source, token, text, direction)]: for each difference (source -> {layer: vector})
    and layer, the k tokens (from vocab, if given) whose lens logits the difference raises most,
    with unit lens vectors."""
    out, seen = [], set()
    for source, by_layer in diffs.items():
        for L, dx in sorted(by_layer.items()):
            logits = lens(live, lt.jvp(L, dx))
            pool = np.arange(len(logits)) if vocab is None else vocab
            top = [int(t) for t in pool[np.argsort(-logits[pool])[:k]]]
            for t, u in zip(top, unembed(live, top)):
                if (L, t) in seen:
                    continue
                seen.add((L, t))
                v = lt.vjp(L, u)
                out.append(dict(layer=L, source=source, token=t, text=live.tok.decode([t]),
                                direction=v / np.linalg.norm(v)))
    return out


def lens_directions(live, lt, L, k):
    """The lens vectors of the k words the last token's state reads as at layer L (unit length)."""
    import mlx.core as mx
    x = np.array(lt.x[L].astype(mx.float32)).reshape(-1)
    words = [int(w) for w in np.argsort(-lens(live, lt.jvp(L, x)))[:k]]
    return [v / np.linalg.norm(v) for v in (lt.vjp(L, u) for u in unembed(live, words))]


def empowerment_directions(live, lt, L, p, k, K=64):
    """The k pushes at layer L that change the next-word distribution p most, and each in a
    different way: the top right singular vectors of F^(1/2) M. M holds the lens vectors of the K
    likeliest words (one VJP each), and F = diag(p) - p p^T is the Fisher matrix of p over them.
    For small pushes, the changes they cause are orthogonal, and the singular values rank them."""
    words = [int(w) for w in np.argsort(-p)[:K]]
    M = np.array([lt.vjp(L, u) for u in unembed(live, words)])
    q = p[words]
    lam, Q = np.linalg.eigh(np.diag(q) - np.outer(q, q))
    A = (Q * np.sqrt(np.clip(lam, 0, None))) @ Q.T @ M
    _, s, vt = np.linalg.svd(A, full_matrices=False)
    return list(vt[:k]), s[:k]


def directions(live, lt, L, p, method, k):
    if method == "lens":
        return lens_directions(live, lt, L, k)
    if method == "empowerment":
        return empowerment_directions(live, lt, L, p, k)[0]
    raise ValueError(f"unknown method {method!r}")


def sample_paths(live, ids, n, count, temperature, seed):
    """count plain chains of thought of n tokens after the prompt ids, each from its own seed."""
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache
    from mlx_lm.sample_utils import make_sampler
    sample, out = make_sampler(temp=temperature, top_p=0.95, top_k=20), []
    for i in range(count):
        mx.random.seed(seed + i)
        cache = make_prompt_cache(live.model)
        logits = live.model(mx.array([ids]), cache=cache)[:, -1]
        path = []
        for _ in range(n):
            y = sample(logits - mx.logsumexp(logits, axis=-1, keepdims=True)).item()
            path.append(y)
            logits = live.model(mx.array([[y]]), cache=cache)[:, -1]
        out.append(path)
    return out


def path_directions(live, prompt, paths, layers, spans, resamples, k, seed=0):
    """{(layer, span name): (k unit directions, singular values)}: the pushes on a span of prompt
    tokens that most change the distribution over whole chains of thought, each in a different
    way. spans: {name: [positions]}. A push on a span adds the same vector at each of its tokens.

    The Fisher information of a whole path is the expected sum over its steps of each step's Fisher
    information, given the path so far. One backward pass gives one sample of it: along a plain
    path, read teacher-forced, draw a fresh word y_t from each step's distribution p_t and take the
    gradient of sum_t log p_t(y_t) with respect to a push at every layer and position at once. The
    mean of g g^T over draws and paths estimates the Fisher matrix of the push. Steps where the next
    word is certain give gradients near zero, so the branch points carry the weight by themselves.
    A push v on a span changes the result by sum over its tokens of g_p . v, so the span's gradient
    is the sum of its tokens' gradients, from the same backward passes.
    The directions are the top right singular vectors of the stacked gradients."""
    import mlx.core as mx
    layers, T = list(layers), len(prompt)
    rng = np.random.default_rng(seed)
    grads = {(L, name): [] for L in layers for name in spans}
    for path in paths:
        ids = mx.array([prompt + path])
        e = live.model.model.embed_tokens(ids[:, :1])
        zero = [mx.zeros((1, T + len(path), e.shape[-1]), dtype=e.dtype) for _ in layers]
        lo, hi = T - 1, T - 1 + len(path)                 # the positions that predict the path

        def logp(deltas):
            hook = lambda L, h: h + deltas[layers.index(L)] if L in layers else h
            z = live.model.lm_head(forward(live, ids, hook)[:, lo:hi]).astype(mx.float32)
            return z - mx.logsumexp(z, axis=-1, keepdims=True)
        p = np.exp(np.array(logp(zero))[0])
        for _ in range(resamples):
            y = np.array([rng.choice(len(row), p=row / row.sum()) for row in p])
            pick = mx.array(y)
            g = mx.grad(lambda d: mx.take_along_axis(logp(d)[0], pick[:, None], axis=1).sum())(zero)
            mx.eval(g)
            for L, gl in zip(layers, g):
                gl = np.array(gl[0].astype(mx.float32))
                for name, span in spans.items():
                    grads[(L, name)].append(gl[list(span)].sum(0))
    out = {}
    for key, rows in grads.items():
        _, s, vt = np.linalg.svd(np.array(rows), full_matrices=False)
        out[key] = (list(vt[:k]), s[:k])
    return out


def step_gradients(live, prompt, paths, layers, resamples, min_entropy, seed=0):
    """{layer: [n, d]} and the steps they come from: at each step of each chain of thought where the
    next word is uncertain (entropy above min_entropy nats), sampled gradients of the rest of the
    path's log-probability with respect to the state at that step. The mean of g g^T over them is
    the Fisher matrix of the step's state: the directions in it that decide what the chain of
    thought does from there. One backward pass gives every step and layer at once."""
    import mlx.core as mx
    layers, T = list(layers), len(prompt)
    rng = np.random.default_rng(seed)
    rows, steps = {L: [] for L in layers}, []
    for i, path in enumerate(paths):
        ids = mx.array([prompt + path])
        e = live.model.model.embed_tokens(ids[:, :1])
        zero = [mx.zeros((1, T + len(path), e.shape[-1]), dtype=e.dtype) for _ in layers]
        lo, hi = T - 1, T - 1 + len(path)

        def logp(deltas):
            hook = lambda L, h: h + deltas[layers.index(L)] if L in layers else h
            z = live.model.lm_head(forward(live, ids, hook)[:, lo:hi]).astype(mx.float32)
            return z - mx.logsumexp(z, axis=-1, keepdims=True)
        p = np.exp(np.array(logp(zero))[0])
        ent = -(p * np.log(p + 1e-12)).sum(-1)
        at = [t for t in range(len(path)) if ent[t] > min_entropy]
        steps += [(i, t) for t in at]
        for _ in range(resamples):
            pick = mx.array(np.array([rng.choice(len(r), p=r / r.sum()) for r in p]))
            g = mx.grad(lambda d: mx.take_along_axis(logp(d)[0], pick[:, None], axis=1).sum())(zero)
            mx.eval(g)
            for L, gl in zip(layers, g):
                gl = np.array(gl[0].astype(mx.float32))
                rows[L] += [gl[lo + t] for t in at]
    return {L: np.array(r) for L, r in rows.items()}, steps
