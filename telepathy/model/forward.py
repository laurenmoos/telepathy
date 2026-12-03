"""MLX forward pass with an optional intervention hook and proof loss."""

def forward(model, ids, hook=None):
    """Logits [1, T, vocab] over ids, with hook(layer, h) after each layer (no KV cache)."""
    return forward_batch(model, [ids], hook)


def forward_batch(model, ids, hook=None, output_from=0, positions=None):
    """Logits for the requested suffix of equal-length token sequences."""
    import mlx.core as mx
    from mlx_lm.models.base import create_attention_mask
    h = model.model.embed_tokens(mx.array(ids))
    mask = create_attention_mask(h, None)
    for L, layer in enumerate(model.model.layers):
        h = layer(h, mask, None)
        if hook is not None:
            h = hook(L, h)
    selected = (h[:, output_from:] if positions is None else
                h[mx.arange(h.shape[0]), mx.array(positions)][:, None, :])
    return model.lm_head(model.model.norm(selected))


def nll(model, ids, n_prompt, hook=None):
    """Mean NLL of ids[n_prompt:] given what comes before them."""
    import mlx.core as mx
    import mlx.nn as nn
    logits = forward(model, ids[:-1], hook)[0, n_prompt - 1:]
    return nn.losses.cross_entropy(logits, mx.array(ids[n_prompt:])).mean()


def batched_nll(model, items):
    """Sum coefficient-weighted per-reply NLL, excluding prompts and right padding."""
    import mlx.core as mx
    import mlx.nn as nn

    width = max(len(ids) for ids, _, _ in items)
    tokens = mx.array([ids + [0] * (width - len(ids)) for ids, _, _ in items])
    output_from = min(n for _, n, _ in items) - 1
    starts = mx.array([n - 1 for _, n, _ in items])
    stops = mx.array([len(ids) - 1 for ids, _, _ in items])
    places = mx.arange(output_from, width - 1)[None, :]
    reply = (places >= starts[:, None]) & (places < stops[:, None])
    logits = forward_batch(model, tokens[:, :-1], output_from=output_from).astype(mx.float32)
    losses = nn.losses.cross_entropy(logits, tokens[:, output_from + 1:])
    means = mx.where(reply, losses, 0).sum(axis=-1) / (stops - starts)
    return (means * mx.array([coefficient for _, _, coefficient in items])).sum()


def menu_log_probs(model, items):
    """Log probabilities over legal actions, with zeros in padding positions."""
    import mlx.core as mx

    lengths = [len(ids) for ids, _, _ in items]
    width, options = max(lengths), max(len(tokens) for _, tokens, _ in items)
    prompts = [ids + [0] * (width - len(ids)) for ids, _, _ in items]
    next_logits = forward_batch(model, prompts, positions=[n - 1 for n in lengths])[:, 0].astype(mx.float32)
    choices = mx.array([tokens + [0] * (options - len(tokens)) for _, tokens, _ in items])
    active = mx.arange(options)[None, :] < mx.array([len(tokens) for _, tokens, _ in items])[:, None]
    scores = mx.where(active, mx.take_along_axis(next_logits, choices, axis=1), -mx.inf)
    return mx.where(active, scores - mx.logsumexp(scores, axis=1, keepdims=True), 0.0)


def menu_nll(model, items):
    import mlx.core as mx

    logp = menu_log_probs(model, items)
    options = logp.shape[1]
    weights = mx.array([coeffs + [0.0] * (options - len(coeffs)) for _, _, coeffs in items])
    return -(logp * weights).sum()
