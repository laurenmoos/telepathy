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
