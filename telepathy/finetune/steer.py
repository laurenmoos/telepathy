"""The steerability fine-tune: train the model to respond to its own programs' writes.

From k_proofs runs in the programs mode, each good program (it ran, its proof passed, its approach
was new) gives a pair on the same statement:

    on    the prompt with the program's writes (FixedWrites)   ->  the program's proof
    off   the plain prompt                                     ->  the plain proof (if it passed)

The loss is the NLL of the proof on each side. So the writes come to select the new approach, and the
plain prompt keeps the plain one. The writes are replayed as fixed vectors (finetune/fixed_writes.py),
recorded by running each program once on the prompt pass with the frozen cache of the collection run.

Training goes on from ftsteer.resume (the program adapter), in the same LoRA layers (the last
num_layers). A pair is used only if all its writes come before the first LoRA layer, so the states the
read instructions see at the write layers do not change. Read instructions at the LoRA layers do
change: a cache from before this fine-tune is stale at those layers. The proof is learned after an
empty thinking block, as in the Lean records.

    telepathy/run.sh finetune-steer [--set ftsteer.runs=[runs/ft_prog/collect]] [--out runs/ft_steer]
"""
import json, os

import numpy as np

from ..setup.log import log
from ..setup.settings import settings, load_live
from .fixed_writes import FixedWrites

THINK = "<think>\n\n</think>\n\n"


def forward(model, ids, hook=None):
    """Logits [1, T, vocab] over ids, with hook(layer, h) after each layer (no KV cache)."""
    import mlx.core as mx
    from mlx_lm.models.base import create_attention_mask
    h = model.model.embed_tokens(mx.array([ids]))
    mask = create_attention_mask(h, None)
    for L, layer in enumerate(model.model.layers):
        h = layer(h, mask, None)
        if hook is not None:
            h = hook(L, h)
    return model.lm_head(model.model.norm(h))


def nll(model, ids, n_prompt, hook=None):
    """Mean NLL of ids[n_prompt:] given what comes before them."""
    import mlx.core as mx
    import mlx.nn as nn
    logits = forward(model, ids[:-1], hook)[0, n_prompt - 1:]
    return nn.losses.cross_entropy(logits, mx.array(ids[n_prompt:])).mean()


def pairs(live, results, cache, cfg):
    """[dict(prompt, on, off, deltas, top)]: prompt and replies as token ids; top: the highest write layer."""
    from ..eval.k_proofs import Problem
    from ..programs.runtime import Program
    tok = live.tok
    out = []
    for name, res in results.items():
        p = res.get("programs")
        if not p or not any(q.get("new") for q in p["proofs"]):
            continue
        pr = Problem(live, res["statement"], cache, cfg, 0, freeze=True)
        prompt = pr.view.ids + tok.encode(THINK, add_special_tokens=False)
        reply = lambda proof: tok.encode(f"```lean\n{proof.strip()}\n```<|im_end|>\n", add_special_tokens=False)
        for q in p["proofs"]:
            if not q.get("new"):
                continue
            prog = Program(q["program"], pr.view, pr.first, pr.last, pr.table, len(live.layers))
            live.prefill(pr.view.ids, prog)
            if not prog.deltas:
                continue
            out.append(dict(name=name, prompt=prompt, on=reply(q["proof"]), deltas=prog.deltas,
                            off=reply(p["plain"]["proof"]) if p["plain"]["passed"] else None,
                            top=max(L for L, _, _ in prog.deltas)))
    return out


def main(argv=None):
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten
    from ..instructions.cache import Cache
    cfg, a = settings(argv, extra=lambda ap: ap.add_argument("--out", default="runs/ft_steer"))
    sc = cfg["ftsteer"]
    os.makedirs(f"{a.out}/adapters", exist_ok=True)
    cache = Cache(cfg["cache"]["match"], cfg["cache"]["persist"], cfg["cache"]["patience"]).load(sc["cache_from"])
    live = load_live(dict(cfg, adapter=sc["resume"]))
    lc = json.load(open(f"{sc['resume']}/adapter_config.json"))
    first_lora = len(live.layers) - lc["num_layers"]
    results = {}
    for run in sc["runs"]:
        results.update(json.load(open(f"{run}/results.json")))
    data = pairs(live, results, cache, cfg)
    kept = [d for d in data if d["top"] < first_lora]
    log(f"{len(data)} pairs from {len({d['name'] for d in data})} statements; {len(kept)} write only before "
        f"the first LoRA layer ({first_lora}) and are used")
    if not kept:
        return

    model = live.model
    model.freeze()
    model.unfreeze(keys=["lora_a", "lora_b"], strict=False)
    model.train()
    opt = optim.Adam(learning_rate=sc["learning_rate"])

    def loss_fn(model, d):
        on = nll(model, d["prompt"] + d["on"], len(d["prompt"]), FixedWrites(d["deltas"]))
        if d["off"] is None:
            return on
        return on + nll(model, d["prompt"] + d["off"], len(d["prompt"]))

    step = nn.value_and_grad(model, loss_fn)
    rng = np.random.default_rng(0)
    for epoch in range(sc["epochs"]):
        total = 0.0
        for j in rng.permutation(len(kept)):
            loss, grads = step(model, kept[j])
            opt.update(model, grads)
            mx.eval(model.parameters(), opt.state)
            total += loss.item()
        log(f"epoch {epoch + 1}: mean loss {total / len(kept):.3f}")
    mx.save_safetensors(f"{a.out}/adapters/adapters.safetensors", dict(tree_flatten(model.trainable_parameters())))
    json.dump(lc, open(f"{a.out}/adapters/adapter_config.json", "w"))
    log(f"saved {a.out}/adapters")


if __name__ == "__main__":
    main()
