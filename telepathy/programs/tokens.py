"""Token instructions: read instructions named by the token they make the model more ready to say.

`nlinarith@12` is the direction at layer 12 along which a change makes the model more ready to say
`nlinarith` next, at the last token before the proof (the J-lens vector J_L^T u_t of
instructions/jlens.py, taken there exactly). A token instruction goes in the same table that
Program takes, so programs read and write along it as along any read instruction.

    setup(live, statement)               the prompt up to "```lean\\n", and its problem positions
    token_table(live, ids, words, layers, states)
                                         {"word@L": (layer, direction, mean, spread)}
    score(live, ids, target, hook)       the summed log-probability of target after ids, with hook

    python -m telepathy.programs.tokens --set adapter=runs/ft_lean/adapters   (the gate)
"""
import json, re

import numpy as np

from ..tasks.lean import task as lean

SUFFIX = "```lean\n"
WORD = re.compile(r"[A-Za-z_][A-Za-z_0-9'.]*[?!]?")


def setup(live, statement):
    """(ids, first): the prompt as the model reads it with thinking off, up to "```lean\\n", and the
    position of the problem's first token."""
    task_prompt, part = lean.prompt(statement)
    view = live.view([{"role": "user", "content": task_prompt}], think=False)
    ids = view.ids + live.tok.encode(SUFFIX, add_special_tokens=False)
    return ids, view.position_of(view.text.index(part))


def name(word, L):
    return f"{word}@{L}"


def token_table(live, ids, words, layers, states):
    """states: {layer: [n, d]}, the plain states at the positions writes go to (for the spread)."""
    from ..instructions.jlens import LastToken, unembed
    lt = LastToken(live, ids, layers)
    firsts = [live.tok.encode(w, add_special_tokens=False)[0] for w in words]
    table = {}
    for L in layers:
        for w, u in zip(words, unembed(live, firsts)):
            v = lt.vjp(L, u)
            d = (v / np.linalg.norm(v)).astype(np.float32)
            x = states[L] @ d
            table[name(w, L)] = (L, d, float(x.mean()), max(float(x.std()), 1e-6))
    return table


def score(live, ids, target, hook=None):
    """The summed log-probability of the token ids `target` right after `ids`."""
    import mlx.core as mx
    from ..finetune.steer import forward
    logits = forward(live.model, ids + target[:-1], hook)[0, len(ids) - 1:].astype(mx.float32)
    lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    return float(sum(lp[i, t].item() for i, t in enumerate(target)))


class Span:
    """A hook: at layer L, add amount * spread * d at every position from `first` on."""

    def __init__(self, L, first, vec):
        self.L, self.first, self.vec = L, first, vec

    def __call__(self, L, h):
        import mlx.core as mx
        if L != self.L:
            return h
        delta = np.zeros(h.shape[1:], dtype=np.float32)
        delta[self.first:] = self.vec
        return h + mx.array(delta)[None].astype(h.dtype)


def first_tactic(proof):
    m = WORD.search(proof)
    return m.group(0) if m else ""


def pairs(fc, n, seed=0):
    """[(name, statement, [proofs])]: training statements of the Lean fine-tune with at least two
    passing proofs that start with different tactics."""
    from ..finetune.lean_data import eligible
    from ..finetune.verify import HEADER, statement_of
    by = {}
    for line in open("runs/ft_lean/data/train.jsonl"):
        r = json.loads(line)
        by.setdefault(r["statement"], []).append(r["completion"].split("```lean\n", 1)[1].rsplit("\n```", 1)[0])
    text = {re.search(r"theorem\s+(\S+)", x["formal_statement"]).group(1): x["formal_statement"]
            for x in eligible(fc)[1]}
    out = [(k, HEADER + "\n" + statement_of(text[k]), v) for k, v in sorted(by.items())
           if k in text and len({first_tactic(p) for p in v}) > 1]
    rng = np.random.default_rng(seed)
    return [out[i] for i in rng.permutation(len(out))[:n]]


def main(argv=None):
    """The gate: does a write along B@L raise the log-probability of B's first tactic, more than a
    random direction of the same size?"""
    from ..instructions.read import gather
    from ..setup.log import log
    from ..setup.settings import settings, load_live
    cfg, a = settings(argv, extra=lambda ap: (ap.add_argument("--pairs", type=int, default=5),
                                              ap.add_argument("--amount", type=float, default=3.0)))
    layers = cfg["read"]["layers"]
    live = load_live(cfg)
    rng = np.random.default_rng(0)
    gains = {("lens", L): [] for L in layers} | {("random", L): [] for L in layers}
    for nm, statement, proofs in pairs(cfg["ftlean"], a.pairs):
        ids, first = setup(live, statement)
        states, lp = gather(live, ids, layers, range(first, len(ids)))
        a_tac = live.tok.decode([int(lp.argmax())])
        b = next((p for p in proofs if not first_tactic(p).startswith(a_tac.strip()) and first_tactic(p)), None)
        if b is None:
            continue
        word = first_tactic(b)
        target = live.tok.encode(word, add_special_tokens=False)
        table = token_table(live, ids, [word], layers, states)
        base = score(live, ids, target)
        row = []
        for L in layers:
            _, d, _, spread = table[name(word, L)]
            g = score(live, ids, target, Span(L, first, a.amount * spread * d)) - base
            r = rng.standard_normal(len(d)).astype(np.float32)
            r /= np.linalg.norm(r)
            rs = float((states[L] @ r).std())
            gr = score(live, ids, target, Span(L, first, a.amount * rs * r)) - base
            gains[("lens", L)].append(g)
            gains[("random", L)].append(gr)
            row.append(f"L{L} {g:+.1f} (random {gr:+.1f})")
        log(f"{nm}: model starts {a_tac!r}; target {word!r}, log-prob {base:.1f}; gain: " + ", ".join(row))
    log("mean gain in the target's log-probability, per layer:\n" + "\n".join(
        f"  layer {L:>2}: token instruction {np.mean(gains[('lens', L)]):+.2f}, "
        f"random {np.mean(gains[('random', L)]):+.2f}" for L in layers))


if __name__ == "__main__":
    main()
