"""Step 2 gate: does a write along a read instruction move the proof's first tactic?

For each held-out Lean Workbook statement, with thinking off, the model reads the task prompt, the
empty thinking block and "```lean\\n". The test then looks at the next token, and at the first
tactic word of a greedy first line. Single writes are compared with the plain pass:

    instruction   the read instructions shown to programs (cache.pick, built online on these
                  statements with the loaded model)
    random        random directions at the same layers: the control
    where         "last" (the last prompt token) or "all" (every token of the problem)
    amount        +-first_tactic.amount, in spreads (the std of the states along the direction
                  over the problem's tokens)

Per write it records the KL from the plain next-token distribution, whether the top token changes,
and the greedy first tactic. Nothing is checked by Lean.

    telepathy/run.sh first-tactic --set adapter=runs/ft_lean/adapters [--out runs/first_tactic]
"""
import json, os, re, time

import numpy as np

from ..instructions.cache import Cache
from ..setup.log import log
from ..setup.settings import settings, load_live
from .k_proofs import Problem

SUFFIX = "<think>\n\n</think>\n\n```lean\n"
WORD = re.compile(r"[A-Za-z_][A-Za-z_0-9'.]*[?!]?")


class Add:
    """A hook: add vec at layer L, at the given positions."""

    def __init__(self, L, positions, vec):
        self.L, self.positions, self.vec = L, positions, vec

    def __call__(self, L, h):
        import mlx.core as mx
        if L != self.L:
            return h
        delta = np.zeros(h.shape[1:], dtype=np.float32)
        delta[self.positions] += self.vec
        return h + mx.array(delta)[None].astype(h.dtype)


def first_line(live, ids, hook, n=24):
    """The greedy first line of the proof, and the next-token log-probabilities."""
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache
    cache = make_prompt_cache(live.model)
    logits = live.prefill(ids, hook, cache)
    lp = live.logprobs(logits)
    out = []
    for _ in range(n):
        y = int(mx.argmax(logits, axis=-1).item())
        if y in live.stop:
            break
        out.append(y)
        if "\n" in live.tok.decode(out):
            break
        logits = live.model(mx.array([[y]]), cache=cache)[:, -1]
    return live.tok.decode(out).split("\n")[0], lp


def tactic(line):
    m = WORD.search(line)
    return m.group(0) if m else ""


def kl(p_lp, q_lp):
    p = np.exp(p_lp)
    return float((p * (p_lp - q_lp)).sum())


def main(argv=None):
    from ..finetune.lean_data import held_out
    cfg, a = settings(argv, extra=lambda ap: ap.add_argument("--out", default="runs/first_tactic"))
    fc = cfg["first_tactic"]
    os.makedirs(a.out, exist_ok=True)
    live = load_live(cfg)
    cache = Cache(cfg["cache"]["match"], cfg["cache"]["persist"], cfg["cache"]["patience"])
    rng = np.random.default_rng(0)
    suffix = live.tok.encode(SUFFIX, add_special_tokens=False)
    rows, t0 = [], time.time()
    for i, (name, statement) in enumerate(held_out(cfg["ftlean"], fc["problems"], fc["offset"]).items()):
        pr = Problem(live, statement, cache, cfg, i)
        ids = pr.view.ids + suffix
        plain_line, plain_lp = first_line(live, ids, None)
        top = int(plain_lp.argmax())
        log(f"{i + 1} {name}: plain first line {plain_line!r}; top token {live.tok.decode([top])!r} "
            f"p={np.exp(plain_lp[top]):.2f}")
        dirs = [("instruction", n, pr.table[n][0], pr.table[n][1]) for n in pr.names]
        for _, n, L, _ in dirs[:fc["random"]]:
            r = rng.standard_normal(pr.plain[L].shape[1]).astype(np.float32)
            dirs.append(("random", f"rand@{n}", L, r / np.linalg.norm(r)))
        for kind, n, L, d in dirs:
            spread = float((pr.plain[L] @ d).std())
            for where, pos in [w for w in (("last", [pr.last]), ("all", list(range(pr.first, pr.last + 1))))
                               if w[0] in fc["where"]]:
                for amount in (fc["amount"], -fc["amount"]):
                    hook = Add(L, pos, amount * spread * d)
                    lp = live.logprobs(live.prefill(ids, hook))
                    line = first_line(live, ids, hook)[0] if int(lp.argmax()) != top else plain_line
                    rows.append(dict(problem=name, kind=kind, name=n, layer=L, where=where, amount=amount,
                                     kl=kl(plain_lp, lp), top_changed=int(lp.argmax()) != top,
                                     line=line, tactic=tactic(line), plain_tactic=tactic(plain_line),
                                     changed=tactic(line) != tactic(plain_line)))
        json.dump(rows, open(f"{a.out}/rows.json", "w"), indent=1, ensure_ascii=False)
        log(f"  {sum(r['problem'] == name for r in rows)} writes ({(time.time() - t0) / 60:.0f} min)")

    out = [f"{'kind':<12} {'where':<5} {'writes':>6} {'mean KL':>8} {'top token moved':>16} {'first tactic moved':>19}"]
    for kind in ("instruction", "random"):
        for where in ("last", "all"):
            rs = [r for r in rows if r["kind"] == kind and r["where"] == where]
            if not rs:
                continue
            out.append(f"{kind:<12} {where:<5} {len(rs):>6} {np.mean([r['kl'] for r in rs]):>8.3f} "
                       f"{sum(r['top_changed'] for r in rs):>16} {sum(r['changed'] for r in rs):>19}")
    moved = {}
    for r in rows:
        if r["kind"] == "instruction" and r["changed"]:
            moved.setdefault(r["problem"], set()).add(r["tactic"])
    out.append("first tactics reached by instruction writes, per problem:")
    out += [f"  {p}: plain {next(r['plain_tactic'] for r in rows if r['problem'] == p)!r} -> {sorted(t)}"
            for p, t in moved.items()]
    log("\n".join(out))


if __name__ == "__main__":
    main()
