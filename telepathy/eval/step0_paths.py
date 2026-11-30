"""Unit test of step 0's directions as buttons on the chain of thought: are they steerable and
diverse? One problem, the plain prompt.

The program writes while the model reads the prompt, so a push sits on a problem token and its
effect reaches the chain of thought through the KV cache. A program writes on many tokens, so a
push can be on a span: the same vector added at each of its tokens, with the same size per token.
Three spans: the last token of the problem's statement, the last prompt token, and the whole
statement. The test checks that writing on many tokens adds up to a bigger effect than on one.

  Directions (timed): jlens.path_directions on control.paths plain chains of thought of
  control.path_tokens tokens (seeds 100 and up).

  The measure, on control.heldout other chains of thought (seeds 200 and up) that the directions
  never saw. A chain of thought does not come back once it branches, so one path is a poor
  stand-in for all of them: every number is averaged over the held-out paths. Each path is read
  teacher-forced, and each step's next-word distribution p is compared with the pushed one q.
    strength    the KL summed over the path's steps, against random directions of the same size
    numeric     effective rank (1 to n) of the change vectors sqrt(q) - sqrt(p) over all steps,
                against random directions pushed until their median KL matches
    concept     effective rank of the input embeddings of the words each push made more likely,
                weighted by the probability gained, against the same random directions
    words       the words each push made more likely, for reading

    telepathy/run.sh step0-paths
"""
import random, time

import numpy as np

from ..instructions import jlens
from ..setup.log import log
from ..setup.settings import settings, load_live
from .. import tasks
from .step0_diversity import effective_rank, embed


class PathEffects:
    """Pushes on a span of prompt tokens, read over one plain path teacher-forced. The tokens before
    the span are the same for every push, so they stay in a KV cache."""

    def __init__(self, live, prompt, path, span, top):
        import mlx.core as mx
        from mlx_lm.models.cache import make_prompt_cache
        pos = span[0]
        self.live, self.pos, self.rows = live, pos, [q - pos for q in span]
        self.cache = make_prompt_cache(live.model)
        if pos:
            live.prefill(prompt[:pos], cache=self.cache)
            mx.eval([c.state for c in self.cache])
        self.ids = mx.array([prompt[pos:] + path])
        self.lo, self.hi = len(prompt) - 1 - pos, len(prompt) - 1 - pos + len(path)
        self.p = self.probs(None)
        self.top = np.argsort(-self.p, axis=1)[:, :top]
        self.pb = self.bucket(self.p)

    def probs(self, push):
        """[steps, vocab] with push = (layer, vector) added at every token of the span."""
        import mlx.core as mx
        from mlx_lm.models.base import create_attention_mask
        m = self.live.model.model
        h = m.embed_tokens(self.ids)
        mask = create_attention_mask(h, self.cache[0] if self.pos else None)
        for L, layer in enumerate(self.live.layers):
            h = layer(h, mask, self.cache[L] if self.pos else None)
            if push is not None and push[0] == L:
                delta = np.zeros(h.shape[1:], dtype=np.float32)
                delta[self.rows] = push[1]
                h = h + mx.array(delta)[None].astype(h.dtype)
        z = self.live.model.lm_head(m.norm(h[:, self.lo:self.hi])).astype(mx.float32)
        p = np.array(mx.softmax(z, axis=-1))[0]
        if self.pos:
            for c in self.cache:
                c.trim(c.offset - self.pos)
        return p

    def bucket(self, p):
        q = np.take_along_axis(p, self.top, axis=-1)
        return np.concatenate([q, np.clip(1 - q.sum(-1, keepdims=True), 0, 1)], -1)

    def measure(self, push):
        """(summed KL, change vector, gain over the vocabulary summed over steps)."""
        q = self.probs(push)
        kl = float((self.p * (np.log(self.p + 1e-12) - np.log(q + 1e-12))).sum())
        change = (np.sqrt(self.bucket(q)) - np.sqrt(self.pb)).reshape(-1)
        return kl, change, np.clip(q - self.p, 0, None).sum(0)


def run(effs, L, vs):
    """Over the held-out paths: median summed KL, the change vectors joined over paths, the gains."""
    kls, changes, gains = [], [], []
    for v in vs:
        got = [e.measure((L, v)) for e in effs]
        kls.append(np.mean([g[0] for g in got]))
        changes.append(np.concatenate([g[1] for g in got]))
        gains.append(sum(g[2] for g in got))
    return np.array(kls), np.array(changes), gains


def concept(live, gains, n):
    tops = [np.argsort(-g)[:n] for g in gains]
    return np.array([(g[w, None] * embed(live, w)).sum(0) for g, w in zip(gains, tops)]), tops


def main(argv=None):
    import mlx.core as mx
    cfg, a = settings(argv)
    c, layers = cfg["control"], cfg["control"]["layers"]
    task = tasks.load(cfg["task"]["name"])
    probs = task.problems(cfg["task"]["split"])
    name = sorted(random.Random(cfg["task"]["seed"]).sample(sorted(probs), c["problems"]))[0]
    live = load_live(cfg)
    text, part = task.prompt(probs[name])
    view = live.view([{"role": "user", "content": text}])
    prompt = view.ids
    first = view.position_of(view.text.index(part))
    end = view.position_of(view.text.index(part) + len(part) - 1)
    spans = {"end of statement": [end], "last prompt token": [len(prompt) - 1],
             "statement": list(range(first, end + 1))}
    log(f"{name}: spans " + ", ".join(f"{k} = {len(v)} tokens ending {view.tokens[v[-1]]!r}" for k, v in spans.items()))

    t0 = time.time()
    paths = jlens.sample_paths(live, prompt, c["path_tokens"], c["paths"], c["temperature"], 100)
    t1 = time.time()
    found = jlens.path_directions(live, prompt, paths, layers, spans, c["resamples"], c["tokens"])
    log(f"directions: sampling {c['paths']} paths {t1 - t0:.0f}s; {c['paths'] * c['resamples']} backward "
        f"passes and the SVDs {time.time() - t1:.0f}s")
    t2 = time.time()

    held = jlens.sample_paths(live, prompt, c["path_tokens"], c["heldout"], c["temperature"], 200)
    for i, h in enumerate(held):
        log(f"held-out path {i}: {live.tok.decode(h)!r}")
    rng = np.random.default_rng(0)
    rows = []
    for where, span in spans.items():
        effs = [PathEffects(live, prompt, h, span, c["top"]) for h in held]
        x = {}

        def keep(L, h, at=span[-1]):
            if L in layers:
                x[L] = np.array(h[0, at].astype(mx.float32))
            return h
        jlens.forward(live, prompt, keep)
        for L in layers:
            size = c["push"] * np.linalg.norm(x[L])
            vs, s = found[(L, where)]
            kf, cf, gf = run(effs, L, [size * v for v in vs])
            rand = [v / np.linalg.norm(v) for v in rng.standard_normal((len(vs), x[L].size))]
            k_same, _, _ = run(effs, L, [size * v for v in rand])
            m = 1.0
            for _ in range(9):                     # random pushes raised until their median KL matches
                kr, cr, gr = run(effs, L, [m * size * v for v in rand])
                if np.median(kr) >= np.median(kf):
                    break
                m *= 2
            matched = bool(np.median(kr) >= np.median(kf))
            conf, words = concept(live, gf, c["concept_words"])
            conr, _ = concept(live, gr, c["concept_words"])
            row = dict(where=where, layer=L, kl=np.median(kf), kl_random=np.median(k_same),
                       numeric=effective_rank(cf), numeric_random=effective_rank(cr),
                       concept=effective_rank(conf), concept_random=effective_rank(conr), m=m, matched=matched)
            rows.append(row)
            log(f"{where}, layer {L:2d}: KL {row['kl']:.3f} (random {row['kl_random']:.4f}); "
                f"numeric {row['numeric']:.1f} (random {row['numeric_random']:.1f}), "
                f"concept {row['concept']:.1f} (random {row['concept_random']:.1f}) of {len(vs)}; "
                + (f"random matched at {m:.0f}x the push" if matched else f"NOT MATCHED even at {m:.0f}x the push"))
            log("      pushes make more likely: " + " | ".join(
                ",".join(repr(live.tok.decode([int(w)])) for w in t[:2]) for t in words))

    log(f"measurement {time.time() - t2:.0f}s. Summary (same size per token on every span):")
    for r in rows:
        log(f"   {r['where']:18s} layer {r['layer']:2d}: KL {r['kl']:.3f} (random {r['kl_random']:.4f}); "
            f"numeric {r['numeric']:.1f} (random {r['numeric_random']:.1f}); "
            f"concept {r['concept']:.1f} (random {r['concept_random']:.1f}){'' if r['matched'] else '; not matched'}")

if __name__ == "__main__":
    main()
