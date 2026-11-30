"""Unit test of one part of step 0: do the J-lens directions steer the model in different ways?

The unit test before (step0_unit.py) showed that each direction steers. This one asks how many
different things the directions at one layer do. It uses one problem and the plain prompt.

  Points. Sample one plain reply. The test runs at the first control.points positions where the
  next word is uncertain (entropy above control.entropy nats), with the reply up to there.

  Directions. At each layer, the lens vectors of the top control.tokens words the last token's
  state reads as, as in step0_unit.py. Push each by control.push times the state's length.

  Random floor. As many random directions. Their push size is raised until their median KL
  matches the lens directions', so that the floor is compared at the same strength of push.

  Two measures of diversity, both an effective rank: from 1 (all pushes do the same thing) to n
  (all n pushes do different things). Effective rank = exp(entropy of the normalized eigenvalues
  of the Gram matrix of the unit vectors).
    numeric   the change in the next-word distribution, sqrt(q) - sqrt(p), over the vocabulary
    concept   the words the push made more likely, as the average of their input embeddings,
              weighted by how much probability each gained. Words with close embeddings (such
              as " prove" and " proving") count as one concept.

    telepathy/run.sh step0-diversity
"""
import random

import numpy as np

from ..instructions import jlens
from ..setup.log import log
from ..setup.settings import settings, load_live
from .. import tasks
from .control import reply


def effective_rank(V):
    V = V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-12)
    lam = np.clip(np.linalg.eigvalsh(V @ V.T), 0, None)
    lam = lam / lam.sum()
    return float(np.exp(-(lam[lam > 0] * np.log(lam[lam > 0])).sum()))


def embed(live, tokens):
    """The input embeddings of tokens, [len(tokens), d]."""
    import mlx.core as mx
    e = live.model.model.embed_tokens
    t = mx.array([int(x) for x in tokens])
    if hasattr(e, "scales"):
        w = mx.dequantize(e.weight[t], e.scales[t], e.biases[t], e.group_size, e.bits)
    else:
        w = e.weight[t]
    return np.array(w.astype(mx.float32))


def main(argv=None):
    import mlx.core as mx
    cfg, a = settings(argv)
    c, layers = cfg["control"], cfg["control"]["layers"]
    task = tasks.load(cfg["task"]["name"])
    probs = task.problems(cfg["task"]["split"])
    name = sorted(random.Random(cfg["task"]["seed"]).sample(sorted(probs), c["problems"]))[0]
    live = load_live(cfg)
    prompt = live.view([{"role": "user", "content": task.prompt(probs[name])[0]}]).ids

    # the points: positions in a plain reply where the next word is uncertain
    rep = reply(live, prompt, c["reply"], c["temperature"], cfg["task"]["seed"])
    p_all = np.array(mx.softmax(live.model.lm_head(jlens.forward(live, prompt + rep)).astype(mx.float32), -1))[0]
    ent = -(p_all * np.log(p_all + 1e-12)).sum(-1)
    points = [t for t in range(1, len(rep)) if ent[len(prompt) - 1 + t] > c["entropy"]][:c["points"]]
    rng = np.random.default_rng(0)
    table = {L: [] for L in layers}

    for t in points:
        ids = prompt + rep[:t]
        lt = jlens.LastToken(live, ids, layers)
        log(f"point: ...{live.tok.decode(rep[max(0, t - 12):t])!r} -> next word uncertain "
            f"({ent[len(ids) - 1]:.2f} nats; plain {live.tok.decode([rep[t]])!r})")

        def after(L, push):
            x = lt.x[L]
            h = lt._run(lambda: lt._f(L)(x + mx.array(push).reshape(x.shape).astype(x.dtype)))
            z = np.array(live.model.lm_head(h).astype(mx.float32)).reshape(-1)
            z = np.exp(z - z.max())
            return z / z.sum()
        p = after(layers[0], np.zeros(lt.x[layers[0]].size))
        kl = lambda q: float((p * (np.log(p + 1e-12) - np.log(q + 1e-12))).sum())

        def measure(qs):
            change = np.array([np.sqrt(q) - np.sqrt(p) for q in qs])
            gains = [np.clip(q - p, 0, None) for q in qs]
            tops = [np.argsort(-g)[:c["concept_words"]] for g in gains]
            concept = np.array([(g[w, None] * embed(live, w)).sum(0) for g, w in zip(gains, tops)])
            return change, concept, tops

        for L in layers:
            x = np.array(lt.x[L].astype(mx.float32)).reshape(-1)
            n = np.linalg.norm(x)
            found = jlens.directions(live, lt, L, p, c["directions"], c["tokens"])
            qf = [after(L, c["push"] * n * v) for v in found]
            target = np.median([kl(q) for q in qf])
            rand = [v / np.linalg.norm(v) for v in rng.standard_normal((len(found), x.size))]
            s = c["push"]
            for _ in range(12):                    # raise the random push until it matches
                qr = [after(L, s * n * v) for v in rand]
                if np.median([kl(q) for q in qr]) >= target:
                    break
                s *= 2
            cf, kf, tf = measure(qf)
            cr, kr, _ = measure(qr)
            row = dict(numeric=effective_rank(cf), concept=effective_rank(kf),
                       numeric_random=effective_rank(cr), concept_random=effective_rank(kr),
                       kl=target, kl_random=float(np.median([kl(q) for q in qr])))
            table[L].append(row)
            log(f"   layer {L:2d}: numeric {row['numeric']:.1f} (random {row['numeric_random']:.1f}), "
                f"concept {row['concept']:.1f} (random {row['concept_random']:.1f}) of {len(found)}; "
                f"median KL {target:.2f} (random {row['kl_random']:.2f} at {s / c['push']:.0f}x the push)")
            log("      pushes make more likely: " + " | ".join(
                ",".join(repr(live.tok.decode([int(w)])) for w in top[:2]) for top in tf))

    log(f"mean over {len(points)} points, of {c['tokens']} {c['directions']} directions:")
    for L in layers:
        m = {k: np.mean([r[k] for r in table[L]]) for k in table[L][0]}
        log(f"   layer {L:2d}: numeric {m['numeric']:.1f} (random {m['numeric_random']:.1f}), "
            f"concept {m['concept']:.1f} (random {m['concept_random']:.1f})")


if __name__ == "__main__":
    main()
