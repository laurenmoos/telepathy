"""Unit test of step instructions: directions in the chain of thought's own states that decide
its reasoning choices. Do they exist, and do they come back on chains of thought they were not
found on? One problem, the plain prompt, no pushes.

  1. Sample control.paths plain chains of thought of control.step_tokens tokens (seeds 100 and
     up). At each branch point (next-word entropy above control.step_entropy nats), sample
     gradients of the rest of the path's log-probability with respect to the state there
     (jlens.step_gradients). Their top control.tokens right singular vectors are the step
     instructions at that layer.
  2. The check, on control.heldout other chains of thought (seeds 200 and up): the share of the
     held-out decision-making the step instructions capture, tr(V G V^T) / tr(G), where G is the
     mean of g g^T at the held-out branch points. A random set of k directions captures about k/d.
     The same share for the directions of the found chains themselves shows how much is lost.
  3. Readable: each step instruction's J-lens words at a held-out branch point, both signs.

    telepathy/run.sh steps-unit
"""
import random, time

import numpy as np

from ..instructions import jlens
from ..setup.log import log
from ..setup.settings import settings, load_live
from .. import tasks


def share(V, G):
    """The share of the Fisher energy in rows G that the unit rows of V capture."""
    return float(((G @ V.T) ** 2).sum() / (G ** 2).sum())


def main(argv=None):
    cfg, a = settings(argv)
    c, layers = cfg["control"], cfg["control"]["layers"]
    task = tasks.load(cfg["task"]["name"])
    probs = task.problems(cfg["task"]["split"])
    name = sorted(random.Random(cfg["task"]["seed"]).sample(sorted(probs), c["problems"]))[0]
    live = load_live(cfg)
    prompt = live.view([{"role": "user", "content": task.prompt(probs[name])[0]}]).ids

    t0 = time.time()
    paths = jlens.sample_paths(live, prompt, c["step_tokens"], c["paths"], c["temperature"], 100)
    found, fsteps = jlens.step_gradients(live, prompt, paths, layers, c["resamples"], c["step_entropy"])
    log(f"{name}: {len(fsteps)} branch points in {c['paths']} chains of thought; gradients in {time.time() - t0:.0f}s")
    for i, pth in enumerate(paths):
        marks = {t for j, t in fsteps if j == i}
        log(f"   chain {i}: " + "".join(f"[{live.tok.decode([y])}]" if t in marks else live.tok.decode([y])
                                       for t, y in enumerate(pth)))
    held = jlens.sample_paths(live, prompt, c["step_tokens"], c["heldout"], c["temperature"], 200)
    hgrad, hsteps = jlens.step_gradients(live, prompt, held, layers, c["resamples"], c["step_entropy"], seed=1)
    log(f"{len(hsteps)} branch points in {c['heldout']} held-out chains of thought")

    rng = np.random.default_rng(0)
    k = c["tokens"]
    for L in layers:
        _, s, vt = np.linalg.svd(found[L], full_matrices=False)
        V = vt[:k]
        R = np.linalg.qr(rng.standard_normal((found[L].shape[1], k)))[0].T
        _, _, vh = np.linalg.svd(hgrad[L], full_matrices=False)
        log(f"layer {L:2d}: the {k} step instructions capture {share(V, hgrad[L]):.1%} of the held-out "
            f"decision-making (random {share(R, hgrad[L]):.2%}; the held-out chains' own top {k}: "
            f"{share(vh[:k], hgrad[L]):.1%}); on the chains they came from {share(V, found[L]):.1%}")

        # readable: the words each instruction leads toward, at the first held-out branch point
        i, t = hsteps[0]
        lt = jlens.LastToken(live, prompt + held[i][:t + 1], [L])
        for j, v in enumerate(V):
            z = jlens.lens(live, lt.jvp(L, v))
            up = [live.tok.decode([int(w)]) for w in np.argsort(-z)[:4]]
            down = [live.tok.decode([int(w)]) for w in np.argsort(z)[:4]]
            log(f"   instruction {j} (singular value {s[j]:.1f}): + {up}   - {down}")


if __name__ == "__main__":
    main()
