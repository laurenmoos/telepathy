"""One loop by hand: statement-wide buttons, a program written by hand, and Lean as the judge.

    telepathy/run.sh one-loop buttons [--set one_loop.problem=...]
        Find the buttons: jlens.path_directions on the whole statement span at one_loop.layer.
        For each button and each strength in one_loop.read_amounts, show how the chain of thought
        opens with the button pushed on every statement token. Saves <out>/buttons.npz.

    telepathy/run.sh one-loop trace --program <file.py>
        Run the program on the prompt pass only: what it read and wrote, line by line, and how the
        chain of thought opens with it.

    telepathy/run.sh one-loop run --program <file.py>
        The check (loop step 4): one_loop.tries attempts with no program and as many with the
        program, each judged by Lean. The program gets the buttons as instructions named
        button0 ... button7, as in the loop: read(name, pos) is the state's value along the button
        in units of its spread over the statement's tokens (0 typical, +-2 unusual), and
        write(name, pos, amount) raises that value by amount.
"""
import json, os, random

import numpy as np

from ..instructions import jlens
from ..programs.runtime import Program
from ..setup.log import log
from ..setup.settings import settings, load_live
from .. import tasks


def setup(argv):
    def extra(ap):
        ap.add_argument("mode", choices=["buttons", "trace", "run"])
        ap.add_argument("--program")
        ap.add_argument("--out", default="runs/one_loop")
    cfg, a = settings(argv, extra=extra)
    task = tasks.load(cfg["task"]["name"])
    statement = task.problems(cfg["task"]["split"])[cfg["one_loop"]["problem"]]
    live = load_live(cfg)
    text, part = task.prompt(statement)
    view = live.view([{"role": "user", "content": text}])
    first = view.position_of(view.text.index(part))
    end = view.position_of(view.text.index(part) + len(part) - 1)
    os.makedirs(a.out, exist_ok=True)
    return cfg, a, task, statement, live, text, view, first, end


def opening(live, text, hook, n, seed):
    import mlx.core as mx
    mx.random.seed(seed)
    return live.generate([{"role": "user", "content": text}], max_tokens=n, temperature=0.6, think=True,
                         hook=hook)


def push_hook(layer, span, vec):
    def hook(L, h):
        import mlx.core as mx
        if L != layer:
            return h
        delta = np.zeros(h.shape[1:], dtype=np.float32)
        delta[span] = vec
        return h + mx.array(delta)[None].astype(h.dtype)
    return hook


def buttons(cfg, a, task, statement, live, text, view, first, end):
    c, o = cfg["control"], cfg["one_loop"]
    L, span = o["layer"], list(range(first, end + 1))
    paths = jlens.sample_paths(live, view.ids, c["path_tokens"], c["paths"], c["temperature"], 100)
    found = jlens.path_directions(live, view.ids, paths, [L], {"statement": span}, c["resamples"], c["tokens"])
    vs, s = found[(L, "statement")]
    length = float(np.linalg.norm(jlens.states(live, view.ids[:end + 1], [L])[L]))
    np.savez(f"{a.out}/buttons.npz", directions=np.array(vs), singular=s, layer=L, length=length)
    log(f"{len(vs)} buttons at layer {L}, on {len(span)} statement tokens; state length {length:.1f}")
    log(f"plain: {opening(live, text, None, o['read_tokens'], 0)!r}")
    for i, v in enumerate(vs):
        for amt in o["read_amounts"]:
            for sign in (1, -1):
                got = opening(live, text, push_hook(L, span, sign * amt * length * v), o["read_tokens"], 0)
                log(f"button{i} {'+' if sign > 0 else '-'}{amt}: {got!r}")


def table_of(live, view, first, end, out):
    """name -> (layer, direction, mean, spread) of each button's values over the statement's tokens
    in the plain pass, and the state's length at the statement's last token."""
    z = np.load(f"{out}/buttons.npz")
    L = int(z["layer"])
    x = jlens.states_at(live, view.ids, L, range(first, end + 1))
    table = {}
    for i, v in enumerate(z["directions"]):
        vals = x @ v
        table[f"button{i}"] = (L, v, float(vals.mean()), float(vals.std()))
    return table, float(z["length"])


def trace(cfg, a, task, statement, live, text, view, first, end):
    table, length = table_of(live, view, first, end, a.out)
    code = open(a.program).read()
    log("buttons: " + ", ".join(f"{n} spread {t[3]:.2f} ({t[3] / length:.3f} of the state's length)"
                                for n, t in table.items()))
    prog = Program(code, view, first, end, table, len(live.layers))
    jlens.forward(live, view.ids, prog)
    prog.finish()
    for line, kind, name, pos, value in prog.events:
        where = "" if pos is None else f" at {pos} {view.tokens[pos]!r}"
        log(f"   line {line}: {kind} {name or ''}{where}: {value if isinstance(value, str) else f'{value:+.2f}'}")
    for t in prog.trace:
        log(f"   {t}")
    o = cfg["one_loop"]
    for seed in range(o["trace_seeds"]):
        log(f"seed {seed}, plain:        {opening(live, text, None, o['read_tokens'], seed)!r}")
        got = opening(live, text, Program(code, view, first, end, table, len(live.layers)), o["read_tokens"], seed)
        log(f"seed {seed}, with program: {got!r}")


def run(cfg, a, task, statement, live, text, view, first, end):
    o, ac = cfg["one_loop"], cfg["attempt"]
    table, _ = table_of(live, view, first, end, a.out)
    code = open(a.program).read()
    log(f"program:\n{code}")
    out = {"program": code, "plain": [], "with_program": []}
    for k in range(o["tries"]):
        for side in ("plain", "with_program"):
            prog = (lambda: Program(code, view, first, end, table, len(live.layers))) \
                if side == "with_program" else None
            got = task.attempt(live, statement, ac, program=prog)
            out[side].append(got)
            log(f"try {k + 1}, {side}: {'passed' if got['passed'] else 'failed'} in {len(got['rounds'])} rounds; "
                f"first proof: {got['rounds'][0]['proof'][:200]!r}")
            json.dump(out, open(f"{a.out}/run.json", "w"), indent=1)
    log(f"plain passed {sum(g['passed'] for g in out['plain'])} of {o['tries']}; with the program "
        f"{sum(g['passed'] for g in out['with_program'])} of {o['tries']}")


def main(argv=None):
    args = setup(argv)
    dict(buttons=buttons, trace=trace, run=run)[args[1].mode](*args)


if __name__ == "__main__":
    main()
