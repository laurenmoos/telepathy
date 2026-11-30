"""Proof-to-proof programs: the model writes a program that turns proof A into proof B.

A and B are two checked proofs of one statement from the Lean data (runs/ft_lean/data), with
different first tactics. The model sees the statement, A, B, and the token instructions, and
writes programs (it writes them all; nothing here writes one). A program runs while the model
reads the task prompt and the start of its reply ("```lean\\n"), and its score is

    gain = (how much it raised the log-probability of B's target)
         - (how much it raised the log-probability of A's target)

Stage 1: the target is the proof's first tactic. One teacher-forced pass per target scores a
program: no generation, no Lean.

The token instructions are fixed for all problems: `word@L` for each word in atob.words and each
layer in atob.layers, the J-lens direction (programs/tokens.py) averaged over atob.table_statements
statements. Built once, saved to <out>/table.npz.

Per pair, the model writes atob.k programs in one chat, seeing each one's score. Its best program,
if the gain is at least atob.min_gain, becomes a record: the first message (the problem) and the
program as the reply. Records: <out>/records.jsonl.

    telepathy/run.sh a-to-b --set adapter=runs/ft_lean/adapters [--out runs/atob]
"""
import json, os, re, time

import numpy as np

from ..programs.runtime import Program
from ..programs.tokens import SUFFIX, first_tactic, pairs, score
from ..setup.log import log
from ..setup.settings import settings, load_live
from ..tasks.lean import task as lean
from .k_proofs import code_of


def view_of(live, statement):
    """The task prompt with thinking off, up to "```lean\\n", as a View; and the problem's first position."""
    from ..model.live import View
    task_prompt, part = lean.prompt(statement)
    text = live.tok.apply_chat_template([{"role": "user", "content": task_prompt}], tokenize=False,
                                        add_generation_prompt=True, enable_thinking=False) + SUFFIX
    enc = live.tok(text, return_offsets_mapping=True, add_special_tokens=False)
    v = View(text, enc["input_ids"], enc["offset_mapping"])
    return v, v.position_of(text.index(part))


def build_table(live, statements, words, layers):
    """{"word@L": (L, direction, mean, spread)}: the lens directions averaged over statements."""
    from ..instructions.jlens import LastToken, unembed
    from ..instructions.read import gather
    firsts = [live.tok.encode(w, add_special_tokens=False)[0] for w in words]
    us = unembed(live, firsts)
    dirs, xs = {}, {L: [] for L in layers}
    for s in statements:
        v, first = view_of(live, s)
        states, _ = gather(live, v.ids, layers, range(first, len(v.ids)))
        lt = LastToken(live, v.ids, layers)
        for L in layers:
            xs[L].append(states[L])
            for w, u in zip(words, us):
                g = lt.vjp(L, u)
                dirs[(w, L)] = dirs.get((w, L), 0) + g / np.linalg.norm(g)
    table = {}
    for (w, L), d in dirs.items():
        d = (d / np.linalg.norm(d)).astype(np.float32)
        x = np.concatenate(xs[L]) @ d
        table[f"{w}@{L}"] = (L, d, float(x.mean()), max(float(x.std()), 1e-6))
    return table


def save_table(table, path):
    np.savez(path, **{k: v[1] for k, v in table.items()})
    json.dump({k: [v[0], v[2], v[3]] for k, v in table.items()}, open(path.replace(".npz", ".json"), "w"))


def load_table(path):
    d, meta = np.load(path), json.load(open(path.replace(".npz", ".json")))
    return {k: (m[0], d[k], m[1], m[2]) for k, m in meta.items()}


class SpanProgram(Program):
    """write(name, amount) writes at every position from first to last; write(name, amount, pos) at one."""

    def write(self, name, amount, pos=None):
        if pos is None:
            for p in range(self.first, self.T):
                Program.write(self, name, p, amount)
        else:
            Program.write(self, name, pos, amount)

    def read(self, name, pos=None):
        return Program.read(self, name, self.last if pos is None else pos)


def run(live, v, first, table, code, targets, base):
    """(gain, {target: change}, error or None) of one program."""
    change, err = {}, None
    for key, ids in targets.items():
        prog = SpanProgram(code, v, first, len(v.ids) - 1, table, len(live.layers))
        change[key] = score(live, v.ids, ids, prog) - base[key]
        errs = [e[4] for e in prog.events if e[1] == "error"] + [t for t in prog.trace if "stopped" in t]
        if errs:
            err = errs[0]
        if not any(e[1] == "write" for e in prog.events):
            err = err or "the program wrote nothing"
    return change["B"] - change["A"], change, err


def instructions_text(words, layers):
    return (f"The instructions are named word@layer, for each word in {words} and each layer in {layers}. "
            f"word@L is a direction at layer L: writing along it makes you more ready to start your proof "
            f"with that word. Lower layers change how you read the problem; they act more weakly "
            f"and more broadly.")


def main(argv=None):
    cfg, a = settings(argv, extra=lambda ap: ap.add_argument("--out", default="runs/atob"))
    ac, P = cfg["atob"], cfg["atob"]["prompts"]
    os.makedirs(a.out, exist_ok=True)
    live = load_live(cfg)
    words, layers = ac["words"], ac["layers"]
    all_pairs = pairs(cfg["ftlean"], ac["table_statements"] + ac["offset"] + ac["pairs"])
    path = f"{a.out}/table.npz"
    if os.path.exists(path):
        table = load_table(path)
    else:
        t0 = time.time()
        table = build_table(live, [p[1] for p in all_pairs[:ac["table_statements"]]], words, layers)
        save_table(table, path)
        log(f"instruction table: {len(table)} instructions ({time.time() - t0:.0f} s)")
    rec_path, res_path = f"{a.out}/records.jsonl", f"{a.out}/results.jsonl"
    done = {json.loads(l)["name"] for l in open(res_path)} if os.path.exists(res_path) else set()
    t0 = time.time()
    for name, statement, proofs in all_pairs[ac["table_statements"] + ac["offset"]:]:
        if name in done:
            continue
        A = proofs[0]
        B = next((p for p in proofs if first_tactic(p) != first_tactic(A) and first_tactic(p) in words), None)
        if B is None:
            continue
        v, first = view_of(live, statement)
        targets = {k: live.tok.encode(first_tactic(p), add_special_tokens=False) for k, p in (("A", A), ("B", B))}
        base = {k: score(live, v.ids, ids) for k, ids in targets.items()}
        messages = [{"role": "user", "content": P["write"].format(
            statement=statement[statement.index("theorem"):].strip(), A=A, B=B, a=first_tactic(A), b=first_tactic(B),
            instructions=instructions_text(words, layers), example=f"{first_tactic(B) if first_tactic(B) in words else words[0]}@{layers[-1]}")}]
        tries = []
        for j in range(1, ac["k"] + 1):
            reply = live.generate(messages, ac["max_tokens"], ac["temperature"], False)
            messages.append({"role": "assistant", "content": reply.strip()})
            code = code_of(reply)
            try:
                compile(code, "<program>", "exec")
                gain, change, err = run(live, v, first, table, code, targets, base)
            except SyntaxError as e:
                gain, change, err = None, {}, f"line {e.lineno}: {e.msg}"
            tries.append(dict(code=code, gain=gain, change=change, error=err, at=len(messages) - 1))
            log(f"  {name} program {j}: " + (f"error: {err}" if gain is None or err else
                f"gain {gain:+.2f} (B {change['B']:+.2f}, A {change['A']:+.2f})"))
            if j < ac["k"]:
                best = max((t["gain"] for t in tries if t["gain"] is not None and not t["error"]), default=None)
                messages.append({"role": "user", "content": P["error" if gain is None or err else "result"].format(
                    error=err, b=first_tactic(B), a=first_tactic(A), gain=gain or 0, B=change.get("B", 0),
                    A=change.get("A", 0), best=best if best is not None else 0, j=j + 1, k=ac["k"])})
        ok = [t for t in tries if t["gain"] is not None and not t["error"]]
        best = max(ok, key=lambda t: t["gain"]) if ok else None
        if best and best["gain"] >= ac["min_gain"]:
            with open(rec_path, "a") as f:
                f.write(json.dumps(dict(name=name, messages=[messages[0]], program=best["code"], gain=best["gain"]),
                                   ensure_ascii=False) + "\n")
        with open(res_path, "a") as f:
            f.write(json.dumps(dict(name=name, A=A, B=B, base=base, tries=tries), ensure_ascii=False) + "\n")
        log(f"{name}: {first_tactic(A)} -> {first_tactic(B)}; best gain "
            f"{best['gain'] if best else float('nan'):+.2f}; {len(ok)} of {ac['k']} ran "
            f"({(time.time() - t0) / 60:.0f} min)")
    rs = [json.loads(l) for l in open(res_path)]
    gains = [max((t["gain"] for t in r["tries"] if t["gain"] is not None and not t["error"]), default=None) for r in rs]
    ran = [g for g in gains if g is not None]
    n_rec = sum(1 for _ in open(rec_path)) if os.path.exists(rec_path) else 0
    log(f"{len(rs)} pairs; a program ran on {len(ran)}; mean best gain {np.mean(ran) if ran else float('nan'):+.2f}; "
        f"{n_rec} records (best gain at least {ac['min_gain']})")


if __name__ == "__main__":
    main()
