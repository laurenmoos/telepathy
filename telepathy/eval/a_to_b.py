"""Proof-to-proof programs: the model writes a program that turns proof A into proof B.

A and B are two checked proofs of one statement from the Lean data (runs/ft_lean/data), with
different first tactics. The model sees the statement, A, B, the instructions, and the best
programs so far, and writes programs (it writes them all; nothing here writes one). A program runs
on every forward pass, on the problem's tokens and on every token of the reply (programs/stream.py).
Its score:

    first:  gain = (rise in B's target) - (rise in A's target)
    proof:  gain = (rise in B's mean log-probability per token) - (rise in A's, if A rose)
            Lowering A alone earns nothing: a short A whose first word is broken would
            otherwise score high without B getting any closer.

    atob.stage: first   the target is the proof's first tactic (summed log-probability)
                proof   the target is the whole proof (mean log-probability per token)

One teacher-forced pass per target scores a program: no Lean.

Instructions are `word@L`, for each word in atob.words and layer in atob.layers: the J-lens
direction (programs/tokens.py) that makes the model more ready to say the word, averaged over
atob.table_statements statements and, in each, over the start of the reply and the middle of a
proof. Built once, saved to <out>/table.npz.

Evolution. Each instruction gets credit when a program that wrote along it gains; the prompt shows
the instructions with the most credit. The best programs so far (any pair) are shown as examples
to start from. Per pair, the best program with gain >= atob.min_gain becomes a record:
the problem message and the program as the reply. Records: <out>/records.jsonl.

    telepathy/run.sh a-to-b --set adapter=runs/ft_lean/adapters [--out runs/atob_proof]
"""
import json, os, re, time

import numpy as np

from ..programs.stream import generate, score
from ..programs.tokens import SUFFIX, first_tactic, pairs
from ..setup.log import log
from ..setup.settings import settings, load_live
from ..tasks.lean import task as lean
from .k_proofs import code_of

NAME = re.compile(r"""["']([^"'@]+@\d+)["']""")


def view_of(live, statement):
    """The task prompt with thinking off, up to "```lean\\n", as a View; and the problem's first position."""
    from ..model.live import View
    task_prompt, part = lean.prompt(statement)
    text = live.tok.apply_chat_template([{"role": "user", "content": task_prompt}], tokenize=False,
                                        add_generation_prompt=True, enable_thinking=False) + SUFFIX
    enc = live.tok(text, return_offsets_mapping=True, add_special_tokens=False)
    v = View(text, enc["input_ids"], enc["offset_mapping"])
    return v, v.position_of(text.index(part))


def build_table(live, items, words, layers):
    """items: [(statement, a proof of it)]. {"word@L": (L, direction, mean, spread)}: the lens
    directions, averaged over the items at the reply's start and at the middle of the proof."""
    from ..instructions.jlens import LastToken, unembed
    from ..instructions.read import gather
    us = unembed(live, [live.tok.encode(w, add_special_tokens=False)[0] for w in words])
    dirs, xs = {}, {L: [] for L in layers}
    for statement, proof in items:
        v, first = view_of(live, statement)
        ptoks = live.tok.encode(proof, add_special_tokens=False)
        for ids in (v.ids, v.ids + ptoks[:len(ptoks) // 2]):
            states, _ = gather(live, ids, layers, range(first, len(ids)))
            lt = LastToken(live, ids, layers)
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


def targets_of(live, stage, A, B):
    text = (lambda p: first_tactic(p)) if stage == "first" else (lambda p: p.strip() + "\n```")
    return {k: live.tok.encode(text(p), add_special_tokens=False) for k, p in (("A", A), ("B", B))}


def run(live, v, first, table, code, targets, base, per_token):
    """(gain, {target: change}, error or None) of one program."""
    change, err = {}, None
    for key, ids in targets.items():
        s, errs = score(live, v.ids, ids, code, table, first, per_token)
        change[key] = s - base[key]
        err = err or (errs[0] if errs else None)
    if not NAME.search(code) or "write" not in code:
        err = err or "the program wrote nothing"
    gain = change["B"] - change["A"] if per_token is False else change["B"] - max(change["A"], 0.0)
    return gain, change, err


class Pool:
    """Credit per instruction, and the best programs so far."""

    def __init__(self, path):
        self.path = path
        d = json.load(open(path)) if os.path.exists(path) else {}
        self.credit, self.best = d.get("credit", {}), d.get("best", [])

    def add(self, name, code, gain):
        used = set(NAME.findall(code))
        if gain > 0 and used:
            for n in used:
                self.credit[n] = self.credit.get(n, 0.0) + gain / len(used)
        self.best = sorted(self.best + [dict(name=name, code=code, gain=gain)], key=lambda r: -r["gain"])[:20]
        json.dump(dict(credit=self.credit, best=self.best), open(self.path, "w"), indent=1)

    def top(self, k):
        return [n for n, _ in sorted(self.credit.items(), key=lambda x: -x[1])[:k]]

    def examples(self, k, exclude):
        if k <= 0:
            return []
        out, seen = [], set()
        for r in self.best:
            if r["name"] != exclude and r["name"] not in seen:
                seen.add(r["name"])
                out.append(r)
            if len(out) == k:
                break
        return out


def instructions_text(words, layers, top):
    t = (f"The instructions are named word@layer, for each word in {words} and each layer in {layers}. "
         f"word@L is a direction at layer L: writing along it makes you more ready to say that word next. "
         f"Lower layers change how you read; higher layers change more directly what you say.")
    if top:
        t += f"\nThe instructions that helped most in earlier programs: {', '.join(top)}."
    return t


def examples_text(ex):
    if not ex:
        return ""
    return "\nPrograms that scored well on other statements (start from them if they help):\n" + "\n".join(
        f"score {r['gain']:+.2f}:\n```python\n{r['code']}\n```" for r in ex) + "\n"


def main(argv=None):
    cfg, a = settings(argv, extra=lambda ap: ap.add_argument("--out", default="runs/atob_proof"))
    ac = cfg["atob"]
    P = ac["prompts"][ac["stage"]]
    per_token = ac["stage"] == "proof"
    os.makedirs(a.out, exist_ok=True)
    live = load_live(cfg)
    words, layers = ac["words"], ac["layers"]
    all_pairs = pairs(cfg["ftlean"], ac["table_statements"] + ac["offset"] + ac["pairs"])
    path = f"{a.out}/table.npz"
    if os.path.exists(path):
        table = load_table(path)
    else:
        t0 = time.time()
        table = build_table(live, [(s, ps[0]) for _, s, ps in all_pairs[:ac["table_statements"]]], words, layers)
        save_table(table, path)
        log(f"instruction table: {len(table)} instructions ({time.time() - t0:.0f} s)")
    pool = Pool(f"{a.out}/pool.json")
    rec_path, res_path = f"{a.out}/records.jsonl", f"{a.out}/results.jsonl"
    done = {json.loads(l)["name"] for l in open(res_path)} if os.path.exists(res_path) else set()
    t0 = time.time()
    for name, statement, proofs in all_pairs[ac["table_statements"] + ac["offset"]:]:
        if name in done:
            continue
        A = next((p for p in proofs if first_tactic(p) in words), None)
        B = next((p for p in proofs if A and first_tactic(p) != first_tactic(A) and first_tactic(p) in words), None)
        if B is None:
            continue
        v, first = view_of(live, statement)
        targets = targets_of(live, ac["stage"], A, B)
        base = {k: score(live, v.ids, ids, None, table, first, per_token)[0] for k, ids in targets.items()}
        messages = [{"role": "user", "content": P["write"].format(
            statement=statement[statement.index("theorem"):].strip(), A=A, B=B, a=first_tactic(A), b=first_tactic(B),
            instructions=instructions_text(words, layers, pool.top(ac["show_top"])),
            examples=examples_text(pool.examples(ac["show_examples"], name)))}]
        tries = []
        for j in range(1, ac["k"] + 1):
            reply = live.generate(messages, ac["max_tokens"], ac["temperature"], False)
            messages.append({"role": "assistant", "content": reply.strip()})
            code = code_of(reply)
            try:
                compile(code, "<program>", "exec")
                gain, change, err = run(live, v, first, table, code, targets, base, per_token)
            except SyntaxError as e:
                gain, change, err = None, {}, f"line {e.lineno}: {e.msg}"
            ok = gain is not None and not err
            wrote = generate(live, v.ids, code, table, first, ac["show_tokens"])[0] if ok else ""
            tries.append(dict(code=code, gain=gain, change=change, error=err, wrote=wrote, at=len(messages) - 1))
            if ok:
                pool.add(name, code, gain)
            log(f"  {name} program {j}: " + (f"gain {gain:+.3f} (B {change['B']:+.3f}, A {change['A']:+.3f})"
                                             if ok else f"error: {err}"))
            if j < ac["k"]:
                best = max((t["gain"] for t in tries if t["gain"] is not None and not t["error"]), default=0.0)
                messages.append({"role": "user", "content": (P["result"] if ok else P["error"]).format(
                    error=err, gain=gain or 0.0, B=change.get("B", 0.0), A=change.get("A", 0.0), best=best,
                    wrote=wrote, j=j + 1, k=ac["k"])})
        ok = [t for t in tries if t["gain"] is not None and not t["error"]]
        best = max(ok, key=lambda t: t["gain"]) if ok else None
        if best and best["gain"] >= ac["min_gain"]:
            with open(rec_path, "a") as f:
                f.write(json.dumps(dict(name=name, messages=[messages[0]], program=best["code"], gain=best["gain"]),
                                   ensure_ascii=False) + "\n")
        with open(res_path, "a") as f:
            f.write(json.dumps(dict(name=name, A=A, B=B, base=base, tries=tries), ensure_ascii=False) + "\n")
        log(f"{name}: {first_tactic(A)} -> {first_tactic(B)}; best gain "
            f"{best['gain'] if best else float('nan'):+.3f}; {len(ok)} of {ac['k']} ran "
            f"({(time.time() - t0) / 60:.0f} min)")
    rs = [json.loads(l) for l in open(res_path)]
    gains = [max((t["gain"] for t in r["tries"] if t["gain"] is not None and not t["error"]), default=None) for r in rs]
    ran = [g for g in gains if g is not None]
    n_rec = sum(1 for _ in open(rec_path)) if os.path.exists(rec_path) else 0
    log(f"{len(rs)} pairs; a program ran on {len(ran)}; mean best gain {np.mean(ran) if ran else float('nan'):+.3f}; "
        f"{n_rec} records (best gain at least {ac['min_gain']}); top instructions: {pool.top(8)}")


if __name__ == "__main__":
    main()
