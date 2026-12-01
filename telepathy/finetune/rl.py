"""The model learns to write programs that turn proof A into proof B, by comparing its own programs.

The goal: with the program running, the model writes a proof that passes Lean and follows B's steps
rather than A's. Each update takes `problems` problems; for each, the model writes `group` programs
for the same prompt (statement, proof A, proof B), and each program gets a grade (programs/grade.py):

    validity * direction + first_weight * first

validity is how far the proof gets in Lean (1 if it passes), direction is how much more it follows B
than A, and first is a cheap early signal (the rise in the probability of B's first tactic minus
A's) whose weight falls to 0 over training. One Lean run per update checks every proof. A program's
advantage is its grade minus its group's mean, over the group's spread; the update makes the programs
above the mean more likely and the others less likely.

Syntax costs nothing, so training is spent on the logic: a name that is not an instruction is
ignored; a program that still fails to run is replaced and gets no grade; a proof that fails Lean only
on syntax (unknown name, parse error, timeout) gets the mean validity * direction of its group's
proofs that Lean understood. A proof that runs out of tokens is a real failure. A program's writes to
one instruction at one token add up, and the sum is clipped to [-CAP, CAP].

A proof that passes Lean but follows neither B nor A is a correct example of "turn A into this
proof": it is saved with its program (<out>/relabeled.jsonl) and learned as a plain example.
`lean_replay` Lean proof examples per update keep the model writing proofs.

Everything runs on this machine with no network. The trained weights are saved after every update
(<out>/adapters); a restart continues from them (telepathy/finetune/rl.sh restarts after a crash).

    PYTHONPATH=. .venv/bin/python -m telepathy.finetune.rl [--config telepathy/finetune/rl.yaml] [--set steps=2]

Outputs in <out>: log.jsonl (one line per update), samples.jsonl (every program, its proof and its
grade), test.jsonl (the held-out problems, every test_every updates), relabeled.jsonl, table.npz.
"""
import argparse, json, os, random, shutil, time

import numpy as np
import yaml

from ..eval.a_to_b import NAME, build_table, instructions_text, load_table, save_table, view_of
from ..eval.k_proofs import code_of
from ..programs.grade import names, similarity, validity, grade
from ..programs.stream import generate, score
from ..programs.tokens import first_tactic, pairs
from ..setup.log import log
from ..setup.settings import settings
from ..tasks.lean import task as lean
from .verify import check_many

CAP = 4.0                                      # the most a program can write to one instruction at one token
UNDERSTOOD = ("passed", "other", "ran out")    # Lean results that count; the others are syntax and cost nothing


# ---- problems

class Problem:
    """A statement with proofs A and B, the prompt for programs, and A's and B's first tactics and names."""

    def __init__(self, live, name, statement, A, B, prompt, words, layers):
        self.name, self.A, self.B = name, A, B
        self.thm = statement[statement.index("theorem"):].strip()
        self.v, self.first = view_of(live, statement)
        self.first_ids = {k: live.tok.encode(first_tactic(p), add_special_tokens=False) for k, p in (("A", A), ("B", B))}
        self.names = {k: [n for n, _, _ in names(p.strip(), self.thm)] for k, p in (("A", A), ("B", B))}
        self.messages = [{"role": "user", "content": prompt_text(prompt, self.thm, A, B, words, layers)}]
        self.prompt_ids = live.view(self.messages, think=False).ids


def prompt_text(prompt, thm, A, B, words, layers):
    return prompt.format(statement=thm, A=A, B=B, a=first_tactic(A), b=first_tactic(B) or first_tactic(A),
                         instructions=instructions_text(words, layers, []))


def a_and_b(pair, words):
    """(name, statement, A, B) for a pair from programs.tokens.pairs, or None: A and B start with
    different tactics, both in words."""
    name, statement, proofs = pair
    A = next((p for p in proofs if first_tactic(p) in words), None)
    B = next((p for p in proofs if A and first_tactic(p) != first_tactic(A) and first_tactic(p) in words), None)
    return (name, statement, A, B) if B is not None else None


# ---- the grade

def try_program(live, pr, reply, table, proof_tokens):
    """One program: the first-tactic signal and the proof written with it (Lean comes later, for
    many proofs at once)."""
    code = code_of(reply)
    r = dict(problem=pr.name, reply=reply, code=code, first=None, change={}, error=None, proof="")
    try:
        compile(code, "<program>", "exec")
        change = {}
        for k, ids in pr.first_ids.items():
            base = score(live, pr.v.ids, ids, None, table, pr.first)[0]
            s, errs = score(live, pr.v.ids, ids, code, table, pr.first, lenient=True, cap=CAP)
            change[k] = s - base
            r["error"] = r["error"] or (errs[0] if errs else None)
        if not any(n in table for n in NAME.findall(code)) or "write" not in code:
            r["error"] = r["error"] or "the program wrote nothing"
        r["change"], r["first"] = change, change["B"] - change["A"]
    except SyntaxError as e:
        r["error"] = f"line {e.lineno}: {e.msg}"
    except Exception as e:                       # noqa: BLE001  any failure of the program is its error
        r["error"] = f"{type(e).__name__}: {e}"
    if r["error"] is None:
        text, errs = generate(live, pr.v.ids, code, table, pr.first, proof_tokens, lenient=True, cap=CAP)
        r["proof"] = lean.tactics("```lean\n" + text + "\n```").strip()
        r["ran_out"] = len(live.tok.encode(text, add_special_tokens=False)) >= proof_tokens - 2
        r["error"] = errs[0] if errs else None
    return r


def lean_and_grade(rows, probs, first_weight, first_scale):
    """Check every proof with Lean in one run, then fill passed, validity, similarities and reward
    (None for a program that failed to run). A proof that failed on syntax gets the mean
    validity * direction of the proofs in its group that Lean understood."""
    from ..eval.lean_errors import kind
    items = [(str(i), probs[r["problem"]].thm, r["proof"]) for i, r in enumerate(rows) if r["proof"]]
    got = check_many(items, lines=True) if items else {}
    for i, r in enumerate(rows):
        pr = probs[r["problem"]]
        r["passed"], msg, err_lines = got.get(str(i), (False, "", []))
        r["valid"] = validity(r["passed"], err_lines, r["proof"])
        r["lean"] = msg[:1000]
        r["lean_kind"] = ("ran out" if r.get("ran_out") and not r["passed"]
                          else kind(r["passed"], msg) if r["proof"] else "no proof")
        got_names = [n for n, _, _ in names(r["proof"], pr.thm)]
        r["sim_b"], r["sim_a"] = similarity(got_names, pr.names["B"]), similarity(got_names, pr.names["A"])
        r["reward"] = (None if r["error"] is not None
                       else grade(r["first"], r["valid"], r["sim_b"], r["sim_a"], first_weight, first_scale))
    for name in probs:
        grp = [r for r in rows if r["problem"] == name and r["reward"] is not None]
        first_only = lambda r: grade(r["first"], 0.0, 0.0, 0.0, first_weight, first_scale)
        understood = [r["reward"] - first_only(r) for r in grp if r["lean_kind"] in UNDERSTOOD]
        fill = float(np.mean(understood)) if understood else 0.0
        for r in grp:
            if r["lean_kind"] not in UNDERSTOOD:
                r["reward"] = first_only(r) + fill
    return rows


def advantages(rows, probs):
    """Each graded program's grade minus its group's mean, over the group's spread (0 if all equal)."""
    for name in probs:
        grp = [r for r in rows if r["problem"] == name and r["reward"] is not None]
        rs = np.array([r["reward"] for r in grp])
        sd = rs.std() if len(rs) > 1 else 0.0
        for r in grp:
            r["advantage"] = float((r["reward"] - rs.mean()) / sd) if sd > 1e-6 else 0.0


def relabel(rows, probs, below, step):
    """Passing proofs that follow neither B nor A: examples of "turn A into this proof"."""
    return [dict(name=r["problem"], statement=probs[r["problem"]].thm, A=probs[r["problem"]].A, C=r["proof"],
                 reply=r["reply"], step=step)
            for r in rows if r["passed"] and r["error"] is None and r["sim_b"] < below and r["sim_a"] < below
            and r["proof"].strip() != probs[r["problem"]].A.strip()]


# ---- learning

class Learner:
    """Gradient steps on the trained weights (LoRA) of live.model."""

    def __init__(self, live, cfg):
        import mlx.optimizers as optim
        from mlx.utils import tree_flatten
        from mlx_lm.tuner.trainer import grad_checkpoint
        self.live, self.cfg = live, cfg
        m = live.model
        m.freeze()
        for _, mod in m.named_modules():
            if hasattr(mod, "lora_a"):
                mod.unfreeze(keys=["lora_a", "lora_b"], strict=False)
        # Recompute layer activations during the backward pass (less memory), but only while learning.
        self.cls = type(m.model.layers[0])
        self.plain = self.cls.__call__
        grad_checkpoint(m.model.layers[0])
        self.ckpt, self.cls.__call__ = self.cls.__call__, self.plain
        self.opt = optim.Adam(learning_rate=cfg["learning_rate"])
        log(f"trainable values: {sum(v.size for _, v in tree_flatten(m.trainable_parameters()))}")

    def step(self, items):
        """items: [(token ids, number of prompt tokens, coefficient)]. One step on the mean over items
        of coefficient * (mean negative log-probability of the completion). A positive coefficient
        makes the completion more likely. Returns the gradient norm before clipping."""
        import mlx.core as mx
        import mlx.nn as nn
        import mlx.optimizers as optim
        from mlx.utils import tree_map
        from .steer import nll
        if not items:
            return 0.0
        m = self.live.model
        loss_and_grad = nn.value_and_grad(m, lambda model, ids, n, c: c * nll(model, ids, n))
        acc = None
        self.cls.__call__ = self.ckpt
        try:
            for ids, n, c in items:
                _, g = loss_and_grad(m, ids, n, c)
                acc = g if acc is None else tree_map(lambda a, b: a + b, acc, g)
                mx.eval(acc)
        finally:
            self.cls.__call__ = self.plain
        acc, norm = optim.clip_grad_norm(tree_map(lambda a: a / len(items), acc), self.cfg["clip"])
        self.opt.update(m, acc)
        mx.eval(m.parameters(), self.opt.state)
        return float(norm)

    def save(self, out, start):
        import mlx.core as mx
        from mlx.utils import tree_flatten
        os.makedirs(f"{out}/adapters", exist_ok=True)
        mx.save_safetensors(f"{out}/adapters/adapters.safetensors",
                            dict(tree_flatten(self.live.model.trainable_parameters())))
        if not os.path.exists(f"{out}/adapters/adapter_config.json"):
            shutil.copy(f"{start}/adapter_config.json", f"{out}/adapters/adapter_config.json")


def encode(live, prompt_ids, reply):
    c = live.tok.encode(reply.strip() + "<|im_end|>\n", add_special_tokens=False)
    return prompt_ids + c, len(prompt_ids)


def learn_items(live, rows, probs, relabeled, lean_recs, cfg, words, layers, rng):
    """What one update learns: the graded programs (by advantage), some relabeled examples, and
    some Lean proof examples."""
    items = [(*encode(live, probs[r["problem"]].prompt_ids, r["reply"]), r["advantage"])
             for r in rows if r.get("advantage")]
    for x in rng.sample(relabeled, min(len(relabeled), cfg["relabeled"])):
        msgs = [{"role": "user", "content": prompt_text(cfg["prompt"], x["statement"], x["A"], x["C"], words, layers)}]
        items.append((*encode(live, live.view(msgs, think=False).ids, x["reply"]), 1.0))
    for x in rng.sample(lean_recs, cfg["lean_replay"]):
        p = live.tok.encode(x["prompt"], add_special_tokens=False)
        items.append((p + live.tok.encode(x["completion"], add_special_tokens=False), len(p), cfg["replay_weight"]))
    return items


# ---- the held-out test

def mean_or_none(xs):
    return float(np.mean(xs)) if xs else None


def test(live, test_probs, table, cfg, step, out):
    """One greedy program per held-out problem, and the proof without a program, all checked by Lean."""
    t0 = time.time()
    rows, plain = [], []
    for pr in test_probs:
        reply = live.generate(pr.messages, cfg["max_tokens"], 0.0, False)
        rows.append(try_program(live, pr, reply, table, cfg["proof_tokens"]))
        text, _ = generate(live, pr.v.ids, None, table, pr.first, cfg["proof_tokens"])
        plain.append(dict(problem=pr.name, reply="", code="", first=0.0, change={}, error=None,
                          proof=lean.tactics("```lean\n" + text + "\n```").strip()))
    lean_and_grade(rows + plain, {p.name: p for p in test_probs}, 0.0, cfg["first_scale"])
    ran = [r for r in rows if r["error"] is None]
    s = dict(step=step, problems=len(rows), ran=len(ran), grade=mean_or_none([r["reward"] for r in ran]),
             grade_without_program=mean_or_none([r["reward"] for r in plain]),
             valid=mean_or_none([r["valid"] for r in ran]), valid_without_program=mean_or_none([r["valid"] for r in plain]),
             passed=sum(r["passed"] for r in rows), passed_without_program=sum(r["passed"] for r in plain),
             sim_b=mean_or_none([r["sim_b"] for r in rows if r["passed"]]),
             sim_b_without_program=mean_or_none([r["sim_b"] for r in plain if r["passed"]]),
             minutes=(time.time() - t0) / 60)
    with open(f"{out}/test.jsonl", "a") as f:
        f.write(json.dumps(dict(s, rows=rows, plain=plain), ensure_ascii=False) + "\n")
    log(f"TEST after {step} updates: mean grade {s['grade']} (without a program {s['grade_without_program']}); "
        f"programs ran {s['ran']}/{s['problems']}; passed Lean {s['passed']} (without a program "
        f"{s['passed_without_program']}); similarity to B of passing proofs {s['sim_b']} (without a program "
        f"{s['sim_b_without_program']}); {s['minutes']:.1f} min")


# ---- the loop

def main(argv=None):
    import mlx.core as mx
    from ..model.live import Live
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="telepathy/finetune/rl.yaml")
    ap.add_argument("--set", action="append", default=[])
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(open(a.config))
    for kv in a.set:
        k, v = kv.split("=", 1)
        cfg[k] = yaml.safe_load(v)
    main_cfg, _ = settings([])
    words, layers = main_cfg["atob"]["words"], main_cfg["atob"]["layers"]
    out = cfg["out"]
    os.makedirs(out, exist_ok=True)
    state_path = f"{out}/state.json"
    state = json.load(open(state_path)) if os.path.exists(state_path) else dict(step=0, cursor=0)
    adapter = f"{out}/adapters" if os.path.exists(f"{out}/adapters/adapters.safetensors") else cfg["start"]
    live = Live(main_cfg["model_path"], adapter)
    log(f"model {main_cfg['model_path']} with the trained weights {adapter}; starting at update {state['step']}")
    learner = Learner(live, cfg)
    mx.random.seed(cfg["seed"] + state["step"])

    # Pairs: 0..5 build the instruction directions; test_from.. are held out; the rest train.
    all_pairs = [p for p in pairs(main_cfg["ftlean"], 100000) if a_and_b(p, words)]
    tf, (a0, a1) = cfg["test_from"], cfg["train_skip"]
    test_probs = [Problem(live, *a_and_b(all_pairs[i], words), cfg["prompt"], words, layers)
                  for i in range(tf, tf + cfg["test_pairs"])]
    train_ix = [i for i in range(a0, len(all_pairs)) if not (tf <= i < max(a1, tf + cfg["test_pairs"]))]
    rng = random.Random(cfg["seed"])
    rng.shuffle(train_ix)
    if cfg.get("only"):                         # a check: train on these pairs only, over and over
        train_ix = list(cfg["only"])
    lean_recs = [json.loads(l) for l in open("runs/ft_lean/data/train.jsonl")]
    rel_path = f"{out}/relabeled.jsonl"
    relabeled = [json.loads(l) for l in open(rel_path)] if os.path.exists(rel_path) else []
    log(f"{len(all_pairs)} usable pairs; {len(test_probs)} held out; {len(train_ix)} for training; "
        f"{len(relabeled)} relabeled examples so far")

    def get_table(rebuild):
        path = f"{out}/table.npz"
        if os.path.exists(path) and not rebuild:
            return load_table(path)
        t0 = time.time()
        table = build_table(live, [(s, ps[0]) for _, s, ps in all_pairs[:6]], words, layers)
        save_table(table, path)
        log(f"instruction directions rebuilt from the current model ({time.time() - t0:.0f} s)")
        return table

    table = get_table(rebuild=False)
    if state["step"] == 0 and not os.path.exists(f"{out}/test.jsonl"):
        test(live, test_probs, table, cfg, 0, out)
    while state["step"] < cfg["steps"]:
        step, t0 = state["step"] + 1, time.time()
        if state["step"] > 0 and state["step"] % cfg["table_every"] == 0 and state.get("table_at") != state["step"]:
            table = get_table(rebuild=True)
            state["table_at"] = state["step"]
        fw = cfg["first_weight"] * max(0.0, 1.0 - state["step"] / max(cfg["first_steps"], 1))
        chosen = []
        for _ in range(cfg["problems"]):
            i = train_ix[state["cursor"] % len(train_ix)]
            state["cursor"] += 1
            chosen.append(Problem(live, *a_and_b(all_pairs[i], words), cfg["prompt"], words, layers))
        probs = {pr.name: pr for pr in chosen}

        rows = []
        for pr in probs.values():
            ok = 0
            for _ in range(cfg["group"] + cfg["retries"]):       # a program that fails to run is replaced
                reply = live.generate(pr.messages, cfg["max_tokens"], cfg["temperature"], False)
                rows.append(try_program(live, pr, reply, table, cfg["proof_tokens"]))
                ok += rows[-1]["error"] is None
                if ok == cfg["group"]:
                    break
        t_write = time.time() - t0
        lean_and_grade(rows, probs, fw, cfg["first_scale"])
        t_lean = time.time() - t0 - t_write
        advantages(rows, probs)
        new = relabel(rows, probs, cfg["relabel_below"], step)
        if new:
            with open(rel_path, "a") as f:
                f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in new)
            relabeled += new
        items = learn_items(live, rows, probs, relabeled, lean_recs, cfg, words, layers, rng)
        norm = learner.step(items)
        learner.save(out, cfg["start"])
        t_all = time.time() - t0

        ran = [r for r in rows if r["error"] is None]
        s = dict(step=step, first_weight=round(fw, 3), reward=mean_or_none([r["reward"] for r in ran]),
                 ran=len(ran), programs=len(rows), first=mean_or_none([r["first"] for r in ran]),
                 valid=mean_or_none([r["valid"] for r in ran]),
                 passed=sum(r["passed"] for r in rows), sim_b=mean_or_none([r["sim_b"] for r in rows if r["passed"]]),
                 relabeled_new=len(new), relabeled_total=len(relabeled), learned=len(items), grad_norm=norm,
                 minutes=dict(write=t_write / 60, lean=t_lean / 60, all=t_all / 60))
        with open(f"{out}/log.jsonl", "a") as f:
            f.write(json.dumps(s) + "\n")
        with open(f"{out}/samples.jsonl", "a") as f:
            f.writelines(json.dumps(dict(r, step=step), ensure_ascii=False) + "\n" for r in rows)
        r3 = lambda x: None if x is None else round(x, 3)
        log(f"update {step}: mean grade {r3(s['reward'])}; ran {s['ran']}/{s['programs']}; first-tactic signal "
            f"{r3(s['first'])}; validity {r3(s['valid'])}; passed Lean {s['passed']}; similarity to B of passing proofs {r3(s['sim_b'])}; "
            f"relabeled +{len(new)} ({len(relabeled)}); {t_all / 60:.1f} min "
            f"(writing {t_write / 60:.1f}, Lean {t_lean / 60:.1f})")
        state["step"] = step
        json.dump(state, open(state_path, "w"))
        if step % cfg["test_every"] == 0 or step == cfg["steps"]:
            test(live, test_probs, table, cfg, step, out)
    log("done")


if __name__ == "__main__":
    main()
