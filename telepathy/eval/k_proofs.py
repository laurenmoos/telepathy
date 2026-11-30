"""k different approaches to one Lean statement, each one made by a program.

The model's only job is to write llm_programs (programs/runtime.py). Each program runs inside the
model while it reads the plain task prompt, and then the model attempts the proof as usual
(tasks/lean/task.py), thinking included. The goal of the programs is that each one leads to a
different approach, and that the proof still passes Lean. An approach is the set of tactic names in
the proof (signature): two passing proofs with different sets are different approaches.

    samples    k plain attempts, no program: how much diversity sampling alone gives
    programs   the plain attempt once; then the model writes k programs in one chat. For each one it
               sees the trace (programs/trace.py), the proof written with it, Lean's verdict, and
               whether the approach is new. The score is over the k program proofs.

The problems (problems_for) are the shortest mathd_* statements of miniF2F, every kproofs.stride-th,
or Lean Workbook statements held out from the Lean fine-tune. With kproofs.freeze, the read
instructions come from the cache in kproofs.cache_from, unchanged; programs name its instructions. Read instructions come from step 0 and the cache, as in the loop.

    telepathy/run.sh k-proofs [--set kproofs.problems=1 --set kproofs.k=2] [--out runs/k_proofs]

Results are saved after each problem and mode to <out>/results.json; a rerun goes on from there.
"""
import json, os, re, time

from ..instructions.cache import Cache
from ..instructions.read import gather, candidates
from ..programs.runtime import Program
from ..programs.trace import trace
from ..programs.write import describe, runs
from ..setup.log import log
from ..setup.settings import settings, load_live
from ..tasks.lean import task as lean
from ..tasks.lean.judge import problems
from ..tasks.lean.approach import signature

def problems_for(cfg):
    """{name: statement}: the shortest mathd_* of miniF2F (kproofs.source=minif2f), or Lean Workbook
    statements held out from the Lean fine-tune (kproofs.source=workbook, from kproofs.offset)."""
    kc = cfg["kproofs"]
    if kc["source"] == "workbook":
        from ..finetune.lean_data import held_out
        return held_out(cfg["ftlean"], kc["problems"], kc["offset"])
    return easy(cfg["task"]["split"], kc["problems"], kc["stride"])


def easy(split, n, stride):
    p = problems(split)
    names = sorted((n for n in p if n.startswith("mathd")), key=lambda n: (len(p[n][p[n].index("theorem"):]), n))
    return {m: p[m] for m in names[::stride][:n]}


def score(proofs):
    passed = [q for q in proofs if q["passed"]]
    return dict(passed=len(passed), distinct=len({tuple(q["signature"]) for q in passed}))


def code_of(reply):
    m = re.findall(r"```python\n(.*?)```", reply, re.S)
    return (m[0] if m else reply).strip()


def proof_of(got):
    """The passing round of an attempt, or its last round."""
    r = next((r for r in got["rounds"] if r["passed"]), got["rounds"][-1])
    return dict(proof=r["proof"], passed=r["passed"], lean=r["lean"], rounds=len(got["rounds"]),
                signature=signature(r["proof"]) if r["passed"] else [])


class Problem:
    """Step 0 for one statement: the plain prompt pass, and the read instructions."""

    def __init__(self, live, statement, cache, cfg, i, freeze=False):
        self.live, self.statement = live, statement
        task_prompt, part = lean.prompt(statement)
        self.view = live.view([{"role": "user", "content": task_prompt}])
        self.first, self.last = self.view.position_of(self.view.text.index(part)), len(self.view.ids) - 1
        self.plain, _ = gather(live, self.view.ids, cfg["read"]["layers"], range(self.first, self.last + 1))
        if not freeze:
            cache.match(candidates(self.plain, cfg["read"]["candidates"]), i, self.plain)
        self.cache, self.names = cache, cache.pick(cfg["write"]["show"])
        self.table = cache.table(self.names)

    def attempt(self, ac, code=None):
        program = (lambda: Program(code, self.view, self.first, self.last, self.table, len(self.live.layers))) if code else None
        return proof_of(lean.attempt(self.live, self.statement, ac, program=program))


def show(q):
    return f"```lean\n{q['proof'] or '(no proof)'}\n```\nLean: " + (
        "passed." if q["passed"] else "failed:\n" + "\n".join(q["lean"].splitlines()[:6]))


def programs(pr, kc, wc, ac):
    P, k, live = kc["prompts"], kc["k"], pr.live
    plain = pr.attempt(ac)
    log(f"  plain: {'passed' if plain['passed'] else 'failed'} {plain['signature']}")
    toks, rows = describe(pr.view, pr.first, pr.last, pr.cache, pr.names, pr.plain)
    messages = [{"role": "user", "content": P["write"].format(
        k=k, tokens=toks, first=pr.first, last=pr.last, layers=len(live.layers), instructions=rows,
        a=pr.names[0], b=pr.names[-1], plain=show(plain))}]
    seen = {tuple(plain["signature"]): "the proof without a program"} if plain["passed"] else {}
    proofs = []
    for j in range(1, k + 1):
        for tries in range(kc["rewrites"] + 1):
            reply = live.generate(messages, wc["max_tokens"], wc["temperature"], wc["think"]).split("</think>")[-1]
            messages.append({"role": "assistant", "content": reply.strip()})
            code = code_of(reply)
            try:
                compile(code, "<program>", "exec")
                text, events = trace(live, code, pr.view, pr.first, pr.last, pr.cache, pr.names, pr.plain)
            except SyntaxError as e:
                text, events = f"It does not run: line {e.lineno}: {e.msg}", [(e.lineno, "error", None, None, e.msg)]
            r = dict(code=code, trace=text, writes=sum(e[1] == "write" for e in events),
                     errors=[e[4] for e in events if e[1] == "error"])
            if runs(r) or tries == kc["rewrites"]:
                break
            messages.append({"role": "user", "content": P["not_run"].format(trace=text)})
        q = dict(pr.attempt(ac, code) if runs(r) else dict(proof="", passed=False, lean="the program did not run",
                                                             rounds=0, signature=[]), program=code, trace=text,
                 at=len(messages) - 1)                # the program's reply in messages
        sig = tuple(q["signature"])
        same = seen.get(sig) if q["passed"] else None
        if q["passed"] and same is None:
            seen[sig] = f"program {j}"
        q["new"] = bool(q["passed"] and same is None)
        proofs.append(q)
        log(f"  program {j}: " + ("did not run" if not runs(r) else "passed" if q["passed"] else "failed")
            + f" {q['signature']}" + (f" (same approach as {same})" if same else " (new)" if q["new"] else "")
            + f"\n{code}")
        if j < k:
            verdict = (f"That is the same approach as {same}." if same else
                       "That is a new approach." if q["new"] else "")
            messages.append({"role": "user", "content": P["result"].format(
                trace=text, proof=show(q), verdict=verdict, j=j + 1, k=k)})
    return dict(plain=plain, proofs=proofs, messages=messages, new=sum(q["new"] for q in proofs))


def samples(pr, kc, ac):
    proofs = []
    for _ in range(kc["k"]):
        proofs.append(pr.attempt(ac))
        log(f"  sample {len(proofs)}: {'passed' if proofs[-1]['passed'] else 'failed'} {proofs[-1]['signature']}")
    return dict(proofs=proofs)


def main(argv=None):
    cfg, a = settings(argv, extra=lambda ap: ap.add_argument("--out", default="runs/k_proofs"))
    kc = cfg["kproofs"]
    ac = dict(cfg["attempt"], rounds=kc["repairs"] + 1, think_tokens=kc["think_tokens"])
    os.makedirs(a.out, exist_ok=True)
    path = f"{a.out}/results.json"
    results = json.load(open(path)) if os.path.exists(path) else {}
    cache = Cache(cfg["cache"]["match"], cfg["cache"]["persist"], cfg["cache"]["patience"]).load(kc["cache_from"] or a.out)
    probs = problems_for(cfg)
    live = load_live(cfg)
    t0 = time.time()
    for i, (name, statement) in enumerate(probs.items()):
        done = results.setdefault(name, {})
        done["statement"] = statement
        if all(m in done for m in kc["modes"]):
            continue
        pr = Problem(live, statement, cache, cfg, i, kc["freeze"])
        log(f"{i + 1}/{len(probs)} {name}: {statement[statement.index('theorem'):].strip()}")
        for mode in kc["modes"]:
            if mode in done:
                continue
            log(f" {mode}")
            got = samples(pr, kc, ac) if mode == "samples" else programs(pr, kc, cfg["write"], ac)
            done[mode] = dict(got, **score(got["proofs"]))
            json.dump(results, open(path, "w"), indent=1, ensure_ascii=False)
            log(f" {mode}: {done[mode]['passed']} of {kc['k']} passed, {done[mode]['distinct']} distinct "
                f"({(time.time() - t0) / 60:.0f} min)")
        if not kc["freeze"]:
            cache.prune(i)
            cache.save(a.out)
    rows = [f"{'mode':<9} {'problems':>8} {'passed':>7} {'distinct':>8}"]
    for mode in kc["modes"]:
        rs = [r[mode] for r in results.values() if mode in r]
        rows.append(f"{mode:<9} {len(rs):>8} {sum(r['passed'] for r in rs):>7} {sum(r['distinct'] for r in rs):>8}")
    log("\n".join(rows))


if __name__ == "__main__":
    main()
