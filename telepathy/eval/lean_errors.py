"""What goes wrong in plain attempts: the kinds of Lean's errors, before and after a fine-tune.

    kind(passed, msg)   passed | unknown name | syntax | no block | timeout | other
                        (other: Lean understood the proof, and the math failed)

The CLI runs the plain attempt on a fixed sample of miniF2F statements (Test by default, which no
training data comes from) and counts the kind of every round, and the pass rate.

    telepathy/run.sh lean-errors [--set adapter=runs/ft_lean/adapters] [--out runs/lean_errors_base]
"""
import collections, json, os, random, re, time

from ..setup.log import log
from ..setup.settings import settings, load_live
from ..tasks.lean import task as lean
from ..tasks.lean.judge import problems


def kind(passed, msg):
    if passed:
        return "passed"
    if "no ```lean block" in msg:
        return "no block"
    if "Lean took more than" in msg:
        return "timeout"
    if re.search(r"unknown (identifier|constant|tactic|namespace)", msg, re.I):
        return "unknown name"
    if re.search(r"unexpected token|unexpected identifier|expected '|unknown command|invalid syntax", msg):
        return "syntax"
    return "other"


def main(argv=None):
    cfg, a = settings(argv, extra=lambda ap: ap.add_argument("--out", default="runs/lean_errors"))
    ec = cfg["lean_errors"]
    os.makedirs(a.out, exist_ok=True)
    path = f"{a.out}/results.json"
    results = json.load(open(path)) if os.path.exists(path) else {}
    probs = problems(ec["split"])
    names = sorted(random.Random(ec["seed"]).sample(sorted(probs), ec["sample"]))
    live = load_live(cfg)
    t0 = time.time()
    for i, name in enumerate(names, 1):
        if name in results:
            continue
        got = lean.attempt(live, probs[name], cfg["attempt"])
        got["kinds"] = [kind(r["passed"], r["lean"]) for r in got["rounds"]]
        results[name] = got
        json.dump(results, open(path, "w"), indent=1, ensure_ascii=False)
        log(f"{i}/{len(names)} {name}: {got['kinds']} ({(time.time() - t0) / 60:.0f} min)")
    counts = collections.Counter(k for r in results.values() for k in r["kinds"])
    log(f"{sum(r['passed'] for r in results.values())} of {len(results)} passed; rounds by kind: "
        + ", ".join(f"{k} {counts[k]}" for k in ("passed", "unknown name", "syntax", "no block", "timeout", "other")))


if __name__ == "__main__":
    main()
