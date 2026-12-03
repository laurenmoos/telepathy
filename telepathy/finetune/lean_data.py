"""Training data for the Lean fine-tune, from Lean Workbook (data/lean_workbook/lean_workbook.json).

Each statement offers many machine-found proofs. A random sample of ftlean.statements statements of at most ftlean.max_chars characters
is taken. Up to ftlean.candidates of them with different
tactic sets are checked by our own Lean (finetune/verify.py), and up to ftlean.per that pass are
kept. No statement that is in miniF2F (Valid or Test) is used.

A record is the attempt's own prompt, TASK_PROMPT, rendered as the model reads it with an empty
thinking block, and the proof as the reply:

    {"prompt": "<|im_start|>user ... <think>\\n\\n</think>\\n\\n", "completion": "```lean ...```<|im_end|>\\n"}

Training (finetune/train.py) learns only the completion.

    telepathy/run.sh lean-data [--set ftlean.statements=3000] [--out runs/ft_lean]

Lean's verdicts are saved to <out>/verified.jsonl as they come in, and a rerun goes on from there.
With ftlean.check=false, nothing more is checked: the records use only the proofs checked so far.
The records go to <out>/data/train.jsonl and valid.jsonl.
"""
import hashlib, json, os, random, re
from concurrent.futures import ProcessPoolExecutor

from ..setup.log import log
from ..setup.settings import settings
from ..tasks.lean import task as lean
from ..tasks.lean.approach import signature
from ..tasks.lean.judge import problems
from .verify import HEADER, VERIFIER_VERSION, check_many, statement_of

WORKBOOK = os.environ.get("TELEPATHY_WORKBOOK", "data/lean_workbook/lean_workbook.json")


def norm(text):
    """A statement without its name, header, ":= by" or "sorry", with whitespace collapsed."""
    text = text[text.index("theorem"):]
    text = re.sub(r"^theorem\s+\S+", "", text)
    text = re.sub(r":=\s*by(\s+sorry)?\s*$", "", text.strip())
    return " ".join(text.split())


def candidates(workbook, banned, per):
    """[(key, statement, proof)]: per statement, the first `per` proofs with different tactic sets."""
    out = []
    for item in workbook:
        st = item["formal_statement"]
        if not item.get("proof") or norm(st) in banned:
            continue
        name = re.search(r"theorem\s+(\S+)", st).group(1)
        seen = set()
        for proof in item["proof"]:
            sig = tuple(signature(proof))
            if sig in seen:
                continue
            seen.add(sig)
            out.append((f"{name}#{len(seen) - 1}", statement_of(st), proof))
            if len(seen) == per:
                break
    return out


def eligible(fc):
    """(the workbook statements with proofs, at most ftlean.max_chars long; the training sample of them)."""
    wb = [x for x in json.load(open(WORKBOOK)) if x.get("proof")]
    wb = sorted((x for x in wb if len(x["formal_statement"]) <= fc["max_chars"]), key=lambda x: x["formal_statement"])
    return wb, random.Random(fc["seed"]).sample(wb, min(fc["statements"], len(wb)))


def held_out(fc, n, offset=0):
    """{name: statement}: n workbook statements that are not in the training sample nor in miniF2F,
    in a fixed random order, from `offset`. Each statement has the miniF2F header."""
    wb, sample = eligible(fc)
    used = {norm(x["formal_statement"]) for x in sample}
    banned = {norm(s) for split in ("Valid", "Test") for s in problems(split).values()}
    rest = []
    for item in wb:
        key = norm(item["formal_statement"])
        if key not in used and key not in banned:
            rest.append(item)
            used.add(key)
    rest = random.Random(fc["seed"] + 1).sample(rest, len(rest))[offset:offset + n]
    return {re.search(r"theorem\s+(\S+)", x["formal_statement"]).group(1):
            HEADER + "\n" + statement_of(x["formal_statement"]) for x in rest}


def record(tok, statement, proof):
    full = statement if "import" in statement else HEADER + "\n" + statement
    prompt = tok.apply_chat_template([{"role": "user", "content": lean.prompt(full)[0]}], tokenize=False,
                                     add_generation_prompt=True, enable_thinking=False)
    return dict(prompt=prompt, completion=f"```lean\n{proof.strip()}\n```<|im_end|>\n",
                theorem=norm(statement))


def main(argv=None):
    cfg, a = settings(argv, extra=lambda ap: ap.add_argument("--out", default="runs/ft_lean"))
    fc = cfg["ftlean"]
    os.makedirs(f"{a.out}/data", exist_ok=True)
    banned = {norm(s) for split in ("Valid", "Test") for s in problems(split).values()}
    _, wb = eligible(fc)
    todo = candidates(wb, banned, fc["candidates"])
    fingerprints = {key: hashlib.sha256(f"{statement}\0{proof}".encode()).hexdigest()
                    for key, statement, proof in todo}
    path = f"{a.out}/verified.jsonl"
    done = {}
    if os.path.exists(path):
        for line in open(path):
            r = json.loads(line)
            if r.get("version") == VERIFIER_VERSION and r.get("fingerprint") == fingerprints.get(r["key"]):
                done[r["key"]] = r
    left = [c for c in todo if c[0] not in done] if fc["check"] else []
    log(f"{len(wb)} statements, {len(todo)} candidate proofs, {len(left)} left to check")
    batches = [left[i:i + fc["batch"]] for i in range(0, len(left), fc["batch"])]
    with ProcessPoolExecutor(fc["workers"]) as pool, open(path, "a") as f:
        for n, got in enumerate(pool.map(check_many, batches), 1):
            for key, (ok, msg) in got.items():
                done[key] = dict(key=key, passed=ok, lean=msg[:500], version=VERIFIER_VERSION,
                                 fingerprint=fingerprints[key])
                f.write(json.dumps(done[key], ensure_ascii=False) + "\n")
            f.flush()
            ok = sum(r["passed"] for r in done.values())
            log(f"batch {n}/{len(batches)}: {ok} of {len(done)} proofs passed")

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(cfg["model_path"])
    kept = {}
    for key, st, proof in todo:
        name = key.split("#")[0]
        if done.get(key, {}).get("passed") and len(kept.setdefault(name, [])) < fc["per"]:
            kept[name].append(record(tok, st, proof))
    split = {"train": [], "valid": []}
    for name, recs in kept.items():
        valid = int(hashlib.md5(recs[0]["theorem"].encode()).hexdigest(), 16) % 100 < fc["valid_percent"]
        split["valid" if valid else "train"] += [dict(r, statement=name) for r in recs]
    for s, recs in split.items():
        with open(f"{a.out}/data/{s}.jsonl", "w") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in recs)
    log(f"{sum(bool(v) for v in kept.values())} statements with a passing proof; "
        f"{len(split['train'])} train and {len(split['valid'])} valid records")


if __name__ == "__main__":
    main()
