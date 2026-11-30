"""Training records from proof-to-proof runs (eval/a_to_b.py): the problem, and the model's best program.

For each pair whose best program gained at least --min-gain, one record: the problem message as
a_to_b writes it with no pool (no credited instructions, no example programs), and the program as
the reply. Lean records (finetune/lean_data.py) are mixed in, --lean-per per program record.

    python -m telepathy.finetune.atob_data --runs runs/atob_proof --out runs/atob_train [--min-gain 0.1]
"""
import argparse, json, os, random

from ..setup.log import log
from ..setup.settings import settings


def main(argv=None):
    cfg, a = settings(argv, extra=lambda ap: (ap.add_argument("--runs", nargs="+", default=["runs/atob_proof"]),
                                              ap.add_argument("--out", default="runs/atob_train"),
                                              ap.add_argument("--min-gain", type=float, default=0.1),
                                              ap.add_argument("--lean-per", type=int, default=2)))
    from transformers import AutoTokenizer
    from ..eval.a_to_b import instructions_text
    from ..programs.tokens import first_tactic, pairs
    ac = cfg["atob"]
    tok = AutoTokenizer.from_pretrained(cfg["model_path"])
    stmt = {n: s for n, s, _ in pairs(cfg["ftlean"], 200)}
    P = ac["prompts"][ac["stage"]]
    recs = []
    for run in a.runs:
        for line in open(f"{run}/results.jsonl"):
            r = json.loads(line)
            ok = [t for t in r["tries"] if t["gain"] is not None and not t["error"]]
            if not ok or r["name"] not in stmt:
                continue
            best = max(ok, key=lambda t: t["gain"])
            if best["gain"] < a.min_gain:
                continue
            s = stmt[r["name"]]
            msg = P["write"].format(statement=s[s.index("theorem"):].strip(), A=r["A"], B=r["B"],
                                    a=first_tactic(r["A"]), b=first_tactic(r["B"]),
                                    instructions=instructions_text(ac["words"], ac["layers"], []), examples="")
            prompt = tok.apply_chat_template([{"role": "user", "content": msg}], tokenize=False,
                                             add_generation_prompt=True, enable_thinking=False)
            recs.append(dict(prompt=prompt, completion=f"```python\n{best['code'].strip()}\n```<|im_end|>\n",
                             statement=r["name"], gain=best["gain"]))
    lean = [json.loads(l) for l in open("runs/ft_lean/data/train.jsonl")]
    rng = random.Random(0)
    mix = recs + rng.sample(lean, min(len(lean), a.lean_per * len(recs)))
    rng.shuffle(mix)
    n_valid = max(2, len(mix) // 10)
    os.makedirs(f"{a.out}/data", exist_ok=True)
    for name, part in (("valid", mix[:n_valid]), ("train", mix[n_valid:])):
        with open(f"{a.out}/data/{name}.jsonl", "w") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in part)
    log(f"{len(recs)} program records (best gain at least {a.min_gain}), {len(mix) - len(recs)} Lean records; "
        f"{len(mix) - n_valid} train, {n_valid} valid")


if __name__ == "__main__":
    main()
