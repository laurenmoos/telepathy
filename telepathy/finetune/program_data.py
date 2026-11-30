"""Training data for the program-writing fine-tune, from k_proofs runs in the programs mode.

A good program ran, its proof passed, and its approach was new (k_proofs.programs sets "new"). With
ftprog.mode=steer, a good program gave a new first tactic (k_proofs.steer sets "new"); no proof. Each
good program is one record: the writer's chat up to it, as the model reads it, and the program as
the reply. Lean records (from finetune/lean_data.py) are mixed in, ftprog.lean_per Lean records per
program record, so the Lean skill is kept.

    telepathy/run.sh program-data [--set ftprog.runs=[runs/ft_prog/collect]] [--out runs/ft_prog]
"""
import json, os, random

from ..setup.log import log
from ..setup.settings import settings


def good_records(tok, result, mode="programs"):
    p = result.get(mode)
    if not p:
        return []
    out = []
    for q in p["proofs"]:
        if q.get("new"):
            m = p["messages"]
            prompt = tok.apply_chat_template(m[:q["at"]], tokenize=False, add_generation_prompt=True,
                                             enable_thinking=False)
            out.append(dict(prompt=prompt, completion=m[q["at"]]["content"] + "<|im_end|>\n"))
    return out


def main(argv=None):
    cfg, a = settings(argv, extra=lambda ap: ap.add_argument("--out", default="runs/ft_prog"))
    fc = cfg["ftprog"]
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(cfg["model_path"])
    recs = [r for run in fc["runs"] for res in json.load(open(f"{run}/results.json")).values()
            for r in good_records(tok, res, fc.get("mode", "programs"))]
    lean = [json.loads(l) for l in open(f"{fc['lean_data']}/train.jsonl")]
    rng = random.Random(0)
    mix = recs + rng.sample(lean, min(len(lean), fc["lean_per"] * len(recs)))
    rng.shuffle(mix)
    n_valid = max(2, len(mix) // 20)
    os.makedirs(f"{a.out}/data", exist_ok=True)
    for name, part in (("valid", mix[:n_valid]), ("train", mix[n_valid:])):
        with open(f"{a.out}/data/{name}.jsonl", "w") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in part)
    log(f"{len(recs)} good programs, {len(mix) - len(recs)} Lean records; {len(mix) - n_valid} train, {n_valid} valid")


if __name__ == "__main__":
    main()
