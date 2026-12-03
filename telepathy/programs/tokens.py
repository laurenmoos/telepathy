"""Proof-pair selection and theorem-level partitioning."""
import json
import re

import numpy as np

SUFFIX = "```lean\n"
WORD = re.compile(r"[A-Za-z_][A-Za-z_0-9'.]*[?!]?")

def first_tactic(proof):
    m = WORD.search(proof)
    return m.group(0) if m else ""


def pairs(fc, n, seed=0, partition="train"):
    """Verified Lean records with at least two different first tactics."""
    from ..finetune.lean_data import eligible
    from ..finetune.verify import HEADER, statement_of
    by = {}
    for line in open(f"runs/ft_lean/data/{partition}.jsonl"):
        r = json.loads(line)
        by.setdefault(r["statement"], []).append(r["completion"].split("```lean\n", 1)[1].rsplit("\n```", 1)[0])
    text = {re.search(r"theorem\s+(\S+)", x["formal_statement"]).group(1): x["formal_statement"]
            for x in eligible(fc)[1]}
    out = [(k, HEADER + "\n" + statement_of(text[k]), v) for k, v in sorted(by.items())
           if k in text and len({first_tactic(p) for p in v}) > 1]
    rng = np.random.default_rng(seed)
    return [out[i] for i in rng.permutation(len(out))[:n]]


def split_pairs(items, construction_count):
    """Partition candidate pairs by canonical theorem statement before using any proof."""
    from ..finetune.lean_data import norm

    unique = {}
    for name, statement, proofs in items:
        key = norm(statement)
        if key in unique:
            unique[key][2].extend(proof for proof in proofs if proof not in unique[key][2])
        else:
            unique[key] = (name, statement, list(proofs))
    rows = list(unique.values())
    return rows[:construction_count], rows[construction_count:]
