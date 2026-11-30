"""The approach of a Lean proof: the set of tactic names in it.

    signature(proof)   sorted tactic names: the first word of each line and of each piece after
                       <;>, ;, := by and by. Two passing proofs with different sets are different
                       approaches.
"""
import re

SPLIT = re.compile(r"<;>|;|:=\s*by\b|\bby\b|\bfrom\b|\bthen\b|\belse\b")
WORD = re.compile(r"[A-Za-z_][A-Za-z_0-9'.]*[?!]?")


def signature(proof):
    out = set()
    for line in proof.splitlines():
        for piece in SPLIT.split(line.strip().lstrip("·").strip()):
            m = WORD.match(piece.strip())
            if m:
                out.add(m.group())
    return sorted(out)
