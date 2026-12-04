"""Normalize and compare proofs and identify tactics and lemma references."""
from difflib import unified_diff
import re

WORD = re.compile(r"[A-Za-z_][A-Za-z_0-9'.]*[?!]?")
SYNTAX = {"by", "at", "with", "fun", "only", "from", "using", "this", "in", "then", "else", "if", "let",
          "do", "for", "show", "theorem", "lemma", "example", "lean", "sorry"}
HYP = re.compile(r"h[a-z]{0,3}[0-9']*")          # h, h1, hx, hab, h' (hypothesis names)


def uncomment(proof):
    return re.sub(r"/-.*?-/|--[^\n]*", "", proof, flags=re.S)


def proof_key(row):
    return tuple(uncomment(row["proof"]).split()) if not row.get("error") else ()


def line_diff(before, after):
    diff = unified_diff(before.splitlines(), after.splitlines(), n=1, lineterm="")
    return "\n".join(list(diff)[2:])


def proof_delta(before, after):
    has_reference = "proof" in before and not before.get("error") and not after.get("error")
    return dict(
        proof_diff=line_diff(before.get("proof", ""), after["proof"]),
        changed_proof=proof_key(before) != proof_key(after) if has_reference else None,
        lean_verified_before=before.get("passed"), lean_verified_after=after.get("passed"),
    )


def names(proof, statement=""):
    """The tactic and lemma names in proof, in order, with their character spans: identifiers that
    are not syntax words, not one letter, not hypothesis names, and not names from the statement."""
    local = set(WORD.findall(statement))
    out = []
    for m in WORD.finditer(proof):
        w = m.group(0)
        if w in SYNTAX or len(w) == 1 or w in local or (HYP.fullmatch(w) and w != "have"):
            continue
        out.append((w, m.start(), m.end()))
    return out


def similarity(x, y):
    """2 * (longest common subsequence) / (len x + len y): 1 when the sequences are equal."""
    if not x or not y:
        return 0.0
    prev = [0] * (len(y) + 1)
    for a in x:
        cur = [0]
        for j, b in enumerate(y):
            cur.append(prev[j] + 1 if a == b else max(prev[j + 1], cur[j]))
        prev = cur
    return 2 * prev[-1] / (len(x) + len(y))
