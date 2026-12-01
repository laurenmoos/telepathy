"""The grade of a program that should turn proof A into proof B.

The goal: with the program running, the model writes a proof that passes Lean and follows B's
steps rather than A's. The grade:

    validity * direction  +  first_weight * first

    validity    1 if the proof passes Lean; otherwise the share of its lines before Lean's first
                error (n/(n+1) if every line ran but goals are left open). Dense, and always
                aimed at a valid proof.
    direction   (1 + similarity to B - similarity to A) / 2, in [0, 1]: the proof's tactic and
                lemma names compared with B's and A's, in order.
    first       the rise in the log-probability of B's first tactic minus the rise for A's, divided
                by first_scale and clipped to [-1, 1]. A cheap signal for the start of training;
                first_weight goes to 0 as training goes on.

    names(proof, statement)            [(name, start, end)]: the tactic and lemma names in a proof
    similarity(x, y)                   0..1: how much two name sequences agree, in order
    validity(passed, error_lines, proof)
    grade(first, validity, sim_b, sim_a, first_weight, first_scale)
"""
import re

WORD = re.compile(r"[A-Za-z_][A-Za-z_0-9'.]*[?!]?")
SYNTAX = {"by", "at", "with", "fun", "only", "from", "using", "this", "in", "then", "else", "if", "let",
          "do", "for", "show", "theorem", "lemma", "example", "lean", "sorry"}
HYP = re.compile(r"h[a-z]{0,3}[0-9']*")          # h, h1, hx, hab, h' (hypothesis names)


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


def validity(passed, error_lines, proof):
    """1 if passed; else the share of the proof's lines before the first error. error_lines are
    proof lines from finetune.verify.check_many(lines=True); a negative one (goals left open)
    means every line ran."""
    n = max(len(proof.strip().splitlines()), 1)
    if passed:
        return 1.0
    inside = [l for l in error_lines if l >= 0]
    if inside:
        return min(min(inside), n) / n
    return n / (n + 1) if error_lines else 0.0


def grade(first, valid, sim_b, sim_a, first_weight, first_scale=4.0):
    direction = (1.0 + sim_b - sim_a) / 2
    return valid * direction + first_weight * max(-1.0, min(1.0, first / first_scale))
