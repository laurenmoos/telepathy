"""The three-part grade of a program that should turn proof A into proof B.

    part 1 (dense)   how much more ready the model becomes to write B's logic tokens, minus how much
                     more ready for A's, if that rises. Logic tokens: the tokens of tactic and lemma
                     names (`nlinarith`, `sq_nonneg`), not brackets, variables or hypothesis names.
    part 2           the proof the model writes with the program passes Lean
    part 3 (sparse)  it passes Lean and follows B's approach: B's names, in B's order

    names(proof, statement)    [(name, start, end)]: the tactic and lemma names in a proof
    similarity(x, y)           0..1: how much two name sequences agree, in order
    token_positions(offsets, spans)   the token indices that overlap the spans
    reward(part1, passed, sim_b, w)    the weighted grade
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


def token_positions(offsets, spans):
    """The indices of the tokens whose character range overlaps any (start, end) span."""
    return [i for i, (s, e) in enumerate(offsets) if any(s < b and a < e for a, b in spans)]


def weights(t, w0, w1):
    """The part weights at training progress t in [0, 1]: from w0 at the start to w1 at the end."""
    t = min(max(t, 0.0), 1.0)
    return [a + (b - a) * t for a, b in zip(w0, w1)]


def reward(part1, passed, sim_b, w, scale=2.0):
    """w: the weights of the three parts. Part 1 is scaled and clipped to [-1, 1]."""
    p1 = max(-1.0, min(1.0, scale * part1))
    p2 = 1.0 if passed else 0.0
    return w[0] * p1 + w[1] * p2 + w[2] * p2 * sim_b
