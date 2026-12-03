"""Changed-output and verified proof-family rewards."""
import re

WORD = re.compile(r"[A-Za-z_][A-Za-z_0-9'.]*[?!]?")
SYNTAX = {"by", "at", "with", "fun", "only", "from", "using", "this", "in", "then", "else", "if", "let",
          "do", "for", "show", "theorem", "lemma", "example", "lean", "sorry"}
HYP = re.compile(r"h[a-z]{0,3}[0-9']*")          # h, h1, hx, hab, h' (hypothesis names)
PROOF_CHANGE_CREDIT = 0.05
REWARD_VERSION = "proof_change_v1"
ARCHIVE_REWARD_VERSION = "displacement_v1"
REWARD_COMPONENTS = ("proof_change", "complete_proof", "target_match", "new_family")


def uncomment(proof):
    return re.sub(r"/-.*?-/|--[^\n]*", "", proof, flags=re.S)


def proof_key(row):
    return tuple(uncomment(row["proof"]).split()) if not row.get("error") else ()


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


def portfolio_rewards(rows, targeted):
    """Score one theorem's candidate group. Only a verified family can earn a diversity bonus."""
    seen = set()
    for row in rows:
        family = row["family"]
        passed = row["passed"] and not row["error"]
        bonus = bool(passed and (row["follows_target"] if targeted else family and family not in seen))
        changed = row.get("proof_changed") and not row["error"]
        row["reward_components"] = dict(proof_change=PROOF_CHANGE_CREDIT if changed else 0.0,
                                        complete_proof=float(passed),
                                        target_match=0.5 * bool(targeted and bonus),
                                        new_family=0.5 * bool(not targeted and bonus))
        row["reward"] = sum(row["reward_components"].values())
        if passed and family:
            seen.add(family)
