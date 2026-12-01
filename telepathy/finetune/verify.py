"""Lean checks many proofs in one file, so Mathlib is imported once per batch, not once per proof.

    check_many([(key, statement, proof)])   {key: (passed, Lean's messages for that theorem)}
    check_many(items, lines=True)            {key: (passed, messages, [proof line of each error])}

A statement ends with ":= by" (a trailing sorry is stripped). Each theorem is renamed t_<i> and put
in its own section, and each of Lean's messages goes to the theorem whose lines it points at. A proof
passes with no error and no sorry, as in tasks/lean/judge.check. If the whole file runs out of time,
the batch is split in half and each half is checked again, down to single theorems.
"""
import os, re, subprocess, tempfile

from ..tasks.lean.judge import ROOT, normalize

HEADER = "import Mathlib\n\nset_option maxHeartbeats 400000\n\nopen BigOperators Real Nat Topology Rat\n"
MSG = re.compile(r"^proof\.lean:(\d+):\d+: ", re.M)


def statement_of(text):
    """A statement that ends with ":= by", from one that may end with ":= by sorry"."""
    text = re.sub(r"\s*sorry\s*$", "", text.rstrip())
    return re.sub(r":=\s*by$", ":= by", text)


def _file(items):
    lines, spans = HEADER.splitlines(), []
    for i, (_, statement, proof) in enumerate(items):
        s = re.sub(r"^(\s*)(theorem|lemma)\s+\S+", rf"\1theorem t_{i}", statement_of(statement), count=1)
        body = [("  " + l.replace("\t", "  ")) for l in normalize(proof).strip("\n").splitlines()]
        start = len(lines) + 1
        lines += [f"section s_{i}", *s.splitlines(), *body, f"end s_{i}", ""]
        spans.append((start, len(lines), start + 1 + len(s.splitlines())))   # the proof's first line
    return "\n".join(lines) + "\n", spans


def check_many(items, timeout=600, lines=False):
    """lines: also give, for each error, its line in the proof (0 is the proof's first line; a
    negative line points at the statement, as Lean does for goals the proof leaves open)."""
    if not items:
        return {}
    text, spans = _file(items)
    with tempfile.NamedTemporaryFile("w", suffix=".lean", dir=ROOT, delete=False) as f:
        f.write(text)
        path = f.name
    try:
        r = subprocess.run(["lake", "env", "lean", path], cwd=ROOT, capture_output=True, text=True, timeout=timeout)
        out = (r.stdout + r.stderr).replace(path, "proof.lean")
    except subprocess.TimeoutExpired:
        if len(items) == 1:
            return {items[0][0]: (False, f"Lean took more than {timeout} seconds") + (([],) if lines else ())}
        h = len(items) // 2
        return {**check_many(items[:h], timeout, lines), **check_many(items[h:], timeout, lines)}
    finally:
        os.remove(path)
    msgs, err_lines = [[] for _ in items], [[] for _ in items]
    starts = [m.start() for m in MSG.finditer(out)] + [len(out)]
    for a, b in zip(starts, starts[1:]):
        line = int(MSG.match(out, a).group(1))
        for i, (s, e, body) in enumerate(spans):
            if s <= line <= e:
                m = out[a:b].strip()
                msgs[i].append(m)
                if ": error" in m.split("\n", 1)[0]:
                    err_lines[i].append(line - body)
                break
    got = {}
    for (key, _, _), m, el in zip(items, msgs, err_lines):
        msg = "\n".join(m)
        got[key] = ("error" not in msg and "sorry" not in msg, msg) + ((el,) if lines else ())
    return got
