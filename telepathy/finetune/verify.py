"""Batch-check Lean proofs and require a certificate of their axiom dependencies."""
import json
import os
import re
import subprocess
import tempfile

from ..tasks.lean.judge import ROOT, normalize

HEADER = "import Mathlib\n\nset_option maxHeartbeats 400000\n\nopen BigOperators Real Nat Topology Rat\n"
CERTIFICATE = "telepathy-axioms: "
VERIFIER_VERSION = 2
ALLOWED_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}


def statement_of(text):
    """A statement that ends with ":= by", from one that may end with ":= by sorry"."""
    text = re.sub(r"\s*sorry\s*$", "", text.rstrip())
    return re.sub(r":=\s*by$", ":= by", text)


def _file(items):
    lines, spans = HEADER.splitlines(), []
    for i, (_, statement, proof) in enumerate(items):
        s = re.sub(r"^(\s*)(theorem|lemma)\s+\S+", rf"\1theorem t_{i}", statement_of(statement), count=1)
        body = ["  " + line.replace("\t", "  ") for line in normalize(proof).strip("\n").splitlines()]
        start = len(lines) + 1
        lines += [f"section s_{i}", *s.splitlines(), *body]
        certificate = len(lines) + 1
        lines += ["run_cmd do", f"  let axioms ← Lean.collectAxioms `t_{i}",
                  f'  Lean.logInfo m!"{CERTIFICATE}{{axioms.toList}}"', f"end s_{i}", ""]
        spans.append((start, len(lines), start + 1 + len(s.splitlines()), certificate))
    return "\n".join(lines) + "\n", spans


def proof_for_family(proof, unused):
    """Mask only the source ranges Lean marked as unused simp arguments."""
    if not unused:
        return proof
    body = normalize(proof).strip("\n").replace("\t", "  ").splitlines()
    for start, column, end, end_column in unused:
        for line in range(start, end + 1):
            text = body[line]
            lo = max(0, column - 2) if line == start else 0
            hi = min(len(text), end_column - 2) if line == end else len(text)
            if hi > lo:
                body[line] = text[:lo] + " " * (hi - lo) + text[hi:]
    return "\n".join(body)


def check_many(items, timeout=600, lines=False, canonical=False):
    """Return verdicts, with optional error lines and proof text for family scoring."""
    if not items:
        return {}

    def failure(message):
        return {key: (False, message) + (([],) if lines else ()) + ((p,) if canonical else ())
                for key, _, p in items}

    text, spans = _file(items)
    with tempfile.NamedTemporaryFile("w", suffix=".lean", delete=False) as f:
        f.write(text)
        path = f.name
    try:
        r = subprocess.run(["lake", "env", "lean", "--json", path], cwd=ROOT, capture_output=True,
                           text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        if len(items) == 1:
            return failure(f"Lean took more than {timeout} seconds")
        halfway = len(items) // 2
        return {**check_many(items[:halfway], timeout, lines, canonical),
                **check_many(items[halfway:], timeout, lines, canonical)}
    except OSError as e:
        return failure(f"Lean could not run: {e}")
    finally:
        os.remove(path)

    messages = [[] for _ in items]
    errors = [[] for _ in items]
    unused = [[] for _ in items]
    certificates = [None for _ in items]
    if r.returncode not in (0, 1) or r.stderr.strip():
        return failure(f"Lean process failed (exit {r.returncode}): {r.stderr.strip()}")
    for row in r.stdout.splitlines():
        try:
            entry = json.loads(row)
            source = entry["fileName"]
            line, column = entry["pos"]["line"], entry["pos"]["column"]
            level, data = entry["severity"], entry["data"]
        except (ValueError, KeyError, TypeError):
            return failure(f"Unmapped Lean diagnostic: {row}")
        index = next((i for i, (start, end, _, _) in enumerate(spans) if start <= line <= end), None)
        if index is None or os.path.realpath(source) != os.path.realpath(path):
            return failure(f"Unmapped Lean diagnostic: {row}")
        _, _, body, certificate = spans[index]
        if canonical and level == "warning" and entry.get("kind") == "linter.unusedSimpArgs":
            end = entry.get("endPos") or {}
            end_line = end.get("line", 0)
            if body <= line <= end_line < certificate and isinstance(end.get("column"), int):
                unused[index].append((line - body, column, end_line - body, end["column"]))
        if line == certificate and level == "information" and data.startswith(CERTIFICATE):
            axioms = re.fullmatch(r"\[([^\[\]]*)\]", data.removeprefix(CERTIFICATE))
            certificates[index] = set(axioms[1].split(", ")) - {""} if axioms else None
        else:
            severity = "info" if level == "information" else level
            messages[index].append(f"proof.lean:{line}:{column}: {severity}: {data}")
            if level == "error":
                errors[index].append(line - body)
    if r.returncode and not any(errors):
        return failure(f"Lean failed without a mapped error (exit {r.returncode})")

    result = {}
    for i, (key, _, proof) in enumerate(items):
        axioms = certificates[i]
        has_sorry = any("declaration uses 'sorry'" in message for message in messages[i])
        ok = not errors[i] and not has_sorry and axioms is not None and axioms <= ALLOWED_AXIOMS
        if not errors[i] and not ok and not has_sorry:
            reason = "Missing axiom certificate" if axioms is None else f"Unexpected axioms: {axioms - ALLOWED_AXIOMS}"
            messages[i].append(reason)
        result[key] = (ok, "\n".join(messages[i])) + ((errors[i],) if lines else ())
        if canonical:
            result[key] += (proof_for_family(proof, unused[i]) if ok else proof,)
    return result
