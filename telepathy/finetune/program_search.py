"""Validate and apply patches to steering programs."""

import ast
from collections import Counter
import re

from ..programs.vector import Expr, compile_program


DIFF_PREFIX = "<<<<<<< SEARCH\n"


def submitted_program(reply, bank):
    """Keep one complete, compilable program and canonicalize cosmetic differences."""
    code = reply.strip()
    fenced = re.fullmatch(r"```(?:python)?\s*\n([\s\S]+?)\n?```", code)
    if fenced:
        code = fenced[1].strip()
    if not code or len(code) > 4096:
        return None
    try:
        normalized = ast.unparse(ast.parse(code))
        if compile_program(normalized, bank):
            return normalized
    except (SyntaxError, ValueError, RecursionError):
        pass
    return None


def apply_source_diff(parent, reply):
    """Apply nonoverlapping SEARCH/REPLACE hunks to the exact parent source."""
    patch = reply.strip()
    if not patch or len(patch) > 4096:
        return None
    fenced = re.fullmatch(r"```(?:diff|patch|python|text)?[ \t]*\n([\s\S]+?)\n?```", patch)
    if fenced:
        patch = fenced[1]
    original, lines = parent.splitlines(), patch.splitlines()
    markers = {"<<<<<<< SEARCH", "=======", ">>>>>>> REPLACE"}
    edits, cursor = [], 0
    while cursor < len(lines):
        if not lines[cursor].strip():
            cursor += 1
            continue
        if lines[cursor] != "<<<<<<< SEARCH" or len(edits) >= 8:
            return None
        try:
            middle = lines.index("=======", cursor + 1)
            end = lines.index(">>>>>>> REPLACE", middle + 1)
        except ValueError:
            return None
        before, after = lines[cursor + 1:middle], lines[middle + 1:end]
        if not before or markers.intersection(before + after):
            return None
        matches = [i for i in range(len(original) - len(before) + 1)
                   if original[i:i + len(before)] == before]
        if len(matches) != 1:
            return None
        start, = matches
        edits.append((start, start + len(before), after))
        cursor = end + 1
    if not edits:
        return None
    edits.sort(key=lambda edit: edit[0])
    if any(left[1] > right[0] for left, right in zip(edits, edits[1:])):
        return None
    for start, stop, after in reversed(edits):
        original[start:stop] = after
    return "\n".join(original)


def apply_diff(parent, reply, bank):
    """Apply the patch, then validate and canonicalize the steering program."""
    source = apply_source_diff(parent, reply)
    return submitted_program(source, bank) if source is not None else None


def expression_key(node):
    if not isinstance(node, Expr):
        return node
    return node.op, tuple(expression_key(arg) for arg in node.args)


def changed_lines(parent, child, bank):
    """Identify changed writes even if their operands changed through an assignment."""
    old = Counter((write.name, expression_key(write.amount)) for write in compile_program(parent, bank))
    changed = []
    for write in compile_program(child, bank):
        entry = write.name, expression_key(write.amount)
        if old[entry]:
            old[entry] -= 1
        else:
            changed.append(write.line)
    return changed
