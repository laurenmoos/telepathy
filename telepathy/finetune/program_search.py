"""Validate and apply patches to steering programs."""

import ast
from collections import Counter
import re

from ..programs.vector import Expr, call, compile_program


DIFF_PREFIX = "<<<<<<< SEARCH\n"


def submitted_program(reply, bank):
    """Keep one complete, compilable program and canonicalize cosmetic differences."""
    return validate_submission(reply, bank)[0]


def validate_submission(reply, bank):
    """Return canonical source or the first reason the submission was rejected."""
    code = reply.strip()
    fenced = re.fullmatch(r"```(?:python)?\s*\n([\s\S]+?)\n?```", code)
    if fenced:
        code = fenced[1].strip()
    if not code:
        return None, "Empty writer reply"
    if len(code) > 4096:
        return None, "Steering program exceeds the length limit"
    try:
        normalized = ast.unparse(ast.parse(code))
        if compile_program(normalized, bank):
            return normalized, None
    except (SyntaxError, ValueError, RecursionError) as error:
        return None, str(error)
    return None, "Expected at least one activation write"


def conditional_crossover(parent_a, parent_b, bank, feature, threshold, *, reverse=False):
    """Gate each parent's writes with complementary per-token masks."""
    parents = (parent_a, parent_b)
    trees = [ast.parse(parent) for parent in parents]
    names = {node.id for tree in trees for node in ast.walk(tree) if isinstance(node, ast.Name)}
    gate = "crossover_gate"
    while gate in names:
        gate += "_"
    comparison = "<=" if reverse else ">"
    lines = [f"{gate} = [value {comparison} {threshold!r} for value in read({feature!r})]"]
    for branch, (parent, tree) in enumerate(zip(parents, trees, strict=True)):
        writes = iter(compile_program(parent, bank))
        for statement in tree.body:
            if isinstance(statement, ast.Assign):
                lines.append(ast.unparse(statement))
                continue
            write = next(writes)
            amount = ast.unparse(statement.value.args[1])
            zero = "False" if write.amount.boolean else "0"
            if write.amount.op in {"read", "each", "in_reply"}:
                value, loop = "amount", f"amount, flag in zip({amount}, {gate})"
            else:
                value, loop = f"({amount})", f"flag in {gate}"
            left, right = (value, zero) if branch == 0 else (zero, value)
            lines.append(f"write({write.name!r}, [{left} if flag else {right} for {loop}])")
    return submitted_program("\n".join(lines), bank)


def conditional_candidates(parent_a, parent_b, bank, existing, rng, limit):
    """Try distinct gate directions and thresholds that both parents can read."""
    earliest_write = min(bank[op.name][0] for parent in (parent_a, parent_b)
                         for op in compile_program(parent, bank))
    options = [(feature, threshold, reverse) for feature in sorted(bank) if bank[feature][0] <= earliest_write
               for threshold in (0.0, -0.75, 0.75) for reverse in (False, True)]
    rng.shuffle(options)
    for feature, threshold, reverse in options:
        source = conditional_crossover(parent_a, parent_b, bank, feature, threshold, reverse=reverse)
        if source and source not in existing:
            yield source
            limit -= 1
            if limit == 0:
                return


def instruction_mutations(parent, bank, existing, rng, limit):
    """Replace one read/write instruction or scale one write in a compiled parent."""
    tree = ast.parse(parent)
    writes = {op.line: op for op in compile_program(parent, bank)}
    edits = []
    for node in ast.walk(tree):
        is_write = call(node, "write", 2)
        if not is_write and not call(node, "read", 1):
            continue
        edits.extend((node, 0, ast.Constant(name)) for name in sorted(bank) if name != node.args[0].value)
        if is_write:
            amount = writes[node.lineno].amount
            original = ast.unparse(node.args[1])
            for gain in (-1.0, 0.5, 1.5):
                if amount.boolean:
                    value = f"[{gain!r} if enabled else 0 for enabled in {original}]"
                elif amount.op in {"read", "each", "in_reply"}:
                    value = f"[{gain!r} * amount for amount in {original}]"
                else:
                    value = f"{gain!r} * ({original})"
                edits.append((node, 1, ast.parse(value, mode="eval").body))
    rng.shuffle(edits)
    for node, index, replacement in edits:
        original = node.args[index]
        node.args[index] = replacement
        source = submitted_program(ast.unparse(tree), bank)
        node.args[index] = original
        if source and source not in existing and changed_lines(parent, source, bank):
            yield source
            limit -= 1
            if not limit:
                return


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
