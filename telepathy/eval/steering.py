"""Matched-budget evaluation of steered and temperature-sampled proofs."""
import ast
import time


def evaluate_budget(attempt, tokens, checks, min_tokens=1):
    rows, used = [], 0
    start = time.monotonic()
    while len(rows) < checks and tokens - used >= min_tokens:
        row = attempt(tokens - used, rows)
        if not 0 <= row["tokens"] <= tokens - used:
            raise ValueError("candidate exceeded the generation budget")
        rows.append(row)
        used += row["tokens"]
    passed = [row for row in rows if row["passed"] and not row["error"]]
    return dict(tokens=used, attempts=len(rows), families=len({tuple(r["family"]) for r in passed}),
                solved=bool(passed), passed=len(passed), seconds=time.monotonic() - start, rows=rows)


def fragments(tree):
    for node in ast.walk(tree):
        if isinstance(node, (ast.If, ast.For, ast.While)):
            for field in ("body", "orelse"):
                block = getattr(node, field)
                if block:
                    yield "branch", block[0].lineno, node, field
        elif (isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
              and isinstance(node.value.func, ast.Name) and node.value.func.id == "write"):
            yield "write", node.lineno, node, None


def ablate(tree, target, field):
    if field is not None:
        setattr(target, field, [ast.Pass()])
        return tree

    class RemoveWrite(ast.NodeTransformer):
        def visit_Expr(self, node):
            return ast.Pass() if node is target else node

    return RemoveWrite().visit(tree)


def audit_program(code, probe, max_fragments):
    trace = {}
    original = probe(code, trace)
    report = dict(branch_hits=sorted(trace.get("lines", ())), write_hits=sorted(trace.get("writes", ())),
                  unobserved=[], redundant=[], consequential=[])
    if not original["passed"] or original["error"]:
        return report
    try:
        original_tree = ast.parse(code)
    except SyntaxError:
        return report
    for i, (kind, line, _, _) in enumerate(fragments(original_tree)):
        key = [kind, line]
        if line not in trace.get("writes" if kind == "write" else "lines", ()):
            report["unobserved"].append(key)
            continue
        if len(report["redundant"]) + len(report["consequential"]) >= max_fragments:
            continue
        tree = ast.parse(code)
        _, _, node, field = list(fragments(tree))[i]
        modified = probe(ast.unparse(ablate(tree, node, field)))
        same = (modified["passed"] and not modified["error"] and modified["family"] == original["family"])
        report["redundant" if same else "consequential"].append(key)
    return report
