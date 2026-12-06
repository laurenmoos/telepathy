"""Name and edit callable functions without changing their identity in crossover."""

import ast
from copy import deepcopy
import hashlib
import json
from textwrap import dedent

from ...programs.vector import call, compile_program


def function_definitions(source):
    return {
        node.name: dict(source=ast.unparse(node), parameters=[arg.arg for arg in node.args.args])
        for node in ast.parse(source).body if isinstance(node, ast.FunctionDef)
    }


def version(definition):
    body = deepcopy(definition)
    body.name = "function"
    digest = hashlib.sha256(ast.unparse(body).encode()).hexdigest()
    return f"fn_{digest[:12]}"


def versioned(source):
    tree = ast.parse(source)
    names = {node.name: version(node) for node in tree.body if isinstance(node, ast.FunctionDef)}
    seen = set()
    body = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            node.name = names[node.name]
            if node.name in seen:
                continue
            seen.add(node.name)
        elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            target = node.value.func
            if isinstance(target, ast.Name) and target.id in names:
                target.id = names[target.id]
        body.append(node)
    tree.body = body
    return ast.unparse(tree), {old: new for old, new in names.items() if old != new}


def promote_function(source, bank=None):
    """Keep the learned writes and expose one strength parameter."""
    tree = ast.parse(source)
    types = {op.line: op.amount.boolean for op in compile_program(source, bank)} if bank else {}
    if any(node.id in {"arg0", "amount"} for node in ast.walk(tree) if isinstance(node, ast.Name)):
        # Choose local argument names that don't shadow the learned program.
        identifiers = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
        suffix = next(i for i in range(len(identifiers) + 1)
                      if f"arg{i}" not in identifiers and f"amount{i}" not in identifiers)
        scale, value = f"arg{suffix}", f"amount{suffix}"
    else:
        scale, value = "arg0", "amount"
    for statement in tree.body:
        if not isinstance(statement, ast.Expr) or not call(statement.value, "write", 2):
            continue
        amount = statement.value.args[1]
        text = ast.unparse(amount)
        vector = isinstance(amount, (ast.ListComp, ast.Name)) or call(amount, "read", 1)
        if vector:
            term = f"{scale} if {value} else 0" if types.get(statement.lineno) else f"{scale} * {value}"
            replacement = f"[{term} for {value} in {text}]"
        else:
            replacement = f"{scale} * ({text})"
        statement.value.args[1] = ast.parse(replacement, mode="eval").body
    body = ast.unparse(tree)
    text = f"def fn_temporary({scale}):\n" + "\n".join(f"    {line}" for line in body.splitlines())
    return versioned(text + "\nfn_temporary(1.0)")[0]


def mutation(parent, child, bank):
    old = ast.parse(parent).body
    new = ast.parse(child).body
    if len(old) != len(new):
        raise ValueError("Mutation must change one function or raw write")
    differences = [(a, b) for a, b in zip(old, new, strict=True) if ast.dump(a) != ast.dump(b)]
    if len(differences) != 1:
        raise ValueError("Mutation must change exactly one function or raw write")
    before, after = differences[0]
    if isinstance(before, ast.FunctionDef):
        if not isinstance(after, ast.FunctionDef) or before.name != after.name:
            raise ValueError("Keep the function name while editing its body")
    elif not all(isinstance(node, ast.Expr) and call(node.value, "write", 2) for node in (before, after)):
        raise ValueError("Mutation must change one function or raw write")
    source, renamed = versioned(child)
    compile_program(source, bank)
    return source, renamed


def statement_choices(*parents):
    choices = []
    for index, source in enumerate(parents):
        for statement in ast.parse(source).body:
            if isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Call):
                choices.append((index, ast.unparse(statement)))
    return choices


def crossover(left, right, choices):
    selections = statement_choices(left, right)
    if (not isinstance(choices, list) or len(choices) < 2
            or any(type(i) is not int or not 0 <= i < len(selections) for i in choices)
            or len(set(choices)) != len(choices) or {selections[i][0] for i in choices} != {0, 1}):
        raise ValueError("Crossover must take whole calls from both parents")
    definitions = function_definitions(left) | function_definitions(right)
    calls = list(dict.fromkeys(selections[i][1] for i in choices))
    names = dict.fromkeys(ast.parse(line).body[0].value.func.id for line in calls)
    return "\n\n".join([*(definitions[name]["source"] for name in names if name in definitions), *calls])


def parse_operation_reply(reply):
    reply = reply.strip()
    if reply.startswith("```"):
        reply = reply.partition("\n")[2].removesuffix("```").strip()
    response = json.loads(reply)
    if not isinstance(response, dict):
        raise ValueError("Expected an operation JSON object")
    return response


def read_operation(reply, operator, parents, bank):
    """Read the ordinary operation response and its optional annotation."""
    response = reply if isinstance(reply, dict) else parse_operation_reply(reply)
    renamed = {}
    if operator == "mutation":
        proposal = response.get("source")
        if not isinstance(proposal, str):
            index, replacement = response.get("index"), response.get("replacement")
            statements = ast.parse(parents[0]).body
            if not isinstance(replacement, str) or type(index) is not int or not 0 <= index < len(statements):
                raise ValueError("Mutation must provide one replacement statement")
            edits = ast.parse(dedent(replacement)).body
            if len(edits) != 1:
                raise ValueError("Mutation must provide one replacement statement")
            statements[index] = edits[0]
            proposal = ast.unparse(ast.Module(body=statements, type_ignores=[]))
        source, renamed = mutation(parents[0], dedent(proposal), bank)
    else:
        source = crossover(*parents, response.get("calls"))
        compile_program(source, bank)
    note = response.get("note")
    if not isinstance(note, dict):
        return source, None
    requested = note.get("function")
    if not isinstance(requested, str):
        return source, None
    name = renamed.get(requested, requested)
    definition = function_definitions(source).get(name)
    text, parameter = note.get("text"), note.get("parameter")
    if (not definition or not isinstance(text, str) or not text.strip()
            or (parameter is not None and parameter not in definition["parameters"])):
        return source, None
    hint = dict(function=name, text=" ".join(text.split())[:160])
    if parameter is not None:
        hint["parameter"] = parameter
    return source, hint
