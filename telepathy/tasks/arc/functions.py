"""Name, restrict and edit callable functions without changing their identity in crossover.

A function holds writes and takes parameters of any type: a condition (True/False per token),
a number, a per-token amount, or a flag. The type of a parameter is read from what a call
passes for it. A promoted function starts with a condition that says where its writes may land
and a number that scales them. The program that calls it decides both, so two functions can
share a program by taking conditions that never hold on the same token.
"""

import ast
from copy import deepcopy
import hashlib
import json
from textwrap import dedent, indent

from ...programs.vector import call, compile_program, kind


EVERYWHERE = "everywhere"
INTERFACE = {"read", "write", "zip", "in_reply", "reply_position", "input_color", EVERYWHERE}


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


def footprint(definition, bank):
    """Where a function's writes can land: a set of (layer, cell) spots.

    The cell is the (row, col) a cell-bound direction is tied to, or None for a direction that
    any cell's condition can reach. A function's footprint is its contract: a later edit of
    its body must write only inside it, so callers can rely on what the function touches.
    """
    node = ast.parse(definition).body[0] if isinstance(definition, str) else definition
    spots = set()
    for item in ast.walk(node):
        if call(item, "write", 2) and isinstance(item.args[0], ast.Constant) and item.args[0].value in bank:
            entry = bank[item.args[0].value]
            spots.add((entry[0], tuple(entry[4]) if len(entry) > 4 else None))
    return spots


def outside(spots, contract):
    """The spots that the contract footprint does not cover. (layer, None) covers every cell at that layer."""
    return {(layer, cell) for layer, cell in spots
            if (layer, cell) not in contract and (layer, None) not in contract}


def describe_footprint(spots):
    """Readable spots, with 1-based rows and columns like the direction names."""
    return [f"layer {layer}, any cell" if cell is None else f"layer {layer}, cell ({cell[0] + 1}, {cell[1] + 1})"
            for layer, cell in sorted(spots, key=lambda spot: (spot[0], spot[1] or (-1, -1)))]


def fresh(taken, stem):
    """Choose a name that the program does not already use."""
    name, suffix = stem, 0
    while name in taken:
        suffix += 1
        name = f"{stem}{suffix}"
    taken.add(name)
    return name


def restricted(amount, where, here, value, *, boolean=False, strength=None):
    """Rewrite a write amount so it is zero wherever the condition `where` is False.

    `here` and `value` are loop-variable names that the program does not use. With `strength`,
    the name of a number, the amount is also scaled by it.
    """
    def gate(value):
        if strength is not None:
            return (f"{strength} if {value} and {here} else 0" if boolean
                    else f"{strength} * {value} if {here} else 0")
        return f"{value} and {here}" if boolean else f"{value} if {here} else 0"

    text = ast.unparse(amount)
    if isinstance(amount, ast.ListComp) and len(amount.generators) == 1 and not amount.generators[0].ifs:
        generator = amount.generators[0]
        if call(generator.iter, "zip") and isinstance(generator.target, ast.Tuple):
            sources, targets = generator.iter.args, generator.target.elts
        else:
            sources, targets = [generator.iter], [generator.target]
        if len(sources) == len(targets) < 8:
            names = ", ".join([*map(ast.unparse, targets), here])
            inputs = ", ".join([*map(ast.unparse, sources), where])
            replacement = f"[{gate('(' + ast.unparse(amount.elt) + ')')} for {names} in zip({inputs})]"
            return ast.parse(replacement, mode="eval").body
    if isinstance(amount, (ast.ListComp, ast.Name)) or call(amount, "read", 1):
        replacement = f"[{gate(value)} for {value}, {here} in zip({text}, {where})]"
    else:
        replacement = f"[{gate('(' + text + ')')} for {here} in {where}]"
    return ast.parse(replacement, mode="eval").body


def identifiers(tree):
    return {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)} | set(INTERFACE)


def promote_function(source, bank=None):
    """Keep the learned writes; expose where they apply (a condition) and how strongly (a number).

    Functions that the source already defines stay as they are. A top-level call to one of them
    gets the new condition added to its condition argument and its number argument scaled.
    """
    tree = ast.parse(source)
    definitions = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    tree.body = [node for node in tree.body if not isinstance(node, ast.FunctionDef)]
    booleans = {op.line: op.amount.boolean for op in compile_program(source, bank)} if bank else {}
    kinds = call_kinds(source, bank) if bank else {}
    taken = identifiers(tree)
    where, strength, here, value = (fresh(taken, stem) for stem in ("where", "strength", "here", "amount"))
    for statement in tree.body:
        if not isinstance(statement, ast.Expr) or not isinstance(statement.value, ast.Call):
            continue
        invocation = statement.value
        if call(invocation, "write", 2):
            invocation.args[1] = restricted(invocation.args[1], where, here, value, strength=strength,
                                            boolean=booleans.get(statement.lineno, False))
        elif isinstance(invocation.func, ast.Name) and statement.lineno in kinds:
            argument_kinds = kinds[statement.lineno]
            if "condition" in argument_kinds:
                position = condition_position(argument_kinds)
                invocation.args[position] = ast.parse(
                    conjoin(ast.unparse(invocation.args[position]), where), mode="eval").body
            if "number" in argument_kinds:
                position = argument_kinds.index("number")
                invocation.args[position] = ast.parse(
                    f"{strength} * ({ast.unparse(invocation.args[position])})", mode="eval").body
    text = (f"{chr(10).join(map(ast.unparse, definitions))}\n"
            f"def fn_temporary({where}, {strength}):\n{indent(ast.unparse(tree), '    ')}\n"
            f"fn_temporary({EVERYWHERE}, 1.0)")
    return versioned(text.strip())[0]


def conjoin(left, right):
    if EVERYWHERE in (left, right):
        return right if left == EVERYWHERE else left
    if left == right:
        return left
    first, second = (ast.parse(side, mode="eval").body for side in (left, right))
    if all(isinstance(side, ast.ListComp) and len(side.generators) == 1 for side in (first, second)):
        loop = ast.unparse(first.generators[0])
        if loop == ast.unparse(second.generators[0]):
            # Both conditions test the same per-token value, so one loop can test both.
            return f"[({ast.unparse(first.elt)}) and ({ast.unparse(second.elt)}){loop}]"
    return f"[first and second for first, second in zip({left}, {right})]"


def call_kinds(source, bank):
    """For each top-level function call, by line: the type of every argument it passes."""
    calls = []
    compile_program(source, bank, calls)
    return {line: [kind(argument) for argument in arguments] for line, _, arguments in calls}


def condition_position(kinds):
    """The first parameter of a call that takes a per-token condition."""
    if "condition" not in kinds:
        raise ValueError("This function has no condition parameter")
    return kinds.index("condition")


def restrict(statement, condition, *, position=0, replace=False):
    """Limit one function call or raw write to the tokens where `condition` holds.

    `position` is the call argument that holds a condition. A call keeps the condition it
    already has and adds the new one, unless `replace` is set.
    """
    tree = ast.parse(statement)
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.Expr) or not isinstance(tree.body[0].value, ast.Call):
        raise ValueError("Only a function call or a raw write can take a condition")
    invocation = tree.body[0].value
    if call(invocation, "write", 2):
        if condition != EVERYWHERE:
            taken = identifiers(tree) | identifiers(ast.parse(condition))
            here, value = fresh(taken, "here"), fresh(taken, "amount")
            invocation.args[1] = restricted(invocation.args[1], condition, here, value)
    elif isinstance(invocation.func, ast.Name) and position < len(invocation.args) and not invocation.keywords:
        current = ast.unparse(invocation.args[position])
        chosen = condition if replace else conjoin(current, condition)
        invocation.args[position] = ast.parse(chosen, mode="eval").body
    else:
        raise ValueError("This call has no argument at that position")
    return ast.unparse(tree)


def color_conditions(colors):
    """One condition per input color and its opposite, so a pair of entries splits every cell."""
    conditions = []
    for color in colors:
        same = f"[color == {color} for color in input_color]"
        other = f"[color != {color} for color in input_color]"
        conditions.append(dict(text=same, complement=other, label=f"the input cell has color {color}"))
        conditions.append(dict(text=other, complement=same, label=f"the input cell does not have color {color}"))
    return conditions


def read_conditions(features):
    """Conditions that depend on the model's own activations during the pass."""
    conditions = []
    for feature in features:
        high = f"[value > 0 for value in read({feature!r})]"
        low = f"[value <= 0 for value in read({feature!r})]"
        conditions.append(dict(text=high, complement=low, label=f"{feature} reads above its typical value"))
        conditions.append(dict(text=low, complement=high, label=f"{feature} reads at or below its typical value"))
    return conditions


def input_colors(statement):
    """The colors that appear in the input grids of a puzzle statement."""
    try:
        puzzle = json.loads(statement)
    except (TypeError, ValueError):
        return []
    colors = set()
    if isinstance(puzzle, dict):
        for split in ("train", "test"):
            for pair in puzzle.get(split) or ():
                for row in pair.get("input") or ():
                    colors.update(cell for cell in row if type(cell) is int)
    return sorted(colors)


def conditions_for(statement, bank=None, rng=None, read_gates=2):
    """List the conditions a breeding round may hand to a function call."""
    conditions = color_conditions(input_colors(statement))
    if bank and rng is not None and read_gates:
        earliest = min(direction[0] for direction in bank.values())
        features = [name for name, direction in bank.items() if direction[0] == earliest]
        conditions += read_conditions(rng.sample(features, min(read_gates, len(features))))
    return conditions


def mutation(parent, child, bank):
    old = ast.parse(parent).body
    new = ast.parse(child).body
    if len(old) != len(new):
        raise ValueError("Mutation must change one function, call argument or raw write")
    differences = [(a, b) for a, b in zip(old, new, strict=True) if ast.dump(a) != ast.dump(b)]
    if len(differences) != 1:
        raise ValueError("Mutation must change exactly one function, call argument or raw write")
    before, after = differences[0]
    if isinstance(before, ast.FunctionDef):
        if not isinstance(after, ast.FunctionDef) or before.name != after.name:
            raise ValueError("Keep the function name while editing its body")
        if bank:
            extra = outside(footprint(after, bank), footprint(before, bank))
            if extra:
                raise ValueError("The edited body writes outside the function's footprint: "
                                 + "; ".join(describe_footprint(extra)))
    elif not all(isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
                 and isinstance(node.value.func, ast.Name) for node in (before, after)):
        raise ValueError("Mutation must change one function, call argument or raw write")
    elif before.value.func.id != after.value.func.id:
        raise ValueError("Keep the called function while changing its arguments")
    source, renamed = versioned(child)
    compile_program(source, bank)
    return source, renamed


def call_statements(source):
    return [statement for statement in ast.parse(source).body
            if isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Call)]


def statement_choices(*parents):
    return [(index, ast.unparse(statement)) for index, source in enumerate(parents)
            for statement in call_statements(source)]


def conditioned(source, statement, condition, bank, *, replace=False):
    """Apply a condition to one call or raw write of `source`, at its condition parameter."""
    text = ast.unparse(statement)
    if call(statement.value, "write", 2) or bank is None:
        return restrict(text, condition, replace=replace)
    position = condition_position(call_kinds(source, bank)[statement.lineno])
    return restrict(text, condition, position=position, replace=replace)


def crossover(left, right, choices, conditions=None, bank=None):
    """Take whole calls from both parents. `conditions` maps a chosen call to where it may write.

    With `bank`, the condition goes to the call's condition parameter, wherever that is in the
    function's signature. Without it, the first argument is assumed.
    """
    selections = statement_choices(left, right)
    if (not isinstance(choices, list) or len(choices) < 2
            or any(type(i) is not int or not 0 <= i < len(selections) for i in choices)
            or len(set(choices)) != len(choices) or {selections[i][0] for i in choices} != {0, 1}):
        raise ValueError("Crossover must take whole calls from both parents")
    definitions = function_definitions(left) | function_definitions(right)
    conditions = conditions or {}
    nodes = [(source, statement) for source in (left, right) for statement in call_statements(source)]
    calls = list(dict.fromkeys(
        conditioned(*nodes[i], conditions[i], bank) if i in conditions else selections[i][1] for i in choices))
    names = dict.fromkeys(ast.parse(line).body[0].value.func.id for line in calls)
    # A chosen function may call other functions of its parent: keep their definitions too.
    pending = [name for name in names if name in definitions]
    while pending:
        body = ast.parse(definitions[pending.pop()]["source"])
        for node in ast.walk(body):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in definitions
                    and node.func.id not in names):
                names[node.func.id] = None
                pending.append(node.func.id)
    return "\n\n".join([*(definitions[name]["source"] for name in names if name in definitions), *calls])


def parse_operation_reply(reply):
    reply = reply.strip()
    if reply.startswith("```"):
        reply = reply.partition("\n")[2].removesuffix("```").strip()
    response = json.loads(reply)
    if not isinstance(response, dict):
        raise ValueError("Expected an operation JSON object")
    return response


def numbered_condition(conditions, number):
    if type(number) is not int or not 0 <= number < len(conditions):
        raise ValueError("Use a condition number from the list")
    return conditions[number]["text"]


def read_operation(reply, operator, parents, bank, conditions=()):
    """Read the ordinary operation response into a child program."""
    response = reply if isinstance(reply, dict) else parse_operation_reply(reply)
    if operator == "mutation":
        proposal = response.get("source")
        if not isinstance(proposal, str):
            index, replacement = response.get("index"), response.get("replacement")
            statements = ast.parse(parents[0]).body
            if type(index) is not int or not 0 <= index < len(statements):
                raise ValueError("Mutation must name one statement of the parent")
            if not isinstance(replacement, str) and "condition" in response:
                # The writer picked a numbered condition; the code writes the syntax.
                target = statements[index]
                if not isinstance(target, ast.Expr) or not isinstance(target.value, ast.Call):
                    raise ValueError("A condition goes on a function call or a raw write")
                replacement = conditioned(parents[0], target, numbered_condition(conditions, response["condition"]),
                                          bank, replace=True)
            if not isinstance(replacement, str):
                raise ValueError("Mutation must provide one replacement statement or a condition number")
            edits = ast.parse(dedent(replacement)).body
            if len(edits) != 1:
                raise ValueError("Mutation must provide one replacement statement")
            statements[index] = edits[0]
            proposal = ast.unparse(ast.Module(body=statements, type_ignores=[]))
        source, _ = mutation(parents[0], dedent(proposal), bank)
    else:
        calls = response.get("calls")
        chosen, assigned = [], {}
        for item in calls if isinstance(calls, list) else ():
            if isinstance(item, list) and len(item) == 2:
                assigned[item[0]] = numbered_condition(conditions, item[1])
                item = item[0]
            chosen.append(item)
        source = crossover(*parents, chosen if isinstance(calls, list) else calls, assigned, bank)
        compile_program(source, bank)
    return source
