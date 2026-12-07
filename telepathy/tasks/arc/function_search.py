"""Breed generalization programs with cached functions.

Two functions share a program by taking conditions that never hold on the same token, so each
address (a layer and a token) is written by at most one of them.
"""

import ast
from itertools import product, zip_longest
import json

from .functions import (
    EVERYWHERE, call_kinds, conditions_for, crossover, function_definitions, input_colors, mutation,
    parse_operation_reply, read_operation, restrict, statement_choices,
)
from .introspection import shortlist_views
from ...programs.vector import call, compile_program, overlapping_writes

# The views the writer sees when the config does not list them.
DEFAULT_WRITER_VIEWS = ("fitness", "visible_results", "parameter_types", "footprints", "query_prediction")


def mutate_writes(source, bank, rng):
    """Edit one write within one function, or one raw top-level write."""
    tree = ast.parse(source)
    writes = [node for statement in tree.body for node in
              (statement.body if isinstance(statement, ast.FunctionDef) else [statement])
              if isinstance(node, ast.Expr) and call(node.value, "write", 2)]
    alternatives = []
    for node in writes:
        feature, amount = node.value.args
        original = ast.unparse(amount)
        alternatives.extend((node, 1, f"{scale} * ({original})") for scale in (0.5, 1.5, -1.0))
        alternatives.extend((node, 1, f"[{scale} * value for value in {original}]") for scale in (0.5, 1.5, -1.0))
        replacements = [name for name, direction in bank.items()
                        if name != feature.value and direction[4:] == bank[feature.value][4:]]
        if replacements:
            alternatives.append((node, 0, repr(rng.choice(replacements))))
    rng.shuffle(alternatives)
    for node, index, replacement in alternatives:
        args = node.value.args
        old = args[index]
        args[index] = ast.parse(replacement, mode="eval").body
        candidate = ast.unparse(tree)
        args[index] = old
        try:
            yield mutation(source, candidate, bank)[0]
        except ValueError:
            continue


def call_arguments(source, bank, wanted):
    """Every (statement index, argument position) where a call passes an argument of one type."""
    statements = ast.parse(source).body
    kinds = call_kinds(source, bank)
    return statements, [(index, position) for index, node in enumerate(statements)
                        for position, found in enumerate(kinds.get(node.lineno, ()))
                        if isinstance(node, ast.Expr) and found == wanted]


def replace_statement(source, statements, index, replacement, bank):
    edited = [*statements[:index], *ast.parse(replacement).body, *statements[index + 1:]]
    return mutation(source, ast.unparse(ast.Module(body=edited, type_ignores=[])), bank)[0]


def mutate_conditions(source, bank, rng, conditions):
    """Give one condition argument of one call a different condition. The function is unchanged."""
    statements, sites = call_arguments(source, bank, "condition")
    options = [(index, position, text) for index, position in sites
               for text in [EVERYWHERE, *(condition["text"] for condition in conditions)]]
    rng.shuffle(options)
    for index, position, text in options:
        try:
            replacement = restrict(ast.unparse(statements[index]), text, position=position, replace=True)
            yield replace_statement(source, statements, index, replacement, bank)
        except ValueError:
            continue


def mutate_numbers(source, bank, rng):
    """Scale one number argument of one call. The function is unchanged."""
    statements, sites = call_arguments(source, bank, "number")
    options = [(index, position, scale) for index, position in sites for scale in (0.5, 1.5, -1.0)]
    rng.shuffle(options)
    for index, position, scale in options:
        node = ast.parse(ast.unparse(statements[index])).body[0]
        argument = node.value.args[position]
        try:
            value = ast.literal_eval(argument)
            scaled = repr(scale * value)
        except ValueError:
            scaled = f"{scale} * ({ast.unparse(argument)})"
        node.value.args[position] = ast.parse(scaled, mode="eval").body
        try:
            yield replace_statement(source, statements, index, ast.unparse(node), bank)
        except ValueError:
            continue


def cross_conditions(left, right, bank, rng, conditions):
    """Give one call from each parent complementary conditions, so their writes cannot overlap."""
    choices = statement_choices(left, right)
    groups = [[i for i, (parent, _) in enumerate(choices) if parent == side] for side in (0, 1)]
    options = list(product(*groups, conditions))
    rng.shuffle(options)
    for a, b, condition in options:
        try:
            source = crossover(left, right, [a, b], {a: condition["text"], b: condition["complement"]}, bank)
            compile_program(source, bank)
        except ValueError:
            continue
        if source not in (left, right):
            yield source


def interleave(*iterators):
    """Take candidates from each operator in turn until all are used up."""
    missing = object()
    for group in zip_longest(*iterators, fillvalue=missing):
        yield from (item for item in group if item is not missing)


def cross_calls(left, right, bank, rng):
    choices = statement_choices(left, right)
    groups = [[i for i, (parent, _) in enumerate(choices) if parent == side] for side in (0, 1)]
    combinations = list(product(*groups))
    rng.shuffle(combinations)
    for a, b in combinations:
        for selection in ([a, b], [b, a], [*groups[0], b], [a, *groups[1]]):
            try:
                source = crossover(left, right, selection)
                compile_program(source, bank)
            except ValueError:
                continue
            if source not in (left, right):
                yield source


def read_selected_operation(reply, operation, shortlist, bank, conditions=()):
    response = parse_operation_reply(reply)
    selected = [response.get("parent")] if operation == "mutation" else response.get("parents")
    count = 1 if operation == "mutation" else 2
    if (not isinstance(selected, list) or len(selected) != count
            or any(not isinstance(key, str) or key not in shortlist for key in selected)
            or len(set(selected)) != count):
        raise ValueError(f"Select {count} distinct parent programs from the shortlist")
    sources = [shortlist[key]["source"] for key in selected]
    if operation == "crossover":
        calls = response.get("calls")
        if not isinstance(calls, list):
            raise ValueError("List the existing calls to combine")
        indices = {}
        for index, (parent, _) in enumerate(statement_choices(*sources)):
            key = selected[parent]
            indices.setdefault(key, []).append(index)
        choices = []
        for item in calls:
            if (not isinstance(item, list) or len(item) not in (2, 3) or not isinstance(item[0], str)
                    or item[0] not in indices or type(item[1]) is not int
                    or not 0 <= item[1] < len(indices[item[0]])):
                raise ValueError("Use existing call numbers from the selected parents")
            index = indices[item[0]][item[1]]
            # An optional third entry is a condition number for that call.
            choices.append([index, item[2]] if len(item) == 3 and item[2] is not None else index)
        response["calls"] = choices
    return selected, read_operation(response, operation, sources, bank, conditions)


def without_definitions(source):
    """The source with every `def` removed: only top-level calls and writes stay."""
    tree = ast.parse(source)
    tree.body = [node for node in tree.body if not isinstance(node, ast.FunctionDef)]
    return ast.unparse(tree)


def function_lines(sources, library, bank=None):
    """One line per function the sources call at top level, with no body.

    A library function gets its `Library.describe` line. Any other function gets its name,
    its parameters with kinds, and "not in library".
    """
    lines = {}
    for source in sources:
        definitions = function_definitions(source)
        try:
            kinds = call_kinds(source, bank) if bank else {}
        except ValueError:
            kinds = {}
        for node in ast.parse(source).body:
            if not (isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
                    and isinstance(node.value.func, ast.Name)):
                continue
            name = node.value.func.id
            if name in lines:
                continue
            if name in library.functions:
                lines[name] = library.describe(name)
            elif name in definitions:
                parameters = definitions[name]["parameters"]
                found = kinds.get(node.lineno)
                signature = ", ".join(f"{parameter}: {found[i]}" if found and i < len(found) else parameter
                                      for i, parameter in enumerate(parameters))
                lines[name] = f"{name}({signature}) · not in library"
    return list(lines.values())


def writer_candidate(operation, shortlist, function_cache, writer, cfg, migration_feedback, conditions=(), bank=None,
                     library=None):
    """Ask the writer for one operation over the shortlist.

    With `library`, the writer sees no function bodies: each parent is shown without its
    `def`s, and each function it calls is shown as one line from `function_lines`.
    """
    def shown(source):
        return source if library is None else without_definitions(source)

    choices = []
    for key, parent in shortlist.items():
        source = shown(parent["source"])
        if operation == "mutation":
            nodes = [ast.unparse(node) for node in ast.parse(source).body]
        else:
            nodes = [line for _, line in statement_choices(source)]
        choices.append(f"{key}:\n" + "\n".join(f"{i}: {line}" for i, line in enumerate(nodes)))
    names = cfg.get("introspection", {}).get("writer", DEFAULT_WRITER_VIEWS)
    if library is None:
        functions = function_cache.read_functions() if {"function_tests", "effects"} & set(names) else {}
    else:
        functions = {}
    parents, views = shortlist_views(names, shortlist, bank,
                                     dict(visible_results=migration_feedback, functions=functions, library=library))
    if operation == "crossover":
        for item in parents:
            item["source"] = shown(shortlist[item["id"]]["source"])
    context = {
        "views": views,
        "shortlist": parents,
        "visible_examples_and_query": json.loads(cfg.get("function_statement", "{}")),
    }
    if library is not None:
        context["functions"] = function_lines([parent["source"] for parent in shortlist.values()], library, bank)
    numbered = "\n".join(f"{i}: {condition['label']}  {condition['text']}"
                         for i, condition in enumerate(conditions))
    prompt = cfg["prompts"][f"function_{operation}"].format(
        context=json.dumps(context, ensure_ascii=False), choices="\n\n".join(choices),
        conditions=numbered or "(none)",
    )
    return writer.generate([{"role": "user", "content": prompt}], max_tokens=cfg["program_tokens"],
                           temperature=cfg["temperature"], think=False)


def breed_functions(starter, partner, records, existing, bank, writer, cfg, rng, *, function_cache, shortlist, migration_feedback):
    """Use deterministic edits plus at most one writer response on selected rounds."""
    eligible = {key: records[key] for key in shortlist}
    inputs = {"mutation": [starter], "crossover": [starter, partner] if partner is not None else []}
    parents = {op: [records[key] for key in keys] for op, keys in inputs.items()}
    interval = cfg["function_writer_interval"]
    number = cfg["function_generation"]
    statement = cfg.get("function_statement", "{}")
    conditions = conditions_for(statement, bank, rng)
    colors = [-1, *input_colors(statement)]
    write_once = cfg.get("ban_overlapping_writes", False)

    def overlap(source):
        """With write-once on, drop a child before it spends a forward pass."""
        return write_once and overlapping_writes(compile_program(source, bank), bank, colors) is not None

    writer_operation = None
    if (number - 1) % interval == 0:
        preferred = "mutation" if ((number - 1) // interval) % 2 == 0 else "crossover"
        for op in (preferred, "mutation" if preferred == "crossover" else "crossover"):
            if cfg[op + "s"] and len(eligible) >= (1 if op == "mutation" else 2):
                writer_operation = op
                break
    seen = set(existing)
    for operation, group in parents.items():
        limit = cfg[operation + "s"]
        if not limit:
            continue
        if operation == writer_operation:
            reply = writer_candidate(operation, eligible, function_cache, writer, cfg, migration_feedback, conditions,
                                     bank)
            details = {"writer": True, "shortlist": list(eligible)}
            try:
                selected, source = read_selected_operation(reply, operation, eligible, bank, conditions)
                if overlap(source):
                    raise ValueError("Two calls write the same cells. Give them conditions that cannot both hold.")
            except (ValueError, TypeError, SyntaxError, RecursionError) as error:
                yield operation, [], None, details | {"error": str(error)}
            else:
                yield operation, selected, source, details
                if source not in seen:
                    seen.add(source)
                    limit -= 1
        if not group or not limit:
            continue
        sources = [parent["source"] for parent in group]
        iterator = (interleave(mutate_conditions(sources[0], bank, rng, conditions),
                               mutate_numbers(sources[0], bank, rng),
                               mutate_writes(sources[0], bank, rng))
                    if operation == "mutation"
                    else interleave(cross_conditions(*sources, bank, rng, conditions),
                                    cross_calls(*sources, bank, rng)))
        for source in iterator:
            if not limit:
                break
            if source in seen or overlap(source):
                continue
            seen.add(source)
            yield operation, inputs[operation], source, {}
            limit -= 1
