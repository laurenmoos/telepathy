"""Breed generalization programs with cached functions and optional writer notes."""

import ast
from itertools import product
import json

from .functions import crossover, function_definitions, mutation, parse_operation_reply, read_operation, statement_choices
from ...programs.vector import call, compile_program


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


def read_selected_operation(reply, operation, shortlist, bank):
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
            if (not isinstance(item, list) or len(item) != 2 or not isinstance(item[0], str)
                    or item[0] not in indices or type(item[1]) is not int
                    or not 0 <= item[1] < len(indices[item[0]])):
                raise ValueError("Use existing call numbers from the selected parents")
            choices.append(indices[item[0]][item[1]])
        response["calls"] = choices
    source, note = read_operation(response, operation, sources, bank)
    return selected, source, note


def writer_candidate(operation, shortlist, function_cache, writer, cfg, migration_feedback):
    functions = function_cache.read_functions()
    notes = {name: functions[name]["notes"] for entry in shortlist.values()
             for name in function_definitions(entry["source"]) if name in functions and functions[name].get("notes")}
    choices = []
    parents = []
    for key, parent in shortlist.items():
        source = parent["source"]
        if operation == "mutation":
            nodes = [ast.unparse(node) for node in ast.parse(source).body]
        else:
            nodes = [line for _, line in statement_choices(source)]
        choices.append(f"{key}:\n" + "\n".join(f"{i}: {line}" for i, line in enumerate(nodes)))
        result = parent["result"]
        item = dict(id=key, fitness=parent.get("fitness"), visible_results=migration_feedback.get(source, []),
                    current_query_prediction=result.get("state"),
                    current_query_cell_accuracy=result.get("demonstration_accuracy"))
        if operation == "crossover":
            item["source"] = source
        parents.append(item)
    context = {
        "shortlist": parents,
        "existing_notes": notes,
        "visible_examples_and_query": json.loads(cfg.get("function_statement", "{}")),
    }
    prompt = cfg["prompts"][f"function_{operation}"].format(
        context=json.dumps(context, ensure_ascii=False), choices="\n\n".join(choices),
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
            reply = writer_candidate(operation, eligible, function_cache, writer, cfg, migration_feedback)
            details = {"writer": True, "shortlist": list(eligible)}
            try:
                selected, source, note = read_selected_operation(reply, operation, eligible, bank)
            except (ValueError, TypeError, SyntaxError, RecursionError) as error:
                yield operation, [], None, details | {"error": str(error)}
            else:
                if note:
                    details["function_note"] = note
                yield operation, selected, source, details
                if source not in seen:
                    seen.add(source)
                    limit -= 1
        if not group or not limit:
            continue
        sources = [parent["source"] for parent in group]
        iterator = (mutate_writes(sources[0], bank, rng) if operation == "mutation"
                    else cross_calls(*sources, bank, rng))
        for source in iterator:
            if not limit:
                break
            if source in seen:
                continue
            seen.add(source)
            yield operation, inputs[operation], source, {}
            limit -= 1
