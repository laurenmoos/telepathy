"""Views: what the writer is told about each program on its shortlist.

Each view is computed by code from one program and its results. `introspection.writer` in
config.yaml lists the views the writer sees, so a view can be switched off and tested against
a run without it. `introspection.trace` lists extra fields to record in the trace. The prompt
shows each view's description next to its name.
"""

import ast

from .functions import call_kinds, describe_footprint, footprint, function_definitions


def parameter_types(entry, bank, _context):
    source = entry["source"]
    try:
        calls = [node for node in ast.parse(source).body if isinstance(node, ast.Expr)]
        kinds = call_kinds(source, bank) if bank else {}
        definitions = function_definitions(source)
        return {node.value.func.id: dict(zip(definitions[node.value.func.id]["parameters"], kinds[node.lineno],
                                             strict=True))
                for node in calls if node.lineno in kinds}
    except ValueError:
        return {}


def footprints(entry, bank, _context):
    if not bank:
        return {}
    return {name: describe_footprint(footprint(definition["source"], bank))
            for name, definition in function_definitions(entry["source"]).items()}


def query_prediction(entry, _bank, _context):
    result = entry["result"]
    return dict(grid=result.get("state"), cell_accuracy=result.get("demonstration_accuracy"))


def function_tests(entry, _bank, context):
    library = context.get("library")
    if library is not None:
        # A run with a library reads what it knows about each function from the library.
        return {name: dict(learned_on=library.functions[name].learned_on, exact_on=list(library.functions[name].exact),
                           gains={str(demo): gain for demo, gain in library.functions[name].gains.items()})
                for name in function_definitions(entry["source"]) if name in library.functions}
    library = context["functions"]
    keys = ("learned_on", "exact_on", "helps", "hurts")
    return {name: {key: library[name][key] for key in keys if key in library[name]}
            for name in function_definitions(entry["source"]) if name in library}


def effects(entry, _bank, context):
    library = context.get("library")
    if library is not None:
        return {name: list(library.functions[name].labels) for name in function_definitions(entry["source"])
                if name in library.functions and library.functions[name].labels}
    library = context["functions"]
    return {name: library[name]["effects"] for name in function_definitions(entry["source"])
            if name in library and "effects" in library[name]}


VIEWS = {
    "fitness": ("Target log-probability gain in nats, minus the cost of the program's instructions.",
                lambda entry, _bank, _context: entry.get("fitness")),
    "visible_results": ("The program's predicted grid, exactness, and cell accuracy on each visible demo.",
                        lambda entry, _bank, context: context["visible_results"].get(entry["source"], [])),
    "parameter_types": ("What each call passes per parameter: a condition (True or False per cell, saying "
                        "which cells the function may write), a number, per-cell amounts, or a flag.",
                        parameter_types),
    "footprints": ("Where each function may write, as layer and cell. An edited body must stay inside it.",
                   footprints),
    "query_prediction": ("The program's grid and cell accuracy on the current query.", query_prediction),
    "function_tests": ("For each function: the demo it was learned on, the demos it solves exactly, and the "
                       "other demos where it gets more or fewer cells right than the unsteered model.",
                       function_tests),
    "effects": ("For each function, what it was seen to do across the visible demos, as claims: "
                "(row, col, input color) → written color, where * means any value, and how many cells "
                "support the claim.", effects),
}


# Extra fields a run may record on each program in the trace. Nothing reads them during the
# search, so they are off unless introspection.trace lists them.
TRACE_VIEWS = {
    "activation_coverage": "How many activation values each program changed, per layer.",
}


def traced(cfg, name):
    return name in cfg.get("introspection", {}).get("trace", ())


def check_trace(names):
    unknown = [name for name in names if name not in TRACE_VIEWS]
    if unknown:
        raise ValueError(f"Unknown trace view: {', '.join(unknown)}. Known trace views: {', '.join(TRACE_VIEWS)}")


def check_views(names):
    unknown = [name for name in names if name not in VIEWS]
    if unknown:
        raise ValueError(f"Unknown introspection view: {', '.join(unknown)}. Known views: {', '.join(VIEWS)}")


def shortlist_views(names, entries, bank, context):
    """The listed views for each shortlisted program, and what each view means."""
    check_views(names)
    rows = [dict(id=key, **{name: VIEWS[name][1](entry, bank, context) for name in names})
            for key, entry in entries.items()]
    return rows, {name: VIEWS[name][0] for name in names}
