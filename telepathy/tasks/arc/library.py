"""Functions kept from earlier runs, linked into a program by name.

A stored function holds only its own `def`. It calls other library functions by name.
`Library.link` adds the bodies of every function a source calls, so the compiler and the
caches see one self-contained string. The writer model sees `Library.describe` lines only.
"""

import ast
from dataclasses import dataclass, field

import numpy as np

from ...programs.vector import compile_program, kind
from .functions import promote_function, version


def direction_to_json(value):
    """A bank entry (layer, unit, mean, norm, *sites) as JSON: the unit vector becomes a list."""
    return [item.tolist() if isinstance(item, np.ndarray) else list(item) if isinstance(item, tuple) else item
            for item in value]


def direction_from_json(value):
    """The inverse of direction_to_json: the unit vector is float32 again and each site a tuple."""
    items = list(value)
    if len(items) > 1 and isinstance(items[1], list):
        items[1] = np.asarray(items[1], dtype=np.float32)
    return tuple(tuple(item) if index > 3 and isinstance(item, list) else item for index, item in enumerate(items))


@dataclass
class Function:
    name: str
    definition: str
    parameters: list
    calls: list
    learned_on: int
    labels: list = field(default_factory=list)
    gains: dict = field(default_factory=dict)
    exact: list = field(default_factory=list)
    directions: dict = field(default_factory=dict)
    direction_labels: dict = field(default_factory=dict)

    def to_json(self):
        return dict(
            name=self.name, definition=self.definition, parameters=[list(p) for p in self.parameters],
            calls=list(self.calls), learned_on=self.learned_on, labels=list(self.labels),
            gains={str(demo): gain for demo, gain in self.gains.items()}, exact=list(self.exact),
            directions={key: direction_to_json(value) for key, value in self.directions.items()},
            direction_labels=dict(self.direction_labels))

    @classmethod
    def from_json(cls, data):
        return cls(
            name=data["name"], definition=data["definition"], parameters=[tuple(p) for p in data["parameters"]],
            calls=list(data["calls"]), learned_on=data["learned_on"], labels=list(data["labels"]),
            gains={int(demo): gain for demo, gain in data["gains"].items()}, exact=list(data["exact"]),
            directions={key: direction_from_json(value) for key, value in data["directions"].items()},
            direction_labels=dict(data["direction_labels"]))


def called_names(tree):
    return [node.func.id for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id.startswith("fn_")]


class Library:
    def __init__(self, functions=None):
        self.functions = dict(functions or {})

    def add(self, function):
        self.functions[function.name] = function

    def link(self, source):
        tree = ast.parse(source)
        tree.body = [node for node in tree.body
                     if not (isinstance(node, ast.FunctionDef) and node.name in self.functions)]
        own = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
        ordered = {}

        def visit(name):
            if name in ordered or name in own:
                return
            if name not in self.functions:
                raise ValueError(f"unknown function {name}")
            for callee in self.functions[name].calls:
                visit(callee)
            ordered[name] = self.functions[name].definition

        for name in called_names(tree):
            visit(name)
        parts = [*ordered.values(), ast.unparse(tree)] if tree.body else list(ordered.values())
        return "\n\n".join(parts)

    def describe(self, name):
        function = self.functions[name]
        signature = ", ".join(f"{parameter}: {parameter_kind}" for parameter, parameter_kind in function.parameters)
        parts = [f"{name}({signature})"]
        if function.labels:
            parts.append("; ".join(function.labels))
        gains = [f"demo {demo} {gain:+.1f}" for demo, gain in sorted(function.gains.items())]
        if gains:
            parts.append("gain in nats: " + ", ".join(gains))
        if function.exact:
            parts.append("exact on demo " + ", ".join(map(str, sorted(function.exact))))
        return " · ".join(parts)

    def bank(self, base):
        merged = dict(base)
        for function in self.functions.values():
            merged.update(function.directions)
        return merged

    def merged(self, other):
        result = Library(self.functions)
        for name, function in other.functions.items():
            if name not in result.functions:
                result.add(function)
                continue
            mine = result.functions[name]
            labels = list(dict.fromkeys([*mine.labels, *function.labels]))[:4]
            result.functions[name] = Function(
                name, mine.definition, mine.parameters, mine.calls, min(mine.learned_on, function.learned_on),
                labels, function.gains | mine.gains, sorted({*mine.exact, *function.exact}),
                function.directions | mine.directions, function.direction_labels | mine.direction_labels)
        return result

    def to_json(self):
        return dict(functions={name: function.to_json() for name, function in self.functions.items()})

    @classmethod
    def from_json(cls, data):
        return cls({name: Function.from_json(item) for name, item in data["functions"].items()})


def promote(source, library, bank, *, learned_on):
    """Turn a linked survivor into a Function that holds only its own `def`."""
    linked = promote_function(library.link(source), bank)
    tree = ast.parse(linked)
    final = tree.body[-1].value.func.id
    definition = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == final)
    calls = []
    compile_program(linked, bank, calls)
    arguments = next(arguments for _, name, arguments in calls if name == final)
    names = [argument.arg for argument in definition.args.args]
    # Every direction the body reads or writes, so the function compiles wherever the library goes.
    used = {node.args[0].value for node in ast.walk(definition)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("read", "write")
              and node.args and isinstance(node.args[0], ast.Constant)}
    needed = {name: tuple(bank[name]) for name in sorted(used) if name in bank}
    return Function(
        name=version(definition), definition=ast.unparse(definition),
        parameters=list(zip(names, map(kind, arguments), strict=True)),
        calls=list(dict.fromkeys(name for name in called_names(definition) if name in library.functions)),
        learned_on=learned_on, directions=needed)
