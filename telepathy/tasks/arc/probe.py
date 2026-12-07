"""Probe: try instructions and library functions without the target, and label each by what it changed."""
import ast
import re

from telepathy.programs.vector import compile_program, overlapping_writes
from telepathy.search.loop import Child
from telepathy.tasks.arc import regret
from telepathy.tasks.arc.bound_instructions import COLOR_DIRECTION, initial_cell_programs

SINGLE_WRITE = re.compile(r"write\('([^']+)', ([^,\[\]]+)\)$")
COLOR_WRITE = re.compile(r"write\('([^']+)', \[(\S+) if color == \d else 0 for color in input_color\]\)$")


def write_line(name, strength):
    """The write that probe tries for an instruction. A color direction only acts on its input color."""
    match = COLOR_DIRECTION.match(name)
    if match:
        return f"write({name!r}, [{strength} if color == {int(match[2])} else 0 for color in input_color])"
    return f"write({name!r}, {strength})"


def normalized(source):
    """The source as the other operators write it, so one program has one source string."""
    return ast.unparse(ast.parse(source))


def seed_children(bank, demo, strengths, library):
    """Generation 0: each instruction alone, each set of writes, then each library function."""
    children = []
    for source in initial_cell_programs(bank, demo, strengths):
        single = SINGLE_WRITE.match(source) or COLOR_WRITE.match(source)
        details = {"probe_key": f"{single[1]}@{float(single[2])}"} if single else {}
        children.append(Child(normalized(source), "probe", [], details))
    for name in library.functions:
        children.append(Child(normalized(library.link(f"{name}(everywhere, 1.0)")), "probe", [], {"probe_key": name}))
    return children


def label(input_grid, child_grid, parent_grid, *, generalizing):
    """The claims (as JSON) for the cells the child changed from the parent."""
    if input_grid is None or child_grid is None or parent_grid is None:
        return []
    claims = regret.generalize(regret.changed(input_grid, child_grid, parent_grid),
                               regret.cells(input_grid, child_grid), enabled=generalizing)
    return [regret.claim_json(claim) for claim in claims]


def _grid(entry):
    return regret.grid_of(((entry or {}).get("result") or {}).get("state"))


def record_labels(record, generation, input_grid, *, generalizing):
    for proposal in generation["proposals"]:
        key = proposal.get("probe_key")
        if proposal.get("status") != "evaluated" or not key:
            continue
        parent = proposal["parents"][0] if proposal.get("parents") else None
        parent_entry = record["individuals"].get(parent) if parent else record.get("baseline")
        if parent_entry is None:
            continue
        claims = label(input_grid, _grid(record["individuals"].get(proposal["child"])), _grid(parent_entry),
                       generalizing=generalizing)
        record.setdefault("labels", {}).setdefault(key, []).append(dict(claims=claims, context=parent))


def _strengths_tried(labels, name):
    prefix = f"{name}@"
    tried = set()
    for key in labels:
        if key.startswith(prefix):
            try:
                tried.add(float(key[len(prefix):]))
            except ValueError:
                pass
    return tried


def _disagree(entries):
    return len({repr(entry["claims"]) for entry in entries}) > 1


def least_known(record, bank, library, demo, strengths=(1.0,)):
    """(name, strength) pairs, least known first. A function has strength None."""
    labels = record.get("labels", {})
    items = []
    for name in bank:
        # The run's own demo's directions, and the fitted directions in the run's bank: its own fits
        # and those its library carries.
        if name.startswith(f"demo_{demo}_") or regret.is_fitted_name(name):
            for strength in strengths:
                key = f"{name}@{float(strength)}"
                items.append((key in labels, len(_strengths_tried(labels, name)),
                              not _disagree(labels.get(key, [])), name, strength))
    for name in library.functions:
        items.append((name in labels, int(name in labels), not _disagree(labels.get(name, [])), name, None))
    items.sort(key=lambda item: (item[0], item[1], item[2], item[3], item[4] is None, item[4] or 0.0))
    return [(name, strength) for _, _, _, name, strength in items]


def make_probe(bank, library, demo, strengths, input_grid, *, write_once=True):
    """An operator that adds the least-known instruction or function to the best survivor."""

    def operator(record, budget, rng):
        history = record["generations"]
        survivors = history[-1]["survivors"] if history else []
        parent = survivors[0] if survivors else None
        base = record["individuals"][parent]["source"] if parent else (record.get("baseline") or {}).get("source") or ""
        children = []
        for name, strength in least_known(record, bank, library, demo, tuple(strengths)):
            if budget is not None and len(children) >= budget:
                break
            if strength is None:
                source, key = library.link(f"{base}\n{name}(everywhere, 1.0)".strip()), name
            else:
                line = write_line(name, strength)
                source, key = f"{base}\n{line}".strip(), f"{name}@{float(strength)}"
                if line in base.splitlines():
                    continue
            try:
                source = normalized(source)
                program = compile_program(source, bank)
            except Exception:
                continue
            if write_once and overlapping_writes(program, bank) is not None:
                continue
            children.append(Child(source, "probe", [parent] if parent else [], {"probe_key": key}))
        return children

    return operator
