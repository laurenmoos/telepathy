"""Extract write directions at individual ARC output cells, and per color change.

A cell direction is bound to one output cell: it says what to write and where. A color
direction is the mean over every cell of one demo where input color A became output color B.
It says only what to write. The program supplies where, with a condition on input_color.
"""

import json
import re

import numpy as np

from ...instructions.read import gather
from ...instructions.table import prompt_view
from .task import prompt_input

COLOR_DIRECTION = re.compile(r"demo_(\d+)_color_(\d)_to_(\d)@")


def next_output_cell(text, *, bare, include_grid=False):
    """Return the row and column of the next expected digit in an unfinished reply."""
    text = text.lstrip()
    if not bare and text.startswith("{"):
        match = re.search(r'"outputs"\s*:\s*', text)
        if match is None:
            return None
        text = text[match.end():]
    if not text.startswith("["):
        return None
    counts = []
    last = ""
    for char in text:
        if char.isspace():
            continue
        if char == "[":
            counts.append(0)
        elif char == "]" and counts:
            counts.pop()
            if not counts:
                return None
        elif char == "," and counts:
            counts[-1] += 1
        elif char not in "0123456789":
            return None
        last = char
    if len(counts) == (2 if bare else 3) and last in ("[", ","):
        cell = tuple(counts[-2:])
        return ((0 if bare else counts[0]), *cell) if include_grid else cell
    return None


def extract_cell_instructions(prover, visible_demos, layers, max_cells, template, *, color_directions=True,
                              write_directions=False):
    """Compare real demonstrations with identity demonstrations using the normal solver prompt.

    With `write_directions`, also add one "write c" direction per output digit and layer from
    the same passes: see add_write_directions.
    """
    bank, labels = {}, {}
    decisions = {layer: [] for layer in layers}
    for demo, pair in enumerate(visible_demos, 1):
        peers = visible_demos[:demo - 1] + visible_demos[demo:] or [pair]
        identity = [dict(input=item["input"], output=item["input"]) for item in peers]
        # Hold the reply tokens fixed so the contrast is caused by the prompt evidence.
        target = pair["output"]
        suffix = json.dumps({"outputs": [target]}, separators=(",", ":"))
        encoded = prover.tok(suffix, return_offsets_mapping=True, add_special_tokens=False)
        offsets = {tuple(span): i for i, span in enumerate(encoded["offset_mapping"])}
        digits = [offsets.get(match.span()) for match in re.finditer(r"[0-9]", suffix)]
        cells = [(divmod(i, len(target[0])), index) for i, index in enumerate(digits[:max_cells])
                 if index is not None]
        if not cells:
            continue
        states = []
        for evidence in (identity, peers):
            statement = prompt_input({"train": evidence, "test": [pair]})
            view, _ = prompt_view(prover, template.format(statement=statement), statement, "")
            positions = [len(view.ids) + index - 1 for _, index in cells]
            hidden, _ = gather(prover, view.ids + list(encoded["input_ids"]), layers, positions)
            states.append(hidden)
        for layer in layers:
            for ((row, col), _), delta in zip(cells, states[1][layer] - states[0][layer], strict=True):
                norm = float(np.linalg.norm(delta))
                if not np.isfinite(norm) or norm <= 1e-6:
                    continue
                name = f"demo_{demo}_cell_{row + 1}_{col + 1}@{layer}"
                bank[name] = (layer, (delta / norm).astype(np.float32), 0.0, norm, (row, col))
                labels[name] = f"Demo {demo}, before output cell ({row + 1}, {col + 1})"
        if color_directions:
            add_color_directions(bank, labels, demo, pair, [cell for cell, _ in cells],
                                 {layer: states[1][layer] - states[0][layer] for layer in layers})
        for layer in layers:
            decisions[layer] += [(target[row][col], state) for ((row, col), _), state in zip(cells, states[1][layer],
                                                                                               strict=True)]
    if write_directions:
        add_write_directions(bank, labels, decisions)
    return bank, labels


def add_write_directions(bank, labels, decisions):
    """One "write c" direction per output digit c and layer, pooled over every visible demo.

    The states are read one token before each output digit, where the model decides what to
    write, while it reads the real demos and the true answer. The mean state before a c,
    minus the mean state before any other digit, is the direction for writing c. It is not
    bound to a cell, so a program says where with a condition.
    """
    for layer, points in decisions.items():
        digits = np.array([digit for digit, _ in points])
        states = np.array([state for _, state in points])
        for digit in sorted(set(digits.tolist())):
            chosen = digits == digit
            if chosen.all():
                continue
            delta = states[chosen].mean(axis=0) - states[~chosen].mean(axis=0)
            norm = float(np.linalg.norm(delta))
            if not np.isfinite(norm) or norm <= 1e-6:
                continue
            name = f"write_{digit}@{layer}"
            bank[name] = (layer, (delta / norm).astype(np.float32), 0.0, norm)
            labels[name] = (f"Before writing {digit}, minus before other digits, over {int(chosen.sum())} "
                            f"and {int((~chosen).sum())} decision points in the visible demos")


def add_color_directions(bank, labels, demo, pair, cells, deltas):
    """Average the cell contrasts of one demo by color change, most cells first.

    These directions are not bound to a cell, so a program can apply one to any cell it selects.
    """
    groups = {}
    grid, target = pair["input"], pair["output"]
    for index, (row, col) in enumerate(cells):
        if row < len(grid) and col < len(grid[row]):
            groups.setdefault((grid[row][col], target[row][col]), []).append(index)
    for (before, after), members in sorted(groups.items(), key=lambda group: -len(group[1])):
        for layer, delta in deltas.items():
            mean = delta[members].mean(axis=0)
            norm = float(np.linalg.norm(mean))
            if not np.isfinite(norm) or norm <= 1e-6:
                continue
            name = f"demo_{demo}_color_{before}_to_{after}@{layer}"
            bank[name] = (layer, (mean / norm).astype(np.float32), 0.0, norm)
            labels[name] = (f"Demo {demo}, mean over {len(members)} output cell(s) "
                            f"where input color {before} became {after}")


def initial_cell_programs(bank, demo, strengths):
    """Try each extracted instruction alone and the full set at each layer.

    A set of cell directions writes one cell each. A set of color directions writes one input
    color each. Either way every write in a set has its own address.
    """
    by_layer, by_color = {}, {}
    for name, feature in bank.items():
        if not name.startswith(f"demo_{demo}_"):
            continue
        if len(feature) > 4:
            by_layer.setdefault(feature[0], []).append(name)
        elif match := COLOR_DIRECTION.match(name):
            # The first direction listed for an input color covers the most cells.
            by_color.setdefault(feature[0], {}).setdefault(int(match[2]), name)
    for names in by_layer.values():
        for strength in strengths:
            writes = [f"write({name!r}, {strength})" for name in names]
            yield from writes
            if len(writes) > 1:
                yield "\n".join(writes)
    for names in by_color.values():
        for strength in strengths:
            writes = [f"write({name!r}, [{strength} if color == {before} else 0 for color in input_color])"
                      for before, name in names.items()]
            yield from writes
            if len(writes) > 1:
                yield "\n".join(writes)
