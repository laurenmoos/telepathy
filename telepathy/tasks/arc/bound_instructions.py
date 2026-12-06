"""Extract write directions at individual ARC output cells."""

import json
import re

import numpy as np

from ...instructions.read import gather
from ...instructions.table import prompt_view
from .task import prompt_input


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


def extract_cell_instructions(prover, visible_demos, layers, max_cells, template):
    """Compare real demonstrations with identity demonstrations using the normal solver prompt."""
    bank, labels = {}, {}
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
    return bank, labels


def initial_cell_programs(bank, demo, strengths):
    """Try each extracted instruction alone and the full set of cells at each layer."""
    by_layer = {}
    for name, feature in bank.items():
        if name.startswith(f"demo_{demo}_"):
            by_layer.setdefault(feature[0], []).append(name)
    for names in by_layer.values():
        for strength in strengths:
            writes = [f"write({name!r}, {strength})" for name in names]
            yield from writes
            if len(writes) > 1:
                yield "\n".join(writes)
