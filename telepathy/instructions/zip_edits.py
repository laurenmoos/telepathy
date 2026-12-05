"""Build per-cell directions from matched before/after forward passes."""

from dataclasses import dataclass
import json
import re

import numpy as np

from .read import gather
from .table import prompt_view


@dataclass(frozen=True)
class EditStep:
    grid: list
    cells: tuple
    before: int
    after: int
    location: str


def edit_steps(source, target):
    if len(source) != len(target) or len(source[0]) != len(target[0]):
        raise ValueError("Paired edit extraction requires the input and target to have the same shape")
    grid = [row[:] for row in source]
    for col in range(len(grid[0])):
        before = {row[col] for row in grid}
        after = {row[col] for row in target}
        if len(before) == len(after) == 1:
            edits = [(tuple((row, col) for row in range(len(grid))),
                      f"every cell in column {col + 1}")]
        else:
            edits = [(((row, col),), f"the cell in row {row + 1}, column {col + 1}")
                     for row in range(len(grid))]
        for cells, location in edits:
            y, x = cells[0]
            old, new = grid[y][x], target[y][x]
            if old != new:
                yield EditStep([row[:] for row in grid], cells, old, new, location)
                for row, column in cells:
                    grid[row][column] = new


def grid_token_positions(tokenizer, text):
    encoding = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    positions = {tuple(offset): i for i, offset in enumerate(encoding["offset_mapping"])}
    digits = [positions.get(digit.span()) for digit in re.finditer(r"\d", text)]
    if any(position is None for position in digits):
        raise ValueError("Paired edits need each output color to be a separate token")
    return list(encoding["input_ids"]), digits


def feature_name(demo, row, col, layer):
    return f"zip_d{demo}_r{row}_c{col}@{layer}"


def zip_programs(bank, demo, width, positions):
    layers = sorted({feature[0] for name, feature in bank.items() if name.startswith(f"zip_d{demo}_")})
    programs = []
    for layer in layers:
        writes = [(feature_name(demo, *divmod(i, width), layer), position)
                  for i, position in enumerate(positions)]
        writes = [(name, position) for name, position in writes if name in bank]
        for strength in (0.5, 1.0, 2.0):
            programs.append("\n".join(f"write({name!r}, [{strength} if p == {position} else 0 for p in reply_position])"
                                      for name, position in writes))
    return programs


def discover_zip_edits(live, visible_demos, layers):
    bank, labels = {}, {}
    for demo, pair in enumerate(visible_demos, 1):
        steps = list(edit_steps(pair["input"], pair["output"]))
        if not 1 <= sum(len(step.cells) for step in steps) <= 32:
            raise ValueError("Paired edit mode requires 1 to 32 changed cells in each visible demo")
        width = len(pair["input"][0])
        for step in steps:
            text = json.dumps(step.grid, separators=(",", ":"))
            tokens, digit_positions = grid_token_positions(live.tok, text)

            def extract(color):
                unchanged = "columns" if step.location.startswith("every cell in column ") else "cells"
                prompt = (
                    f"Set {step.location} to color {color}. Keep the other {unchanged} unchanged. "
                    "Return only a two-dimensional JSON array of integers. No prose or code fences.\n\n"
                    f"Input grid:\n{text}\nOutput grid:"
                )
                view, _ = prompt_view(live, prompt, text, "")
                positions = [len(view.ids) + digit_positions[row * width + col] - 1 for row, col in step.cells]
                states, _ = gather(live, view.ids + tokens, layers, positions)
                return states

            before, after = extract(step.before), extract(step.after)
            for layer in layers:
                for (row, col), old, new in zip(step.cells, before[layer], after[layer], strict=True):
                    delta = new - old
                    norm = float(np.linalg.norm(delta))
                    if not np.isfinite(norm) or norm <= 1e-6:
                        continue
                    name = feature_name(demo, row, col, layer)
                    bank[name] = (layer, (delta / norm).astype(np.float32), 0.0, norm)
                    labels[name] = f"Demo {demo}, row {row + 1}, column {col + 1}: {step.before} → {step.after}"
    return bank, labels
