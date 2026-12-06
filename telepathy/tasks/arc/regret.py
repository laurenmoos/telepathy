"""Name what programs do, and work back from what the best program got wrong.

An effect is one output cell: (row, col, input color, written color). A claim generalizes
effects: some of row, col and input color may be None, meaning any value. A claim
"(row None, col 1, input 3) -> 4" says: in column 1, wherever the input is 3, the output is 4.

Claims come from least general generalization (Plotkin's anti-unification): two claims
with the same output merge by keeping the fields they share and freeing the rest. A merge
is kept only if no observed cell contradicts it. So a claim is as general as the evidence
allows, and the evidence decides that, not the task.

Regret is the backward pass. The wrong cells of the best program become needs, the needs
are generalized the same way against the target grid, and regret looks for instructions
and functions whose named effects match a need. If none match, it derives a direction
toward the needed color from the extraction contrasts. Nothing here calls the model.
"""

from collections import namedtuple
import json
import re

import numpy as np

Claim = namedtuple("Claim", "row col input output cover")
FIELDS = ("row", "col", "input")
CELL_DIRECTION = re.compile(r"demo_(\d+)_cell_\d+_\d+@(\d+)$")


def grid_of(state):
    """The first grid of a reply state, or None."""
    try:
        grids = json.loads(state) if state else None
    except ValueError:
        return None
    return grids[0] if isinstance(grids, list) and grids and isinstance(grids[0], list) else None


def cells(input_grid, output_grid):
    """Every output cell as (row, col, input color, written color), if the shapes match."""
    if (output_grid is None or len(output_grid) != len(input_grid)
            or any(len(a) != len(b) for a, b in zip(output_grid, input_grid))):
        return []
    return [(r, c, input_grid[r][c], output_grid[r][c])
            for r in range(len(input_grid)) for c in range(len(input_grid[r]))]


def changed(input_grid, output_grid, reference_grid):
    """The cells where a program wrote something other than the reference wrote."""
    reference = {(r, c): value for r, c, _, value in cells(input_grid, reference_grid)}
    return [cell for cell in cells(input_grid, output_grid) if reference.get(cell[:2]) != cell[3]]


def matches(claim, cell):
    return all(getattr(claim, field) in (None, value) for field, value in zip(FIELDS, cell[:3]))


def consistent(claim, data):
    """No observed cell that the claim covers was written with another color."""
    return all(cell[3] == claim.output for cell in data if matches(claim, cell))


def least_general(a, b):
    return Claim(*(x if x == y else None for x, y in zip(a[:3], b[:3])), a.output, a.cover | b.cover)


def generalize(effects, data, *, enabled=True):
    """Merge effects into the most general claims that no cell in `data` contradicts."""
    claims = list({Claim(*effect, frozenset([effect])) for effect in effects})
    while enabled:
        best = None
        for i, a in enumerate(claims):
            for b in claims[i + 1:]:
                if a.output != b.output:
                    continue
                merged = least_general(a, b)
                if consistent(merged, data) and (best is None or len(merged.cover) > len(best[0].cover)):
                    best = merged, a, b
        if best is None:
            break
        merged, a, b = best
        claims = [claim for claim in claims if claim not in (a, b)] + [merged]
    return sorted(claims, key=lambda claim: (-len(claim.cover), claim.output, str(claim[:3])))


def describe(claim):
    def value(field):
        part = getattr(claim, field)
        return "*" if part is None else str(part + 1 if field != "input" else part)

    where = ", ".join(f"{field} {value(field)}" for field in FIELDS)
    return f"({where}) → {claim.output} · {len(claim.cover)} cell{'s' * (len(claim.cover) != 1)}"


def instruction_effects(records, tasks, *, generalizing=True):
    """Name each instruction tried alone in generation 0 by what it changed, per strength."""
    names = {}
    pattern = re.compile(r"^write\('([^']+)', (-?[0-9.]+)\)$")
    for key, record in records.items():
        if "/demo-" not in key or not record["generations"]:
            continue
        task = tasks[key]
        input_grid = task["test"][0]["input"]
        reference = grid_of(record["baseline"]["result"]["state"])
        for event in record["generations"][0]["proposals"]:
            entry = record["individuals"].get(event.get("child"))
            match = pattern.match(entry["source"].strip()) if entry else None
            if not match or entry["error"]:
                continue
            output = grid_of(entry["result"]["state"])
            effects = changed(input_grid, output, reference)
            if effects:
                names[(match[1], float(match[2]))] = generalize(effects, cells(input_grid, output), enabled=generalizing)
    return names


def function_effects(feedback, unsteered, inputs, *, generalizing=True):
    """Name each migrated program by what it changed across the visible demos.

    Cells from every demo are pooled, so a claim that survives holds on all of them.
    """
    names = {}
    for item in feedback:
        effects, data = [], []
        for demo, reference, input_grid in zip(item["demos"], unsteered, inputs, strict=True):
            if demo["error"] or not demo["grids"]:
                continue
            output = demo["grids"][0]
            base = reference["grids"][0] if reference["grids"] else None
            effects += changed(input_grid, output, base)
            data += cells(input_grid, output)
        if effects:
            names[item["source"]] = generalize(effects, data, enabled=generalizing)
    return names


def needs(input_grid, target, output, *, generalizing=True):
    """What the best program missed: its wrong cells, generalized against the target grid."""
    wrong = [cell for cell in cells(input_grid, target)
             if (cell[0], cell[1]) not in {(r, c) for r, c, _, v in cells(input_grid, output) if v == cell[3]}]
    return generalize(wrong, cells(input_grid, target), enabled=generalizing)


def ranked_matches(need_claims, named):
    """Pairs (need, key, claim, covered) where a named claim writes the needed color on needed cells."""
    found = []
    for need in need_claims:
        for key, claims in named.items():
            for claim in claims:
                if claim.output != need.output:
                    continue
                covered = sum(matches(claim, cell) for cell in need.cover)
                if covered:
                    found.append((need, key, claim, covered))
    return sorted(found, key=lambda item: (-item[3], -len(item[2].cover), str(item[1])))


def target_color_names(missing, bank, rng, layers):
    """For each need, a derived target-color direction at a random layer, if one exists."""
    derived = {}
    for need in missing:
        name = f"to_color_{need.output}@{rng.choice(layers)}"
        if name in bank:
            derived[need] = (name, "derived")
    return derived


def target_color_directions(bank, visible_demos):
    """For each layer and output color, average the contrasts of demo cells with that output.

    A cell direction's contrast is its unit direction times its norm. No model call is needed.
    """
    groups = {}
    for name, entry in bank.items():
        match = CELL_DIRECTION.match(name)
        if not match or len(entry) < 5:
            continue
        demo = int(match[1]) - 1
        row, col = entry[4]
        target = visible_demos[demo]["output"]
        if row < len(target) and col < len(target[row]):
            groups.setdefault((entry[0], target[row][col]), []).append(entry[1] * entry[3])
    derived, labels = {}, {}
    for (layer, color), deltas in sorted(groups.items()):
        mean = np.mean(deltas, axis=0)
        norm = float(np.linalg.norm(mean))
        if np.isfinite(norm) and norm > 1e-6:
            name = f"to_color_{color}@{layer}"
            derived[name] = (layer, (mean / norm).astype(np.float32), 0.0, norm)
            labels[name] = f"Mean contrast over {len(deltas)} demo cell(s) whose output is {color}"
    return derived, labels


def children(best_source, best_key, found, derived, bank, rng, limit, *, strengths, colors, write_once, known):
    """Child programs: the best program plus one write or call aimed at a need.

    Matched instructions and functions come first, best coverage first. Then each need in
    `derived` (need -> direction name and a note for the log) gets that direction at a random strength. A child
    that does not compile, overlaps another write under write-once, or was already
    evaluated is skipped.
    """
    from .functions import call_statements, conditioned, function_definitions, restrict, versioned
    from ...programs.vector import compile_program, overlapping_writes

    def condition(need):
        return "everywhere" if need.input is None else f"[color == {need.input} for color in input_color]"

    def addition(need, key):
        if isinstance(key, tuple):
            name, strength = key
            statement = f"write({name!r}, {strength})"
            # A cell-bound direction reaches only its own cell, so it needs no condition.
            return statement if len(bank[name]) > 4 else restrict(statement, condition(need))
        definitions = function_definitions(key)
        call, = call_statements(key)
        line = conditioned(key, call, condition(need), bank, replace=True)
        return "\n".join([*(item["source"] for item in definitions.values()), line])

    def label(key, covered):
        if isinstance(key, tuple):
            return f"{key[0]} at {key[1]} ({covered} cells)"
        return f"{next(iter(function_definitions(key)))} ({covered} cells)"

    plans = [(need, key, label(key, covered)) for need, key, _, covered in found]
    for need, (name, note) in derived.items():
        key = (name, rng.choice(strengths))
        plans.append((need, key, f"{name} at {key[1]} ({note})"))
    result, seen = [], set(known)
    for need, key, via in plans:
        if len(result) == limit:
            break
        try:
            source = versioned(best_source.rstrip() + "\n\n" + addition(need, key))[0]
            writes = compile_program(source, bank)
        except (ValueError, SyntaxError):
            continue
        if source in seen or (write_once and overlapping_writes(writes, bank, colors) is not None):
            continue
        seen.add(source)
        result.append(dict(source=source, parents=[best_key],
                           details=dict(need=describe(need), via=via)))
    return result


def digit_positions(tok, grid):
    """Token ids for a compact JSON grid, and the token index of each cell's digit, row by row."""
    text = json.dumps(grid, separators=(",", ":"))
    encoded = tok(text, return_offsets_mapping=True, add_special_tokens=False)
    offsets = {tuple(span): i for i, span in enumerate(encoded["offset_mapping"])}
    positions = [offsets.get(match.span()) for match in re.finditer(r"[0-9]", text)]
    return list(encoded["input_ids"]), positions


def probe(prover, prompt_ids, target, written, missing, layers):
    """Read a direction for each need from one batched forward pass. No generation.

    Two replies go through the model together: the target grid, and the grid the best
    program wrote. They differ only at the wrong cells. At each wrong cell's digit token,
    the target state minus the written state points from what the model wrote toward what
    it should write. A need's direction is the mean over the cells it covers, at the layer
    where those cells agree most. Agreement is the mean cosine between each cell's
    difference and the mean: near 1, the need is one shared direction; near 0, the cells
    only share a color, not a direction.

    Returns {need: (layer, unit direction, norm, agreement)}. Empty when the grids differ
    in shape or a digit is not its own token.
    """
    import mlx.core as mx

    from ...model.forward import forward_batch

    if not missing or [len(row) for row in written or []] != [len(row) for row in target]:
        return {}
    target_ids, target_positions = digit_positions(prover.tok, target)
    written_ids, written_positions = digit_positions(prover.tok, written)
    if len(target_ids) != len(written_ids) or target_positions != written_positions or None in target_positions:
        return {}
    width = len(target[0])
    wanted = sorted({row * width + col for need in missing for row, col, *_ in need.cover})
    index = {cell: i for i, cell in enumerate(wanted)}
    positions = [len(prompt_ids) + target_positions[cell] for cell in wanted]
    end = max(positions) + 1
    sequences = [(list(prompt_ids) + ids)[:end] for ids in (target_ids, written_ids)]
    states, chosen = {}, set(layers)

    def record(layer, h):
        if layer in chosen:
            states[layer] = np.array(h[:, mx.array(positions)].astype(mx.float32))
        return h

    forward_batch(prover.model, sequences, record, positions=[end - 1, end - 1])
    directions = {}
    for need in missing:
        rows = [index[row * width + col] for row, col, *_ in need.cover]
        best = None
        for layer in layers:
            deltas = states[layer][0, rows] - states[layer][1, rows]
            mean = deltas.mean(axis=0)
            norm = float(np.linalg.norm(mean))
            if not np.isfinite(norm) or norm <= 1e-6:
                continue
            unit = mean / norm
            lengths = np.linalg.norm(deltas, axis=1)
            agreement = float(np.mean(deltas @ unit / np.maximum(lengths, 1e-6)))
            if best is None or agreement >= best[3]:
                best = (layer, unit.astype(np.float32), norm, agreement)
        if best is not None:
            directions[need] = best
    return directions


def probe_name(stage, need, layer):
    def field(value):
        return "x" if value is None else str(value)

    return (f"probe_{stage}_r{field(need.row)}_c{field(need.col)}_i{field(need.input)}"
            f"_to_{need.output}@{layer}")
