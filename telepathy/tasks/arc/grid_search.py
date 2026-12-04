"""Construct executable ARC programs and select them on demonstration grids."""

import argparse
import json
from pathlib import Path

from .task import grid_accuracy, is_grid, load_problem


MAX_SIDE = 30
MAX_STEPS = 8


def compact(value):
    return json.dumps(value, separators=(",", ":"))


def transpose(grid):
    return [list(row) for row in zip(*grid)]


def rotate(grid, turns):
    for _ in range(turns):
        grid = transpose(grid[::-1])
    return grid


def flip(grid, axis):
    return [row[::-1] for row in grid] if axis == "horizontal" else grid[::-1]


def crop(grid, background):
    positions = [(y, x) for y, row in enumerate(grid) for x, color in enumerate(row) if color != background]
    if not positions:
        raise ValueError("crop requires a foreground cell")
    rows, columns = zip(*positions)
    left, right = min(columns), max(columns) + 1
    return [row[left:right] for row in grid[min(rows):max(rows) + 1]]


def subgrid(grid, row, col, height, width):
    if row + height > len(grid) or col + width > len(grid[0]):
        raise ValueError("subgrid extends outside the input")
    return [line[col:col + width] for line in grid[row:row + height]]


def resize(grid, rows, columns, *, repeat):
    height, width = len(grid) * rows, len(grid[0]) * columns
    if height > MAX_SIDE or width > MAX_SIDE:
        raise ValueError("resized grid is too large")
    if repeat:
        return [grid[y % len(grid)] * columns for y in range(height)]
    return [[cell for cell in grid[y // rows] for _ in range(columns)] for y in range(height)]


def recolor(grid, old, new):
    return [[new if cell == old else cell for cell in row] for row in grid]


def swap(grid, a, b):
    return [[b if cell == a else a if cell == b else cell for cell in row] for row in grid]


def component(grid, background, size):
    remaining = {(y, x) for y, row in enumerate(grid) for x, cell in enumerate(row) if cell != background}
    components = []
    while remaining:
        start = min(remaining)
        remaining.remove(start)
        current = {start}
        queue = [start]
        for y, x in queue:
            for neighbor in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if neighbor in remaining:
                    remaining.remove(neighbor)
                    current.add(neighbor)
                    queue.append(neighbor)
        components.append(current)
    if not components:
        raise ValueError("component requires a foreground cell")
    choose = max if size == "largest" else min
    selected = choose(components, key=len)
    return [[cell if (y, x) in selected else background for x, cell in enumerate(row)] for y, row in enumerate(grid)]


COLORS = range(10)
POSITIONS = range(MAX_SIDE)
SIZES = range(1, MAX_SIDE + 1)
OPERATIONS = {
    "rotate": (rotate, (range(1, 4),), '["rotate", clockwise quarter turns 1–3]'),
    "flip": (flip, (("horizontal", "vertical"),), '["flip", "horizontal" or "vertical"]'),
    "transpose": (transpose, (), '["transpose"]'),
    "crop": (crop, (COLORS,), '["crop", background] crops to the non-background bounding box'),
    "subgrid": (subgrid, (POSITIONS, POSITIONS, SIZES, SIZES), '["subgrid", row, column, height, width] uses 0-based coordinates'),
    "scale": (lambda grid, h, w: resize(grid, h, w, repeat=False), (SIZES, SIZES),
              '["scale", row factor, column factor] enlarges individual cells'),
    "tile": (lambda grid, h, w: resize(grid, h, w, repeat=True), (SIZES, SIZES),
             '["tile", row factor, column factor] repeats the entire grid'),
    "recolor": (recolor, (COLORS, COLORS), '["recolor", old color, new color]'),
    "swap": (swap, (COLORS, COLORS), '["swap", color A, color B] exchanges two colors'),
    "component": (component, (COLORS, ("largest", "smallest")),
                  '["component", background, "largest" or "smallest"] keeps one connected foreground object in place'),
}


def parse_program(reply):
    program = json.loads(reply)
    if not isinstance(program, list) or len(program) > MAX_STEPS:
        raise ValueError(f"Expected an array of at most {MAX_STEPS} operations")
    for step in program:
        if not isinstance(step, list) or not step or not isinstance(step[0], str) or step[0] not in OPERATIONS:
            raise ValueError("Unknown grid operation")
        _, parameters, _ = OPERATIONS[step[0]]
        if len(step) != len(parameters) + 1 or any(
            type(value) is not type(domain[0]) or value not in domain
            for value, domain in zip(step[1:], parameters)
        ):
            raise ValueError(f"Invalid arguments for {step[0]}")
    return program


def execute(program, grid):
    for number, (name, *arguments) in enumerate(program, start=1):
        operation, _, _ = OPERATIONS[name]
        try:
            grid = operation(grid, *arguments)
        except ValueError as exc:
            raise ValueError(f"Step {number} ({name}): {exc}") from exc
    return grid


def predict(program, grid):
    try:
        return execute(program, grid)
    except ValueError:
        return None


def evaluate_program(program, pairs):
    predicted = [predict(program, pair["input"]) for pair in pairs]
    scores = [grid_accuracy(grid, pair["output"]) if is_grid(grid) else 0.0
              for grid, pair in zip(predicted, pairs, strict=True)]
    return dict(passed=all(score == 1.0 for score in scores), accuracy=sum(scores) / len(scores),
                example_scores=scores, outputs=predicted)


def program_rank(entry):
    result = entry["result"]
    return result["passed"], result["accuracy"], -len(entry["program"])


def apply_to_test(program, pairs):
    outputs, errors = [], []
    for pair in pairs:
        try:
            grid = execute(program, pair["input"])
        except ValueError as error:
            outputs.append(None)
            errors.append(str(error))
        else:
            outputs.append(grid)
            errors.append(None)
    return dict(program_steps=program, outputs=outputs, errors=errors)


def search(puzzles, propose, *, prompt, generations, mutations, crossovers, population, checkpoint=None,
           completed=()):
    # The writer and the selection loop receive only these demonstration pairs.
    demonstrations = {name: puzzle["train"] for name, puzzle in puzzles.items()}
    records = {entry["id"]: entry for entry in completed}
    if not records:
        records = {name: dict(id=name, individuals={}, generations=[]) for name in demonstrations}
    by_source = {name: {entry["source"]: key for key, entry in record["individuals"].items()}
                 for name, record in records.items()}
    operations = "\n".join(description for _, _, description in OPERATIONS.values())

    start = len(next(iter(records.values()))["generations"])
    for number in range(start, generations + 1):
        requests = []
        for name, record in records.items():
            previous = record["generations"][-1]["survivors"] if number else []
            record["generations"].append(dict(number=number, proposals=[], survivors=previous))
            for index in range(mutations + crossovers):
                if not previous:
                    operator, parents = "construct", []
                    instruction = "Construct a program that explains the examples."
                elif index < mutations or len(previous) == 1:
                    operator, parents = "mutation", [previous[index % len(previous)]]
                    instruction = "Revise this program to fix its errors. Return a complete program."
                else:
                    partner = previous[1 + (index - mutations + number - 1) % (len(previous) - 1)]
                    operator, parents = "crossover", [previous[0], partner]
                    instruction = "Combine useful parts of both programs. Return a complete program."
                feedback = [dict(program=entry["program"], example_scores=entry["result"]["example_scores"])
                            for entry in (record["individuals"][key] for key in parents)]
                rendered = prompt.format(operations=operations, examples=compact(demonstrations[name]),
                                         parents=compact(feedback), instruction=instruction)
                requests.append((name, dict(operator=operator, parents=parents), rendered))

        for (name, proposal, _), reply in zip(requests, propose([request[2] for request in requests]), strict=True):
            record = records[name]
            record["generations"][-1]["proposals"].append(proposal)
            try:
                program = parse_program(reply)
            except ValueError as error:
                proposal.update(status="invalid", error=str(error))
                continue
            source = compact(program)
            seen = by_source[name]
            if source in seen:
                proposal.update(status="cached", child=seen[source])
                continue
            child = f"p{len(seen) + 1:05d}"
            seen[source] = child
            result = evaluate_program(program, demonstrations[name])
            record["individuals"][child] = dict(program=program, source=source, result=result, fitness=result["accuracy"])
            proposal.update(status="evaluated", child=child)

        for record in records.values():
            entries = record["individuals"]
            record["generations"][-1]["survivors"] = sorted(
                entries, key=lambda key: program_rank(entries[key]), reverse=True,
            )[:population]
        if checkpoint is not None:
            checkpoint(list(records.values()), number)

    guesses = {}
    for name, record in records.items():
        survivors = record["generations"][-1]["survivors"]
        selected = survivors[0] if survivors else None
        program = record["individuals"][selected]["program"] if selected is not None else []
        guesses[name] = dict(program=selected, **apply_to_test(program, puzzles[name]["test"]))
    return list(records.values()), guesses


def saved_program(artifact, puzzle_id):
    predictions = artifact.get("predictions", artifact)
    if puzzle_id not in predictions:
        raise ValueError(f"No saved prediction for {puzzle_id}; use --puzzle-id to select one")
    prediction = predictions[puzzle_id]
    if "program_steps" in prediction:
        return prediction["program_steps"]
    if prediction["program"] is None:
        return []
    selected = artifact.get("selected", {}).get(puzzle_id)
    if selected is not None:
        return selected["program"]
    raise ValueError("This prediction stores only a program ID. Supply its operations with --program.")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Replay an ARC grid program on a puzzle's test inputs.")
    parser.add_argument("puzzle", type=Path, help="ARC puzzle JSON; test outputs are optional")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--program", help="Grid program as a JSON array")
    source.add_argument("--artifact", type=Path, help="Saved grid program predictions")
    parser.add_argument("--puzzle-id", help="Puzzle key in the artifact (defaults to the puzzle filename stem)")
    args = parser.parse_args(argv)
    try:
        puzzle = load_problem(args.puzzle, require_test_outputs=False)
        source = args.program
        if args.artifact is not None:
            artifact = json.loads(args.artifact.read_text(encoding="utf-8"))
            if not isinstance(artifact, dict):
                raise ValueError("Expected a JSON object in the predictions artifact")
            source = compact(saved_program(artifact, args.puzzle_id or args.puzzle.stem))
        program = parse_program(source)
    except (OSError, TypeError, ValueError, KeyError) as error:
        parser.error(str(error))
    print(json.dumps(apply_to_test(program, puzzle["test"]), indent=2))


if __name__ == "__main__":
    main()
