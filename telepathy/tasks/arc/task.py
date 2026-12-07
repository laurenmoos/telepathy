"""Load labeled ARC-AGI puzzles and score one predicted grid per test input."""

import json

VERIFIER_VERSION = 1


def is_grid(value):
    return (
        isinstance(value, list) and bool(value)
        and all(isinstance(row, list) and row and len(row) == len(value[0]) for row in value)
        and all(type(cell) is int and 0 <= cell <= 9 for row in value for cell in row)
    )


def load_problem(path, *, require_test_outputs=True):
    data = json.loads(path.read_text(encoding="utf-8"))
    for split in ("train", "test"):
        examples = data.get(split) if isinstance(data, dict) else None
        if not isinstance(examples, list) or not examples or not all(
            isinstance(pair, dict) and is_grid(pair.get("input"))
            and (is_grid(pair.get("output")) or (
                split == "test" and not require_test_outputs and "output" not in pair
            ))
            for pair in examples
        ):
            raise ValueError(f"{path}: invalid grids in {split}")
    return data


def prompt_input(problem):
    def size(grid):
        return [len(grid), len(grid[0])]

    return json.dumps({
        "train": [{"input": pair["input"], "input_size": size(pair["input"]),
                   "output": pair["output"], "output_size": size(pair["output"])} for pair in problem["train"]],
        "test": [{"input": pair["input"], "input_size": size(pair["input"])} for pair in problem["test"]],
    }, separators=(",", ":"))


def output_budget(problem, tokens, tokens_per_test_grid):
    """Reserve enough output tokens using only the number of visible test inputs."""
    return max(tokens, len(problem["test"]) * tokens_per_test_grid)


def demonstration_fold(problem):
    """Use the last visible example as a prediction target during program search."""
    examples = problem["train"]
    if len(examples) < 2:
        raise ValueError("Holding out a demonstration requires at least two demonstrations per puzzle")
    return {"train": examples[:-1], "test": examples[-1:]}


def grid_accuracy(actual, expected):
    if len(actual) != len(expected) or len(actual[0]) != len(expected[0]):
        return 0.0
    matches = sum(a == b for row, target in zip(actual, expected) for a, b in zip(row, target))
    return matches / (len(expected) * len(expected[0]))


def grade(reply, problem, *, demonstration_credit=False, measure_cells=False):
    try:
        answer = json.loads(reply)
    except ValueError:
        answer = None
    grids = answer.get("outputs") if isinstance(answer, dict) else answer
    rule = answer.get("rule") if isinstance(answer, dict) else None
    rule = " ".join(rule.split()).casefold() if isinstance(rule, str) else ""
    expected = [pair["output"] for pair in problem["test"]]
    if not isinstance(grids, list) or len(grids) != len(expected) or not all(map(is_grid, grids)):
        result = dict(passed=False, output=reply, state="", route="",
                      diagnostic=f"Expected {len(expected)} JSON output grids")
        if demonstration_credit:
            result["demonstration_accuracy"] = 0.0
        if measure_cells:
            result["cell_accuracy"] = 0.0
            result["dimensions_correct"] = False
        return result
    mismatches = [i for i, (actual, target) in enumerate(zip(grids, expected), 1) if actual != target]
    diagnostic = f"Incorrect test grids: {', '.join(map(str, mismatches))}" if mismatches else ""
    result = dict(passed=not mismatches, output=reply, state=json.dumps(grids, separators=(",", ":")),
                  route=rule if not mismatches else "", diagnostic=diagnostic)
    if demonstration_credit or measure_cells:
        accuracy = sum(grid_accuracy(g, t) for g, t in zip(grids, expected, strict=True)) / len(expected)
    if measure_cells:
        result["cell_accuracy"] = accuracy
        result["dimensions_correct"] = all(
            (len(grid), len(grid[0])) == (len(target), len(target[0]))
            for grid, target in zip(grids, expected, strict=True)
        )
    if demonstration_credit:
        result.update(demonstration_accuracy=accuracy, diagnostic=f"Held-back demonstration: {accuracy:.1%} cell match")
    return result


_JSON = json.JSONDecoder()
FENCE = "```"


def reply_settled(text):
    """True when more tokens cannot change how `grade` reads this reply.

    `grade` parses the whole reply as one JSON value, and the decoder cuts the reply at a code
    fence. So a reply is settled once it starts with something other than JSON, or once its JSON
    value is complete and is followed by text that is neither whitespace nor the start of a fence.
    A complete value followed only by whitespace is not settled: the next token could still spoil it.
    """
    text = text.lstrip()
    if not text:
        return False
    if text[0] not in "[{":
        return True
    try:
        _, end = _JSON.raw_decode(text)
    except ValueError:
        return False
    rest = text[end:].strip()
    return bool(rest) and not FENCE.startswith(rest[:len(FENCE)])


def attempt(live, problem, template, tokens):
    messages = [{"role": "user", "content": template.format(statement=prompt_input(problem))}]
    reply = live.generate(messages, max_tokens=tokens, temperature=0.0, think=False)
    result = grade(reply, problem)
    return {key: result[key] for key in ("passed", "diagnostic")} | {"reply": reply}


class SteeringProblem:
    bare_output = False

    def __init__(self, live, name, puzzle, template, prefix, *, demonstration_credit=False, measure_cells=False):
        from ...instructions.table import prompt_view

        self.name, self.puzzle = name, puzzle
        self.demonstration_credit = demonstration_credit
        self.measure_cells = measure_cells
        self.statement = prompt_input(puzzle)
        self.v, self.first = prompt_view(live, template.format(statement=self.statement), self.statement, prefix)
        self.ids = self.v.ids
        self.prefix = prefix

    def output_context(self, reply):
        from .bound_instructions import next_output_cell

        position = next_output_cell(self.prefix + reply, bare=self.bare_output, include_grid=True)
        if position is None:
            return None, -1
        grid_index, row, col = position
        if grid_index < len(self.puzzle["test"]):
            grid = self.puzzle["test"][grid_index]["input"]
            if row < len(grid) and col < len(grid[row]):
                return (row, col), grid[row][col]
        return (row, col), -1

    @staticmethod
    def parse_reply(text):
        return text.strip()

    def reply_settled(self, reply):
        return reply_settled(self.prefix + reply)

    def verify(self, rows, *, verdict_cache=None):
        for row in rows:
            reply = row.pop("proof")
            result = (dict(passed=False, output=reply, state="", route="", diagnostic=row["error"])
                      if row["error"] else grade(reply, self.puzzle, demonstration_credit=self.demonstration_credit,
                                                 measure_cells=self.measure_cells))
            row.update(result=result, passed=result["passed"])
        return rows
