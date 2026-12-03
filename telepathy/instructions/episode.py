"""Select a small steering instruction set from a frozen prover's prompt pass."""
import json
import math

import numpy as np

from ..programs.grade import HYP, SYNTAX
from .jlens import layer_directions, unembed
from .read import gather

NAME = "select_instructions"
BUDGETS = (6, 8, 9)
SELECTION_VERSION = 2
TOOL = {
    "type": "function",
    "function": {
        "name": NAME,
        "description": "Inspect the frozen prover's prompt activations to select steering instructions for this theorem.",
        "parameters": {
            "type": "object",
            "properties": {"budget": {"type": "integer", "enum": list(BUDGETS)}},
            "required": ["budget"],
        },
    },
}


def tool_messages(prompt, budget, results):
    return [dict(role="user", content=prompt),
            dict(role="assistant", content="", tool_calls=[{"type": "function", "function": {
                "name": NAME, "arguments": {"budget": budget},
            }}]),
            dict(role="tool", name=NAME, content=json.dumps({"instructions": results}, ensure_ascii=False))]


def shortlist(table, activation, alignment, budget):
    """Retain an early read source, strong signals, and at most two weaker alternatives."""
    def score(name):
        return activation[name] + 0.5 * alignment.get(name, 0.0)

    names = []
    for name in table:
        word = name.rsplit("@", 1)[0]
        if word not in SYNTAX and (word == "have" or not HYP.fullmatch(word)):
            names.append(name)
    ranked = sorted(names, key=lambda name: (-score(name), table[name][0], name))
    layers = sorted({table[name][0] for name in ranked})
    early = set(layers[:max(1, len(layers) // 2)])
    starter = next(name for name in ranked if table[name][0] in early)
    by_word = {starter.rsplit("@", 1)[0]: starter}
    for name in ranked:
        by_word.setdefault(name.rsplit("@", 1)[0], name)
    remaining = list(by_word.values())[1:]
    reserve = min(2, budget // 4, max(0, len(remaining) + 1 - budget))
    main = budget - 1 - reserve
    alternatives = remaining[main:main + 2 * reserve:2]
    return [starter, *remaining[:main], *alternatives]


def select_features(table, activation, budget, rng):
    strength = {name: abs(value) for name, value in activation.items()}
    ranked = shortlist(table, strength, {}, budget - 2)
    tail = sorted(set(table) - set(ranked), key=lambda name: (strength[name], name))
    exploratory = rng.sample(tail[:max(2, len(tail) // 2)], min(2, len(tail)))
    kept = ranked + exploratory
    return {name: table[name] for name in kept}, [
        dict(name=name, activation=round(activation[name], 3), exploratory=name in exploratory)
        for name in kept]


def inspect_prompt(prover, problem, table, budget, gradient_passes):
    if budget not in BUDGETS or not 0 <= gradient_passes <= 3:
        raise ValueError("Invalid instruction budget or gradient pass count")
    layers = sorted({entry[0] for entry in table.values()})
    first = problem.first
    start = problem.v.offsets[first][0]
    theorem_at = problem.v.text.find(problem.thm, start)
    end = theorem_at + len(problem.thm) if theorem_at >= 0 else len(problem.v.text)
    positions = [i for i, (a, b) in enumerate(problem.v.offsets)
                 if i >= first and a < end and a < b]
    positions = positions or [first]
    if len(positions) > 48:
        positions = [positions[i] for i in np.linspace(0, len(positions) - 1, 48, dtype=int)]
    states, _ = gather(prover, problem.ids, layers, positions)
    activation = {}
    for layer in layers:
        names = [name for name, entry in table.items() if entry[0] == layer]
        vectors = np.column_stack([table[name][1] for name in names])
        mean = np.array([table[name][2] for name in names])
        spread = np.array([table[name][3] for name in names])
        projections = np.clip((states[layer] @ vectors - mean) / spread, -6.0, 6.0)
        score = 0.5 * (projections.mean(axis=0) + np.quantile(projections, 0.8, axis=0))
        activation.update(zip(names, map(float, score)))

    alignments = {}
    ranked = shortlist(table, activation, {}, budget)
    probes = ranked[1:3] + ranked[:1]
    for name in probes[:gradient_passes]:
        word = name.rsplit("@", 1)[0]
        token_ids = prover.tok.encode(word, add_special_tokens=False)
        if not token_ids:
            continue
        gradients = layer_directions(prover, problem.ids, layers, unembed(prover, token_ids[:1])[0])
        for direction, (layer, vector, _, _) in table.items():
            if direction.rsplit("@", 1)[0] == word:
                gradient = gradients[layer]
                scale = float(np.linalg.norm(gradient) * np.linalg.norm(vector))
                if scale > 0 and np.isfinite(scale):
                    alignments[direction] = float(np.dot(gradient, vector) / scale)
    kept = shortlist(table, activation, alignments, budget)
    results = [dict(name=name, activation=round(activation[name], 3),
                    local_alignment=round(alignments[name], 3) if name in alignments else None)
               for name in kept]
    return {name: table[name] for name in kept}, results


def call_tool(writer, prover, problem, table, gradient_passes, rng, temperature, inspect=None):
    """Require a function call and let Qwen sample its budget argument."""
    prompt = (f"You will assemble a steering program for this Lean theorem:\n{problem.thm}\n\n"
              f"First call {NAME}. Choose how many relevant instructions to keep: 6, 8, or 9. "
              "A smaller budget is more focused. A larger budget gives more alternatives.")
    ids = writer.view([dict(role="user", content=prompt)], think=False, tools=[TOOL]).ids
    prefix = f'<tool_call>\n{{"name":"{NAME}","arguments":{{"budget":'
    ids += writer.tok.encode(prefix, add_special_tokens=False)
    logits = writer.logprobs(writer.prefill(ids))
    choices = []
    for budget in BUDGETS:
        token, = writer.tok.encode(str(budget), add_special_tokens=False)
        choices.append((budget, token, float(logits[token])))
    top = max(score for _, _, score in choices)
    budget, token, _ = rng.choices(choices, [math.exp((score - top) / temperature) for _, _, score in choices])[0]
    allowed, results = (inspect(budget) if inspect else inspect_prompt(prover, problem, table, budget, gradient_passes))
    return allowed, tool_messages(prompt, budget, results), (ids + [token], len(ids))
