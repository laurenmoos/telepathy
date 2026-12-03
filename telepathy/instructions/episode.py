"""Select a small steering instruction set from a frozen prover's prompt pass."""
import json
import math

from ..programs.grade import HYP, SYNTAX

NAME = "select_instructions"
BUDGETS = (6, 8, 9)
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


def call_tool(writer, problem, rng, temperature, inspect):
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
    allowed, results = inspect(budget)
    return allowed, tool_messages(prompt, budget, results), (ids + [token], len(ids))
