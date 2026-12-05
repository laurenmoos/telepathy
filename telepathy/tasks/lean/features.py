"""Extract activation directions from Lean theorem prompts."""

from itertools import zip_longest

import numpy as np

from ...instructions.features import contrast_feature, fit_directions
from ...instructions.read import gather
from .spans import statement_spans


def discover_theorem(prover, problem, proof_token_ids, layers, count):
    initial = len(problem.ids)
    reply = list(proof_token_ids)[:96]
    prompt_slots = np.linspace(problem.first, initial - 1, min(16, initial - problem.first), dtype=int)
    proof_slots = np.linspace(initial, initial + len(reply) - 1, min(16, len(reply)), dtype=int)
    slots = [*map(int, prompt_slots), *map(int, proof_slots)]
    states, _ = gather(prover, problem.ids + reply, layers, slots)
    table, activations = {}, {}
    for layer in layers:
        directions = fit_directions(states[layer], layer, count)
        table.update(directions)
        recent = states[layer][-max(1, len(proof_slots) or min(8, len(prompt_slots))):]
        for name, (_, vector, mean, spread) in directions.items():
            projections = np.clip((recent @ vector - mean) / spread, -6.0, 6.0)
            activations[name] = float(np.mean(projections))
    if len(table) < 3:
        raise ValueError(f"Too few usable activation features for {problem.name}")
    return table, activations


def discover_spans(prover, problem, layers, max_spans):
    """Contrast each Lean source span against the rest of the theorem in one prefill."""
    spans = statement_spans(problem.thm)
    if not spans:
        raise ValueError(f"Lean returned no source spans for {problem.name}")
    offsets = problem.v.offsets
    start = problem.v.text.index(problem.thm, offsets[problem.first][0])
    stop = start + max(end for _, _, end in spans)
    positions = [i for i, (left, right) in enumerate(offsets) if left < stop and start < right and left < right]
    token_spans = {}
    for kind, left, right in spans:
        mask = tuple(offsets[i][0] < start + right and start + left < offsets[i][1] for i in positions)
        if any(mask) and not all(mask):
            source = " ".join(problem.thm[left:right].split())
            token_spans.setdefault(mask, f"{kind}: {source}")
            if len(token_spans) == max_spans:
                break
    if not token_spans:
        raise ValueError(f"No usable source spans mapped to Qwen tokens for {problem.name}")

    states, _ = gather(prover, problem.ids, layers, positions)
    by_layer, labels = [], {}
    for layer in layers:
        vectors = {}
        hidden = states[layer]
        for index, (positions_in_span, label) in enumerate(token_spans.items()):
            mask = np.asarray(positions_in_span, dtype=bool)
            delta = hidden[mask].mean(axis=0) - hidden[~mask].mean(axis=0)
            feature = contrast_feature(hidden, delta, layer)
            if feature is None:
                continue
            name = f"feature_{layer:02d}_{index:02d}@{layer}"
            vectors[name] = feature
            labels[name] = label
        by_layer.append(vectors)
    table = {name: vectors[name] for row in zip_longest(*by_layer)
             for vectors, name in zip(by_layer, row) if name is not None}
    return table, {name: labels[name] for name in table}
