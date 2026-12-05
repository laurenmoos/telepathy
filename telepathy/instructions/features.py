"""Extract directions from task-local residual activations."""

from itertools import zip_longest
from json import JSONDecoder
import re

import numpy as np

from ..tasks.lean.spans import statement_spans
from .read import gather

FEATURE_VERSION = 2
SPAN_FEATURE_VERSION = 5
GRID_ROLE_FEATURE_VERSION = 3


def fit_directions(states, layer, count):
    center = states.mean(axis=0)
    x = states - center
    eigenvalues, basis = np.linalg.eigh(x @ x.T)
    table = {}
    for j in np.argsort(eigenvalues)[::-1][:count]:
        if eigenvalues[j] <= 1e-6:
            break
        direction = x.T @ basis[:, j]
        direction /= np.linalg.norm(direction)
        direction *= np.sign(direction[np.argmax(np.abs(direction))])
        spread = (x @ direction).std()
        if spread > 1e-6:
            name = f"feature_{layer:02d}_{len(table):02d}@{layer}"
            table[name] = (layer, direction.astype(np.float32), float(center @ direction), float(spread))
    return table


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


def contrast_feature(hidden, delta, layer):
    norm = np.linalg.norm(delta)
    if not np.isfinite(norm) or norm <= 1e-6:
        return None
    direction = (delta / norm).astype(np.float32)
    projected = hidden @ direction
    spread = float(projected.std())
    if not np.isfinite(spread) or spread <= 1e-6:
        return None
    return layer, direction, float(projected.mean()), spread


def grid_role_samples(prover, problem, layers, max_spans):
    """Collect visible grid activations once and form the original role contrasts."""
    statement = problem.statement
    offsets = problem.v.offsets
    start = problem.v.text.index(statement, offsets[problem.first][0])
    test_start = statement.index('"test":')
    decode = JSONDecoder().raw_decode
    groups = {"input": [], "output": [], "test": []}
    for match in re.finditer(r'"(input|output)":', statement):
        role = "test" if match.start() > test_start else match[1]
        left = match.end()
        _, right = decode(statement, left)
        positions = tuple(i for i, (lo, hi) in enumerate(offsets)
                          if lo < hi and lo < start + right and start + left < hi)
        if not positions:
            raise ValueError(f"Could not map an ARC {role} grid to tokens for {problem.name}")
        groups[role].append(positions)

    slots = sorted({i for grids in groups.values() for grid in grids for i in grid})
    slot_index = {position: i for i, position in enumerate(slots)}
    states, _ = gather(prover, problem.ids, layers, slots)
    for layer in layers:
        hidden = states[layer]
        means = {role: np.stack([hidden[[slot_index[i] for i in grid]].mean(axis=0) for grid in grids])
                 for role, grids in groups.items() if grids}
        pairs = means["output"] - means["input"]
        contrasts = [("Demonstration outputs vs paired inputs", pairs.mean(axis=0))]
        if "test" in means:
            contrasts.append(("Test inputs vs demonstration inputs", means["test"].mean(axis=0) - means["input"].mean(axis=0)))
        if len(pairs) > 1:
            contrasts.extend((f"Demonstration {i} output vs its input", delta)
                             for i, delta in enumerate(pairs, 1))
        yield layer, hidden, contrasts[:max_spans]


def discover_grid_roles(prover, problem, layers, max_spans, *, control_rng=None):
    """Contrast activation means over visible ARC grids, weighting each grid equally."""
    by_layer, labels = [], {}
    for layer, hidden, contrasts in grid_role_samples(prover, problem, layers, max_spans):
        vectors = {}
        for index, (label, delta) in enumerate(contrasts):
            feature = contrast_feature(hidden, delta, layer)
            if feature is None:
                continue
            if control_rng is not None:
                for _ in range(32):
                    feature = contrast_feature(hidden, control_rng.standard_normal(delta.shape), layer)
                    if feature is not None:
                        break
                if feature is None:
                    raise ValueError(f"Could not calibrate a random instruction at layer {layer}")
            name = f"feature_{layer:02d}_{index:02d}@{layer}"
            vectors[name] = feature
            labels[name] = label
        by_layer.append(vectors)
    table = {name: vectors[name] for row in zip_longest(*by_layer)
             for vectors, name in zip(by_layer, row) if name is not None}
    return table, {name: labels[name] for name in table}


def discover_grid_role_panel(prover, problems, layers, max_spans):
    """Pool the same role contrasts across puzzles before fitting one shared bank."""
    samples = {layer: [] for layer in layers}
    for problem in problems:
        for layer, hidden, contrasts in grid_role_samples(prover, problem, layers, max_spans):
            samples[layer].append((hidden, contrasts))

    by_layer, labels = [], {}
    for layer, layer_samples in samples.items():
        vectors = {}
        for index in range(max_spans):
            group = [contrasts[index] for _, contrasts in layer_samples if index < len(contrasts)]
            if not group:
                break
            delta = np.mean([value for _, value in group], axis=0)
            norm = np.linalg.norm(delta)
            if not np.isfinite(norm) or norm <= 1e-6:
                continue
            direction = (delta / norm).astype(np.float32)
            projections = [hidden @ direction for hidden, _ in layer_samples]
            means = [float(values.mean()) for values in projections]
            center = float(np.mean(means))
            spread = float(np.sqrt(np.mean([
                float(values.var()) + (mean - center) ** 2 for values, mean in zip(projections, means, strict=True)
            ])))
            if not np.isfinite(spread) or spread <= 1e-6:
                continue
            name = f"feature_{layer:02d}_{index:02d}@{layer}"
            vectors[name] = (layer, direction, center, spread)
            labels[name] = group[0][0]
        by_layer.append(vectors)
    table = {name: vectors[name] for row in zip_longest(*by_layer)
             for vectors, name in zip(by_layer, row) if name is not None}
    return table, {name: labels[name] for name in table}
