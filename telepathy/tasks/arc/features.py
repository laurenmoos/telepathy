"""Extract activation directions from grid roles in ARC prompts."""

from itertools import zip_longest
from json import JSONDecoder
import re

import numpy as np

from ...instructions.features import contrast_feature
from ...instructions.read import gather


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
