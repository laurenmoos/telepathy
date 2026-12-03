"""Fit unlabeled directions to one theorem's residual activations."""

import numpy as np

from .read import gather

FEATURE_VERSION = 2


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
