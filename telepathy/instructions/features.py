"""Task-independent activation direction fitting."""

import numpy as np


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
