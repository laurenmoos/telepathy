"""Named directions learned from recurring tactic and lemma usage."""
import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np

from ..setup.log import log
from ..programs.tokens import SUFFIX
from ..tasks.lean import task as lean

def view_of(live, statement):
    """The task prompt with thinking off, up to "```lean\\n", as a View; and the problem's first position."""
    from ..model.live import View
    task_prompt, part = lean.prompt(statement)
    text = live.tok.apply_chat_template([{"role": "user", "content": task_prompt}], tokenize=False,
                                        add_generation_prompt=True, enable_thinking=False) + SUFFIX
    enc = live.tok(text, return_offsets_mapping=True, add_special_tokens=False)
    v = View(text, enc["input_ids"], enc["offset_mapping"])
    return v, v.position_of(text.index(part))


def contexts(proof, words):
    """Return the first position at which each named tactic or lemma appears."""
    positions = {}
    for m in re.finditer(r"[A-Za-z_][A-Za-z_0-9'.!?]*", proof):
        if m[0] in words:
            positions.setdefault(m[0], m.start())
    return positions


def proof_contribution(live, statement, proof, words, layers):
    from .jlens import layer_directions, unembed
    from .read import gather

    view, first = view_of(live, statement)
    states, _ = gather(live, view.ids, layers, range(first, len(view.ids)))
    directions = {}
    for word, pos in contexts(proof, words).items():
        target = live.tok.encode(word, add_special_tokens=False)
        if not target:
            continue
        ids = view.ids + live.tok.encode(proof[:pos], add_special_tokens=False)
        target_vector = unembed(live, target[:1])[0]
        for layer, gradient in layer_directions(live, ids, layers, target_vector).items():
            magnitude = np.linalg.norm(gradient)
            if magnitude > 0:
                directions[f"{word}@{layer}"] = gradient / magnitude
    return states, directions


def atomic_archive(path, arrays):
    pending = path.with_suffix(".tmp")
    with pending.open("wb") as stream:
        np.savez(stream, **arrays)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(pending, path)


def proof_fingerprint(statement, proof, words, layers):
    payload = json.dumps([1, statement, proof, sorted(words), list(layers)], ensure_ascii=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def read_contribution(path, fingerprint):
    with np.load(path) as saved:
        if saved["fingerprint"].item() != fingerprint:
            raise ValueError(f"Instruction checkpoint does not match its proof: {path}")
        states = {int(k[2:]): saved[k] for k in saved.files if k.startswith("s_")}
        directions = {k[2:]: saved[k] for k in saved.files if k.startswith("d_")}
    return states, directions


def build_table(live, items, words, layers, min_theorems=2, checkpoint_dir=None):
    """Average gradients, saving each proof's contribution before starting the next."""
    checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir is not None else None
    if checkpoint_dir is not None:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
    sums, xs, support = {}, {layer: [] for layer in layers}, {}
    reused = 0
    for index, (statement, proof) in enumerate(items, 1):
        path = checkpoint_dir / f"{index:05d}.npz" if checkpoint_dir is not None else None
        fingerprint = proof_fingerprint(statement, proof, words, layers)
        if path is not None and path.exists():
            states, directions = read_contribution(path, fingerprint)
            reused += 1
        else:
            states, directions = proof_contribution(live, statement, proof, words, layers)
            if path is not None:
                arrays = {"fingerprint": np.array(fingerprint)}
                arrays.update({f"s_{layer}": state for layer, state in states.items()})
                arrays.update({f"d_{name}": direction for name, direction in directions.items()})
                atomic_archive(path, arrays)
        for layer, state in states.items():
            xs[layer].append(state)
        for name, direction in directions.items():
            word, _ = name.rsplit("@", 1)
            support.setdefault(word, set()).add(statement)
            sums[name] = sums.get(name, 0) + direction
        if index % 4 == 0 or index == len(items):
            suffix = f" ({reused} restored)" if reused else ""
            log(f"Instruction discovery: {index}/{len(items)} proofs{suffix}")

    table = {}
    for layer in layers:
        names, vectors = [], []
        for name, direction in sums.items():
            word, number = name.rsplit("@", 1)
            norm = np.linalg.norm(direction)
            if int(number) == layer and len(support[word]) >= min_theorems and norm > 0:
                names.append(name)
                vectors.append((direction / norm).astype(np.float32))
        if not vectors:
            continue
        x = np.concatenate(xs[layer]) @ np.column_stack(vectors)
        for name, direction, mean, spread in zip(names, vectors, x.mean(0), x.std(0)):
            table[name] = (layer, direction, float(mean), max(float(spread), 1e-6))
    return table


def instructions_text(table):
    return "Available instructions: " + ", ".join(sorted(table))


def save_table(table, path):
    arrays = {name: values[1] for name, values in table.items()}
    arrays["__metadata__"] = np.array(json.dumps({k: [v[0], v[2], v[3]] for k, v in table.items()}))
    atomic_archive(Path(path), arrays)


def load_table(path):
    path = Path(path)
    with np.load(path) as archive:
        if "__metadata__" in archive.files:
            meta = json.loads(archive["__metadata__"].item())
        else:
            with path.with_suffix(".json").open() as stream:
                meta = json.load(stream)
        return {k: (m[0], archive[k], m[1], m[2]) for k, m in meta.items()}
