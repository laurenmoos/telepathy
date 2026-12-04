"""Persist theorem-local activation directions and build the prover prompt."""
import json
import os
from pathlib import Path

import numpy as np

from ..programs.tokens import SUFFIX
from ..tasks.lean import task as lean

def view_of(live, statement, *, prompt_template=lean.TASK_PROMPT, reply_prefix=SUFFIX):
    """The task prompt with thinking off, up to "```lean\\n", as a View; and the problem's first position."""
    task_prompt, part = lean.prompt(statement, template=prompt_template)
    return prompt_view(live, task_prompt, part, reply_prefix)


def prompt_view(live, task_prompt, part, reply_prefix):
    from ..model.live import View

    text = live.tok.apply_chat_template([{"role": "user", "content": task_prompt}], tokenize=False,
                                        add_generation_prompt=True, enable_thinking=False) + reply_prefix
    enc = live.tok(text, return_offsets_mapping=True, add_special_tokens=False)
    v = View(text, enc["input_ids"], enc["offset_mapping"])
    return v, v.position_of(text.index(part))


def atomic_archive(path, arrays):
    pending = path.with_suffix(".tmp")
    with pending.open("wb") as stream:
        np.savez(stream, **arrays)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(pending, path)


def save_table(table, path, *, labels=None):
    arrays = {name: values[1] for name, values in table.items()}
    arrays["__metadata__"] = np.array(json.dumps({k: [v[0], v[2], v[3]] for k, v in table.items()}))
    if labels:
        arrays["__labels__"] = np.array(json.dumps(labels, ensure_ascii=False))
    atomic_archive(Path(path), arrays)


def load_table(path, *, with_labels=False):
    path = Path(path)
    with np.load(path) as archive:
        if "__metadata__" in archive.files:
            meta = json.loads(archive["__metadata__"].item())
        else:
            with path.with_suffix(".json").open() as stream:
                meta = json.load(stream)
        table = {k: (m[0], archive[k], m[1], m[2]) for k, m in meta.items()}
        if with_labels:
            labels = json.loads(archive["__labels__"].item()) if "__labels__" in archive.files else {}
            return table, labels
        return table
