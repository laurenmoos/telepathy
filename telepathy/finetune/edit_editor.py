"""Benchmark and fine-tune requested SEARCH/REPLACE edits without a prover."""
import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import random

from .program_search import DIFF_PREFIX, apply_diff, submitted_program


@dataclass(frozen=True)
class EditCase:
    kind: str
    parent: str
    request: str
    expected: str
    patch: str
    bank: dict


def edit_cases(split):
    """Small deterministic benchmark with disjoint programs and feature names."""
    indices = {"train": range(24), "test": range(24, 26)}[split]
    cases = []
    for i in indices:
        a, b, c = (f"feature_{i:02d}_{j}" for j in range(3))
        bank = {a: (6,), b: (12,), c: (18,)}
        strength = 0.25 * (1 + i % 7)
        first, second, third = (f"write({name!r}, {value})" for name, value in
                                ((a, strength), (b, 0.5), (c, -0.5)))
        parent = "\n".join((first, second, third) if i % 2 else (first, third, second))
        edits = []
        for target, anchor, value in ((a, first, -strength), (b, second, 0.25 + strength)):
            extra = -value
            edits.extend([
                ("replace", f"Set the write to {target} to {value}.",
                 anchor, f"write({target!r}, {value})"),
                ("insert", f"Immediately after the write to {target}, add a second write to {target} "
                 f"with strength {extra}.", anchor, f"{anchor}\nwrite({target!r}, {extra})"),
                ("delete", f"Remove the write to {target}.", anchor, ""),
                ("read", f"Replace the write to {c} with a write of {value} times each value read from {target}.",
                 third, f"write({c!r}, [{value} * x for x in read({target!r})])"),
            ])
        for kind, request, old, new in edits:
            expected = "\n".join(new if line == old else line for line in parent.splitlines()
                                 if line != old or new)
            replacement = f"{new}\n" if new else ""
            patch = f"{DIFF_PREFIX}{old}\n=======\n{replacement}>>>>>>> REPLACE"
            cases.append(EditCase(kind, parent, request, expected, patch, bank))
    return cases


def grade_edit(case, patch):
    """Check exact canonical source, allowing cosmetic Python formatting differences."""
    actual = apply_diff(case.parent, patch, case.bank)
    if actual is None:
        return "invalid"
    return "correct" if actual == submitted_program(case.expected, case.bank) else "target_mismatch"


def prompt_ids(writer, case):
    features = ", ".join(f"{name} (layer {entry[0]})" for name, entry in case.bank.items())
    prompt = (f"Current Python program:\n{case.parent}\nFeatures: {features}.\n"
              f"Requested edit: {case.request}\n"
              "Leave unrelated code alone. Return only SEARCH/REPLACE blocks. "
              "Copy each SEARCH span exactly from the current program; an empty REPLACE deletes it. "
              "Example format:\n<<<<<<< SEARCH\nold line\n=======\nnew line\n>>>>>>> REPLACE")
    return writer.view([{"role": "user", "content": prompt}], think=False).ids + writer.tok.encode(
        DIFF_PREFIX, add_special_tokens=False)


def evaluate(writer, cases):
    rows = []
    for case in cases:
        (text, _), = writer.generate_batch([prompt_ids(writer, case)], 160, 0)
        reply = DIFF_PREFIX + text
        rows.append(dict(kind=case.kind, request=case.request, parent=case.parent, expected=case.expected,
                         reply=reply, outcome=grade_edit(case, reply)))
    return dict(counts=dict(Counter(row["outcome"] for row in rows)), cases=rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="mlx-community/Qwen3-8B-4bit")
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if args.steps < 0:
        parser.error("--steps must be nonnegative")

    import mlx.core as mx
    from ..model.live import Live
    from .rl import Learner, atomic_write

    args.out.mkdir(parents=True, exist_ok=False)
    mx.random.seed(args.seed)
    writer = Live(args.model, str(args.adapter))
    writer.model.eval()
    held_out = edit_cases("test")
    before = evaluate(writer, held_out)
    atomic_write(args.out / "before.json", json.dumps(before, indent=2) + "\n")
    print("Before:", before["counts"], flush=True)
    if args.steps:
        train = edit_cases("train")
        learner = Learner(writer, dict(gradient_batch=1, learning_rate=1e-5, clip=1.0))
        rng = random.Random(args.seed)
        for step in range(1, args.steps + 1):
            items = []
            for case in rng.sample(train, 4):
                prompt = prompt_ids(writer, case)
                target = writer.tok.encode(case.patch[len(DIFF_PREFIX):] + "<|im_end|>", add_special_tokens=False)
                items.append((prompt + target, len(prompt), 1.0))
            learner.step(items)
            if step % 4 == 0 or step == args.steps:
                print(f"Editor updates: {step}/{args.steps}", flush=True)
        learner.save(str(args.out), str(args.adapter))
        writer.model.eval()
        after = evaluate(writer, held_out)
        atomic_write(args.out / "after.json", json.dumps(after, indent=2) + "\n")
        print("After:", after["counts"], flush=True)


if __name__ == "__main__":
    main()
