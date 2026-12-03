"""Learn from decisive sibling-edit comparisons already checked by Lean."""
import json
import random
from pathlib import Path

from ..instructions.episode import TOOL
from ..model.forward import forward_batch, menu_nll
from ..programs.grade import ARCHIVE_REWARD_VERSION, REWARD_VERSION
from ..setup.log import log
from ..setup.settings import settings
from .rl import Learner, atomic_write, digest_file


def comparisons(records):
    examples = []
    for source, record in records:
        if record.get("policy_mode") in ("whole_program", "program_diff"):
            continue
        reward_start = 0 if record.get("reward_version") in (REWARD_VERSION, ARCHIVE_REWARD_VERSION) else 1
        known = {record["starter"]["code"]: record["starter"]}
        for index, group in enumerate(record["rounds"]):
            parent = known[group["parent"]]
            trials = [trial for trial in group["trials"] if not trial["result"]["error"]]
            known.update((trial["result"]["code"], trial["result"]) for trial in trials)
            good = {i for i, trial in enumerate(trials) if sum(trial["rewards"][reward_start:]) + trial.get("robust_reward", 0.0)
                    > trial.get("noop_penalty", 0.0)}
            if not good or len(good) == len(trials):
                continue
            examples.append(dict(theorem=record["problem"], source=source, state=index + 1,
                                 history=record["instruction_tool"], statement=record["statement"],
                                 parent=parent, edits=[trial["edit"] for trial in trials], good=sorted(good)))
    return examples


def prepare(writer, example, order):
    labels = [chr(65 + i) for i in range(len(order))]
    choices = "\n".join(f"{label}. {example['edits'][index]}" for label, index in zip(labels, order))
    parent = example["parent"]
    prompt = (f"Theorem:\n{example['statement']}\n\nCurrent program:\n{parent['code']}\n\n"
              f"Proof:\n{parent['proof'][:600]}\nLean feedback:\n{parent['lean'][:450]}\n\n"
              f"Choose one legal edit that may open a different proof route. Reply with a letter.\n{choices}")
    messages = [*example["history"], dict(role="user", content=prompt)]
    ids = writer.view(messages, think=False, tools=[TOOL]).ids
    tokens = [writer.tok.encode(label, add_special_tokens=False)[0] for label in labels]
    good = [index in example["good"] for index in order]
    return ids, tokens, good


def policy_report(writer, examples):
    import mlx.core as mx
    import numpy as np

    observations = []
    for example in examples:
        mass, top = [], []
        order = list(range(len(example["edits"])))
        prepared = [prepare(writer, example, order[offset:] + order[:offset]) for offset in order]
        width = max(len(ids) for ids, _, _ in prepared)
        logits = forward_batch(writer.model, [ids + [0] * (width - len(ids)) for ids, _, _ in prepared],
                               positions=[len(ids) - 1 for ids, _, _ in prepared])
        for logits_at_end, (_, tokens, good) in zip(np.array(logits[:, 0].astype(mx.float32)), prepared):
            logp = logits_at_end[tokens]
            probabilities = np.exp(logp - logp.max())
            probabilities /= probabilities.sum()
            mass.append(float(probabilities[good].sum()))
            top.append(bool(good[int(probabilities.argmax())]))
        observations.append(dict(theorem=example["theorem"], source=example["source"], state=example["state"],
                                 preferred_probability=sum(mass) / len(mass), top_choice_rate=sum(top) / len(top)))
    return dict(states=len(observations),
                preferred_probability=sum(row["preferred_probability"] for row in observations) / len(observations),
                top_choice_rate=sum(row["top_choice_rate"] for row in observations) / len(observations),
                observations=observations)


def cli(parser):
    parser.add_argument("--episodes", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--writer", required=True)
    parser.add_argument("--holdout", required=True)
    parser.add_argument("--updates", type=int, default=3)


def main(argv=None):
    from ..model.live import Live

    config, args = settings(argv, extra=cli)
    paths = sorted(args.episodes.glob("[0-9]*.json"))
    states = comparisons((path.name, json.loads(path.read_text())) for path in paths)
    practice = [row for row in states if row["theorem"] != args.holdout]
    holdout = [row for row in states if row["theorem"] == args.holdout]
    if min(len(practice), len(holdout), args.updates) < 1:
        raise ValueError("Replay needs checked winning and losing siblings on both sides of a theorem split")
    args.out.mkdir(parents=True, exist_ok=True)
    record = dict(starting_adapter=digest_file(Path(args.writer) / "adapters.safetensors"),
                  holdout=args.holdout, practice_states=len(practice), holdout_states=len(holdout), updates=[])
    writer = Live(config["model_path"], args.writer)
    learner = Learner(writer, dict(learning_rate=1e-5, clip=1.0, gradient_batch=1))
    log(f"Replaying {len(practice)} checked comparisons with {len(holdout)} held-out comparison(s)")
    record["before"] = policy_report(writer, holdout)
    result = args.out / "comparison.json"
    atomic_write(result, json.dumps(record, indent=2))
    rng = random.Random(81)
    schedule = rng.sample(practice, len(practice))
    for update in range(args.updates):
        batch = [schedule[(update * 3 + i) % len(schedule)] for i in range(min(3, len(schedule)))]
        items = []
        for row in batch:
            order = rng.sample(range(len(row["edits"])), len(row["edits"]))
            ids, legal, good = prepare(writer, row, order)
            weights = [1.0 / sum(good) if flag else 0.0 for flag in good]
            items.append((ids, legal, weights))
        norm = learner.step(items, menu_nll)
        learner.save(str(args.out / "checkpoints" / str(update + 1)), args.writer)
        record["updates"].append(dict(update=update + 1, gradient_norm=norm,
                                      comparisons=[(s["source"], s["state"]) for s in batch]))
        atomic_write(result, json.dumps(record, indent=2))
        log(f"Saved replay checkpoint {update + 1}; gradient {norm:.3g}")
    record["after"] = policy_report(writer, holdout)
    atomic_write(result, json.dumps(record, indent=2))
    log("Finished replay diagnostic")


if __name__ == "__main__":
    main()
