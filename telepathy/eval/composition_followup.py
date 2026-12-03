"""Compare a read-triggered write with a reply-only write on saved pilot cases."""
import json
import re
from pathlib import Path

from ..finetune.rl import CAP, Problem, atomic_write, digest_file, family_of, rollout_row
from ..finetune.verify import check_many
from ..instructions.table import load_table
from ..programs.stream import generate_many
from ..setup.log import log
from ..setup.settings import settings


def followup_programs(first, second, amount):
    start = f"write({first!r}, {amount!r})\n"
    reply = start + f"write({second!r}, [{amount!r} if r else 0.0 for r in in_reply])"
    gated = start + f"signal = read({first!r})\n" + (
        f"write({second!r}, [{amount!r} if r and x > 0.0 else 0.0 for r, x in zip(in_reply, signal)])")
    return reply, gated


def verify_variants(cases):
    """Reuse known verdicts and batch distinct new proof texts across theorems."""
    known, pending = {}, {}
    for case in cases:
        for row in case["controls"].values():
            if row["proof"] and not row["error"]:
                known[case["problem"], row["proof"]] = (row["passed"], row["lean"])
        for row in case["arms"].values():
            key = case["problem"], row["proof"]
            if row["proof"] and not row["error"] and key not in known:
                pending[key] = case["statement"]
    keys = {key: str(i) for i, key in enumerate(pending)}
    verdicts = check_many([(keys[name, proof], statement, proof) for (name, proof), statement in pending.items()])
    for (name, proof), key in keys.items():
        known[name, proof] = verdicts[key]
    for case in cases:
        for row in case["arms"].values():
            passed, message = (known.get((case["problem"], row["proof"]), (False, ""))
                               if not row["error"] else (False, ""))
            row.update(passed=passed, lean=message[:1000],
                       family=family_of(row["proof"], case["statement"]) if passed else ())
    return len(pending)


def cli(parser):
    parser.add_argument("--pilot", default="runs/composition-pilot")
    parser.add_argument("--out", default="runs/composition-followup")
    parser.add_argument("--prover", default="runs/ft_lean/step-250")
    parser.add_argument("--table", default="runs/steering/table.npz")


def main(argv=None):
    cfg, args = settings(argv, extra=cli)
    source, out, bank = Path(args.pilot), Path(args.out), Path(args.table)
    pilot = json.loads((source / "manifest.json").read_text())
    expected = dict(model=cfg["model_path"], table=digest_file(bank),
                    prover=digest_file(Path(args.prover) / "adapters.safetensors"),
                    prover_config=digest_file(Path(args.prover) / "adapter_config.json"))
    if bank.with_suffix(".json").exists():
        expected["table_metadata"] = digest_file(bank.with_suffix(".json"))
    if any(pilot.get(key) != value for key, value in expected.items()):
        raise ValueError("The prover or instruction table differs from the saved controls")
    table = load_table(bank)
    selected = []
    for index, case in enumerate(pilot["cases"], 1):
        words = [name.rsplit("@", 1)[0] for name in case["writes"]]
        if any(word in {"at", "only"} or re.fullmatch(r"h\d+", word) for word in words):
            continue
        saved = source / f"{index:03d}.json"
        selected.append((index, case, saved))
    if not selected:
        raise ValueError("The pilot has no eligible instruction pairs")
    spec = dict(pilot=digest_file(source / "manifest.json"), threshold=0.0,
                controls={str(index): digest_file(saved) for index, _, saved in selected})
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "manifest.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != spec:
            raise ValueError("Follow-up inputs changed; choose a new output directory")
    else:
        atomic_write(manifest, json.dumps(spec, indent=2))
    summary_path = out / "summary.json"
    if summary_path.exists():
        log(summary_path.read_text())
        return

    from ..model.live import Live

    log(f"Conditional pilot: {len(selected)} theorems, two new variants each, one Lean batch")
    cases, prover = [], None
    for index, case, saved in selected:
        pending = out / f"{index:03d}.json"
        if pending.exists():
            result = json.loads(pending.read_text())
        else:
            if prover is None:
                prover = Live(cfg["model_path"], args.prover)
                prover.model.freeze()
                prover.model.eval()
            pr = Problem(prover, *case["entry"])
            names = case["writes"]
            codes = followup_programs(*names, pilot["amount"])
            audits = [{}, {}]
            outputs = generate_many(prover, pr.ids, codes, {name: table[name] for name in names},
                                    pr.first, pilot["max_tokens"], cap=CAP, audits=audits)
            rows = [dict(rollout_row(pr, code, code, text, errors, stats),
                         second_write_fired=line in audit.get("writes", ()))
                    for code, (text, errors, stats), audit, line in zip(codes, outputs, audits, (2, 3))]
            result = dict(problem=pr.name, statement=pr.thm, instructions=names,
                          controls=json.loads(saved.read_text())["arms"],
                          arms=dict(zip(("reply_only", "gated"), rows)))
            atomic_write(pending, json.dumps(result, indent=2))
        cases.append(result)
        log(f"Generated or restored {len(cases)}/{len(selected)} cases")
    checks = verify_variants(cases)
    summary = dict(theorems=len(cases), new_attempts=2 * len(cases), new_lean_checks=checks,
                   second_write_fired={arm: sum(row["arms"][arm]["second_write_fired"] for row in cases)
                                       for arm in ("reply_only", "gated")},
                   solved={arm: sum((case["arms"] | case["controls"])[arm]["passed"] for case in cases)
                           for arm in ("plain", "first", "second", "joint", "reply_only", "gated")})
    summary["gated_new_signatures"] = sum(
        case["arms"]["gated"]["passed"] and list(case["arms"]["gated"]["family"]) not in
        [list(row["family"]) for row in [*case["controls"].values(), case["arms"]["reply_only"]] if row["passed"]]
        for case in cases)
    atomic_write(out / "results.json", json.dumps(cases, indent=2) + "\n")
    atomic_write(summary_path, json.dumps(summary, indent=2) + "\n")
    log(json.dumps(summary))


if __name__ == "__main__":
    main()
