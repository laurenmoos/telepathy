"""Compare saved successful steering attempts with one matched unsteered attempt."""
import json
from pathlib import Path

from ..finetune.rl import Problem, a_and_b, atomic_write, digest_file, family_of, run_proof
from ..finetune.verify import check_many
from ..instructions.table import load_table
from ..programs.tokens import pairs, split_pairs
from ..setup.log import log
from ..setup.settings import settings


def summarize(cases):
    totals = dict(setups=len(cases), successful_steered_attempts=sum(c["successful_attempts"] for c in cases),
                  plain_passed=0, same_proof_text=0, same_verified_signature_only=0,
                  new_verified_signature_with_plain_pass=0, plain_failed_steered_passed=0)
    for case in cases:
        plain = case["plain"]
        if not plain["passed"]:
            totals["plain_failed_steered_passed"] += 1
            continue
        totals["plain_passed"] += 1
        proofs, statement = case["steered_proofs"], case["statement"]
        family = family_of(plain["proof"], statement)
        if any(family_of(proof, statement) != family for proof in proofs):
            totals["new_verified_signature_with_plain_pass"] += 1
        elif any(proof != plain["proof"] for proof in proofs):
            totals["same_verified_signature_only"] += 1
        else:
            totals["same_proof_text"] += 1
    return totals


def cli(parser):
    parser.add_argument("--run", default="runs/steering")
    parser.add_argument("--prover", default="runs/ft_lean/step-250")
    parser.add_argument("--out", default="runs/baseline-audit")
    parser.add_argument("--through-step", type=int, required=True)
    parser.add_argument("--proof-tokens", type=int, required=True)


def main(argv=None):
    cfg, args = settings(argv, extra=cli)
    root, out = Path(args.run), Path(args.out)
    run = json.loads((root / "manifest.json").read_text())
    provenance = dict(model=cfg["model_path"],
                      prover_digest=digest_file(Path(args.prover) / "adapters.safetensors"),
                      prover_config_digest=digest_file(Path(args.prover) / "adapter_config.json"))
    if any(run[key] != value for key, value in provenance.items()) or cfg["ftlean"] != run["lean_data"]:
        raise ValueError("Prover or dataset settings differ from the original training run")
    for path, digest in run["data_digest"].items():
        if digest_file(path) != digest:
            raise ValueError(f"Training data changed: {path}")
    if args.through_step > json.loads((root / "state.json").read_text())["step"] or args.proof_tokens < 1:
        raise ValueError("Choose a completed update and a positive token limit")
    table = load_table(root / "table.npz")
    split = run["split"]
    words = {name.rsplit("@", 1)[0] for name in table}
    _, training = split_pairs(pairs(cfg["ftlean"], 100000, seed=split["seed"]), split["construction_theorems"])
    entries = {entry[0]: entry for row in training if (entry := a_and_b(row, words))}
    groups = {}
    with (root / "samples.jsonl").open() as saved:
        for line in saved:
            row = json.loads(line)
            if row["step"] <= args.through_step and row["passed"] and not row["error"]:
                groups.setdefault((row["problem"], row["stage"] == "continuation"), []).append(row)
    if not groups:
        raise ValueError("No verified steering attempts in this snapshot")
    spec = dict(provenance, through_step=args.through_step, proof_tokens=args.proof_tokens,
                groups=[dict(problem=name, continuation=continuation, rows=rows)
                        for (name, continuation), rows in sorted(groups.items())])
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != spec:
        raise ValueError("Audit inputs changed; choose a new output directory")
    if not manifest.exists():
        atomic_write(manifest, json.dumps(spec, indent=2))
    log(f"Comparing {len(groups)} saved successful setups through update {args.through_step}")

    from ..model.live import Live

    cases, prover = [], None
    for index, group in enumerate(spec["groups"], 1):
        path = out / f"{index:03d}.json"
        if path.exists():
            case = json.loads(path.read_text())
        else:
            if prover is None:
                prover = Live(cfg["model_path"], args.prover)
                prover.model.freeze()
                prover.model.eval()
            pr = Problem(prover, *entries[group["problem"]], continuation=group["continuation"])
            proofs = list(dict.fromkeys(row["proof"] for row in group["rows"]))
            if group["continuation"] and (not pr.prefix or any(not p.startswith(pr.prefix) for p in proofs)):
                raise ValueError(f"Could not reconstruct the original proof prefix for {pr.name}")
            plain = run_proof(prover, pr, {}, None, args.proof_tokens)
            case = dict(problem=pr.name, statement=pr.thm, prefix=pr.prefix, plain=plain,
                        steered_proofs=proofs, successful_attempts=len(group["rows"]))
            atomic_write(path, json.dumps(case, indent=2))
        cases.append(case)
        log(f"Generated or restored unsteered proof {index}/{len(groups)}")
    checks = check_many([(str(i), case["statement"], case["plain"]["proof"]) for i, case in enumerate(cases)
                         if case["plain"]["proof"] and not case["plain"]["error"]])
    for i, case in enumerate(cases):
        ok, message = checks.get(str(i), (False, "No proof"))
        case["plain"].update(passed=ok, lean=message[:1000])
    summary = summarize(cases)
    atomic_write(out / "results.json", json.dumps(cases, indent=2) + "\n")
    atomic_write(out / "summary.json", json.dumps(summary, indent=2) + "\n")
    log(json.dumps(summary))


if __name__ == "__main__":
    main()
