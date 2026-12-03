"""Matched comparison of two steering writes, alone and together."""
import json
import time
from pathlib import Path

from ..finetune.rl import CAP, Problem, a_and_b, atomic_write, digest_file, family_of, rollout_row
from ..finetune.verify import check_many
from ..instructions.table import contexts, load_table
from ..programs.stream import generate_many
from ..programs.tokens import pairs, split_pairs
from ..setup.log import log
from ..setup.settings import settings

VARIANTS = ("plain", "first", "second", "joint")


def choose_writes(entry, table):
    """Pick two known instruction names before generating any proof."""
    _, _, proof_a, proof_b = entry
    by_word = {}
    for name, (layer, _, _, _) in table.items():
        word = name.rsplit("@", 1)[0]
        by_word.setdefault(word, []).append((layer, name))
    words = list(dict.fromkeys([*contexts(proof_b, by_word), *contexts(proof_a, by_word)]))
    if len(words) < 2:
        return None
    return min(by_word[words[0]])[1], max(by_word[words[1]])[1]


def run_case(prover, entry, names, table, limit, amount=2.0):
    """Batch all four arms and send each distinct complete proof text to Lean once."""
    pr = Problem(prover, *entry)
    bank = {name: table[name] for name in names}
    first, second = [f"write({name!r}, {amount!r})" for name in names]
    codes = [None, first, second, f"{first}\n{second}"]
    started = time.monotonic()
    outputs = generate_many(prover, pr.ids, codes, bank, pr.first, limit, cap=CAP)
    gpu_seconds = time.monotonic() - started
    rows = [rollout_row(pr, code, code, output, errors, stats)
            for code, (output, errors, stats) in zip(codes, outputs)]
    distinct = list(dict.fromkeys(row["proof"] for row in rows if row["proof"] and not row["error"]))
    proof_keys = {proof: str(i) for i, proof in enumerate(distinct)}
    started = time.monotonic()
    verdicts = check_many([(key, pr.thm, proof) for proof, key in proof_keys.items()])
    lean_seconds = time.monotonic() - started
    for row in rows:
        key = proof_keys.get(row["proof"]) if not row["error"] else None
        passed, message = verdicts.get(key, (False, ""))
        row.update(passed=passed, lean=message[:1000],
                   family=family_of(row["proof"], pr.thm) if passed else ())
    return dict(problem=pr.name, instructions=names, arms=dict(zip(VARIANTS, rows)),
                lean_checks=len(distinct), gpu_seconds=gpu_seconds, lean_seconds=lean_seconds)


def summarize(results):
    solved = dict.fromkeys(VARIANTS, 0)
    new_family = unique_solution = both_singles_pass = regressions = 0
    tokens = errors = 0
    for case in results:
        arms = case["arms"]
        for key, row in arms.items():
            solved[key] += row["passed"]
            tokens += row["proof_tokens"]
            errors += bool(row["error"])
        joint = arms["joint"]
        controls = {tuple(arms[k]["family"]) for k in VARIANTS[:-1] if arms[k]["passed"]}
        new_family += joint["passed"] and tuple(joint["family"]) not in controls
        unique_solution += joint["passed"] and not controls
        both_singles_pass += arms["first"]["passed"] and arms["second"]["passed"]
        regressions += not joint["passed"] and (arms["first"]["passed"] or arms["second"]["passed"])
    return dict(theorems=len(results), attempts=len(results) * len(VARIANTS), solved=solved,
                joint_new_family=new_family, joint_only_solved=unique_solution,
                both_singles_pass=both_singles_pass, joint_fails_where_single_passed=regressions,
                runtime_errors=errors, generated_tokens=tokens,
                lean_checks=sum(c["lean_checks"] for c in results),
                gpu_seconds=sum(c["gpu_seconds"] for c in results),
                lean_seconds=sum(c["lean_seconds"] for c in results))


def cli(parser):
    parser.add_argument("--prover", default="runs/ft_lean/step-250")
    parser.add_argument("--table", default="runs/steering/table.npz")
    parser.add_argument("--out", default="runs/composition-pilot")
    parser.add_argument("--theorems", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)


def main(argv=None):
    cfg, args = settings(argv, extra=cli)
    if args.theorems < 1 or args.max_tokens < 1:
        raise ValueError("theorems and max-tokens must be positive")
    table_path = Path(args.table)
    table = load_table(table_path)
    words = {name.rsplit("@", 1)[0] for name in table}
    held_out = pairs(cfg["ftlean"], 100000, seed=args.seed, partition="valid")
    _, candidates = split_pairs(held_out, 0)
    chosen = []
    for row in candidates:
        entry = a_and_b(row, words)
        writes = choose_writes(entry, table) if entry else None
        if writes is not None:
            chosen.append(dict(entry=list(entry), writes=list(writes)))
        if len(chosen) == args.theorems:
            break
    if len(chosen) != args.theorems:
        raise ValueError(f"Only {len(chosen)} validation theorems have two eligible writes")

    from ..model.live import Live

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    spec = dict(model=cfg["model_path"], cases=chosen, max_tokens=args.max_tokens, amount=2.0,
                prover=digest_file(Path(args.prover) / "adapters.safetensors"),
                prover_config=digest_file(Path(args.prover) / "adapter_config.json"),
                table=digest_file(table_path))
    if table_path.with_suffix(".json").exists():
        spec["table_metadata"] = digest_file(table_path.with_suffix(".json"))
    manifest = out / "manifest.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != spec:
            raise ValueError("Pilot inputs changed; choose a new output directory")
    else:
        atomic_write(manifest, json.dumps(spec, indent=2))
    log(f"Composition pilot: {len(chosen)} validation theorems, four batched variants each")
    results, prover = [], None
    for index, case in enumerate(chosen, 1):
        saved = out / f"{index:03d}.json"
        if saved.exists():
            result = json.loads(saved.read_text())
        else:
            if prover is None:
                prover = Live(cfg["model_path"], args.prover)
                prover.model.freeze()
                prover.model.eval()
            result = run_case(prover, case["entry"], case["writes"], table, args.max_tokens)
            atomic_write(saved, json.dumps(result, indent=2))
        results.append(result)
        outcomes = " ".join(f"{k}={'pass' if row['passed'] else 'fail'}"
                            for k, row in result["arms"].items())
        log(f"{index}/{len(chosen)} {result['problem']}: {outcomes}; {result['lean_checks']} Lean checks")
    summary = summarize(results)
    atomic_write(out / "summary.json", json.dumps(summary, indent=2) + "\n")
    log(json.dumps(summary))


if __name__ == "__main__":
    main()
