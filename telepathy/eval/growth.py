"""Compare program-growth policies against prompted retries on fixed held-out theorems."""
import ast
import gc
import json
import random
from pathlib import Path

from ..finetune.compositions import check_codes, rollout_codes
from ..finetune.growth import grow_episode, starter_program
from ..finetune.lean_data import WORKBOOK, held_out
from ..programs.grade import REWARD_VERSION
from ..finetune.rl import FAMILY_VERSION, Problem, atomic_write, digest_file, lean_and_grade, run_proof
from ..finetune.verify import HEADER
from ..instructions.table import load_table
from ..setup.log import log
from ..setup.settings import settings
from ..tasks.lean import task as lean


def save(path, record):
    atomic_write(path, json.dumps(record, indent=2) + "\n")


def gate_variants(code):
    """Keep the writes and their strengths while removing one or all gates."""
    original = ast.parse(code)
    gated = [i for i, node in enumerate(original.body)
             if isinstance(node.value.args[1], ast.ListComp)]
    variants = {"original": code}
    for name, drop in [(f"ungate_line_{i + 1}", [i]) for i in gated] + [("ungate_all", gated)]:
        tree = ast.parse(code)
        for i in drop:
            args = tree.body[i].value.args
            args[1] = args[1].elt.body
        variants[name] = ast.unparse(tree)
    return variants


def original_wave(case):
    target = case["final"]["code"]
    seen = {case["starter"]["code"]}
    for turn in case["rounds"]:
        codes = list(dict.fromkeys(t["result"]["code"] for t in turn["trials"] if t["result"]["code"] not in seen))
        if target in codes:
            return codes, codes.index(target)
        seen.update(codes)
    raise ValueError("The final program was never proposed as an edit")


def metrics(rows):
    distinct = {row["proof"]: row for row in rows if row["proof"] and not row["error"]}
    verified = [row for row in distinct.values() if row["passed"]]
    return dict(solved=bool(verified), families=len({tuple(row["family"]) for row in verified}),
                checks=len(distinct), proof_tokens=sum(row["proof_tokens"] for row in rows))


def prompted_retries(prover, problem, plain, attempts, limit, seed):
    import mlx.core as mx

    rows, checked = [], {plain["proof"]: plain}
    previous = plain
    base = lean.prompt(problem.statement)[0]
    for index in range(attempts):
        mx.random.seed(seed + index)
        prompt = (f"{base}\n\nA previous proof attempt was:\n{previous['proof'][:600]}\n"
                  f"Lean reported:\n{previous['lean'][:500]}\n"
                  "Try a different lemma, simplification, or goal decomposition. Return only the new Lean proof.")
        stats = {}
        reply = prover.generate([{"role": "user", "content": prompt}], limit, 0.7, False, stats=stats)
        proof = lean.tactics(reply)
        if proof not in checked:
            row = dict(problem=problem.name, proof=proof, error=None)
            lean_and_grade([row], {problem.name: problem})
            checked[proof] = row
        previous = checked[proof]
        rows.append(dict(previous, proof_tokens=stats["tokens"]))
    return dict(rows=rows, metrics=metrics(rows))


def grow(prover, writer, problem, plain, table, cfg, seed):
    start = starter_program(plain, table)
    record, _ = grow_episode(prover, writer, problem, plain, start, table, cfg, random.Random(seed), lambda _: None)
    trials = [trial for turn in record["rounds"] for trial in turn["trials"]]
    search = {row["code"]: row for row in [record["starter"], *(trial["result"] for trial in trials)]}
    report = metrics(search.values())
    report["writer_tokens"] = len(trials) if writer is not None else 0
    report["multiple_writes_required"] = (record["final"]["passed"] and bool(record["ablations"]) and
                                          all(not row["passed"] and not row["error"] for row in record["ablations"]))
    return dict(record=record, metrics=report)


def cli(parser):
    parser.add_argument("--out", default="runs/steering-growth/eval")
    parser.add_argument("--prover", default="runs/ft_lean/step-250")
    parser.add_argument("--table", default="runs/steering-growth/table.npz")
    parser.add_argument("--cases", type=int, default=20)
    parser.add_argument("--offset", type=int, default=8)
    parser.add_argument("--limit", type=int, default=128)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--group", type=int, default=3)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--writer", action="append", default=[], metavar="LABEL=ADAPTER")
    parser.add_argument("--controls", action="store_true")
    parser.add_argument("--gate-case", type=Path)
    parser.add_argument("--gate-replay", action="store_true", help="Keep the winning rollout's other GPU lanes fixed")


def main(argv=None):
    cfg, args = settings(argv, extra=cli)
    if min(args.cases, args.rounds, args.group, args.batch) < 1 or args.limit < 2:
        raise ValueError("Invalid evaluation budget")
    import mlx.core as mx

    from ..model.live import Live

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    table = load_table(args.table)
    model = cfg["model_path"]
    prover = Live(model, args.prover)
    prover.model.freeze()
    prover.model.eval()
    if args.gate_case:
        case = json.loads(args.gate_case.read_text())
        problem = Problem(prover, case["problem"], HEADER + "\n" + case["statement"])
        variants = gate_variants(case["final"]["code"])
        if args.gate_replay:
            wave, position = original_wave(case)
            bank = {name: value for name, value in table.items() if any(repr(name) in code for code in wave)}
            lines = case["final"]["code"].splitlines()
            variants.update({f"remove_write_{i + 1}": "\n".join(lines[:i] + lines[i + 1:])
                             for i in range(len(lines))})
            results = {}
            for label, code in variants.items():
                same_wave = wave[:position] + [code] + wave[position + 1:]
                rows = rollout_codes(prover, problem, same_wave, bank, args.limit, args.batch)
                results[label] = rows[position]
                save(out / "gate-replay.json", dict(wave=wave, results=results))
                log(f"Gate replay {label}: {'verified' if rows[position]['passed'] else 'failed'}")
            return
        rows = check_codes(prover, problem, list(dict.fromkeys(variants.values())), table, args.limit, args.batch)
        save(out / "gate-check.json", {label: rows[code] for label, code in variants.items()})
        log("Gate check: " + ", ".join(f"{label}={rows[code]['passed']}" for label, code in variants.items()))
        return

    manifest = dict(model=model, prover=digest_file(Path(args.prover) / "adapters.safetensors"),
                    table=digest_file(args.table), workbook=digest_file(WORKBOOK),
                    limit=args.limit, rounds=args.rounds, group=args.group, offset=args.offset,
                    proof_families=FAMILY_VERSION, reward_version=REWARD_VERSION,
                    approaches=["random legal edits", "prompted proof retries"])
    path = out / "manifest.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError("Evaluation inputs changed; choose a new output directory")
    save(path, manifest)
    screen = out / "screen.json"
    screened = json.loads(screen.read_text()) if screen.exists() else {}
    cases = []
    for name, statement in held_out(cfg["ftlean"], 160, offset=args.offset).items():
        problem = Problem(prover, name, statement)
        if name not in screened:
            row = run_proof(prover, problem, table, None, args.limit)
            lean_and_grade([row], {name: problem})
            if row["error"] or (row["proof"] and not row["passed"] and not row["lean"].startswith("proof.lean:")):
                raise RuntimeError(f"Could not check unsteered proof for {name}: {row['lean']}")
            screened[name] = row
            save(screen, screened)
        if not screened[name]["passed"]:
            cases.append((problem, screened[name]))
        if len(cases) >= args.cases:
            break
    if len(cases) != args.cases:
        raise ValueError(f"Only {len(cases)} qualifying held-out theorems")

    growth_cfg = dict(proof_tokens=args.limit - 1, rollout_batch=args.batch, growth_rounds=args.rounds,
                      min_writes=3, group=args.group, temperature=0.9, evaluation=True)
    policies = [("random", None), ("prompted", None)] if args.controls else []
    policies += [tuple(writer.split("=", 1)) for writer in args.writer]
    slot_limit = 1 + args.rounds * args.group
    for label, adapter in policies:
        folder = out / label
        folder.mkdir(exist_ok=True)
        provenance = folder / "adapter.json"
        value = dict(digest=digest_file(Path(adapter) / "adapters.safetensors")) if adapter else {}
        if provenance.exists() and json.loads(provenance.read_text()) != value:
            raise ValueError(f"Saved {label} results use a different adapter")
        save(provenance, value)
        writer = None
        results = []
        for index, (problem, baseline) in enumerate(cases):
            result_path = folder / f"{index + 1:03d}.json"
            if result_path.exists():
                result = json.loads(result_path.read_text())
            else:
                if adapter and writer is None:
                    writer = Live(model, adapter)
                log(f"{label}: {index + 1}/{len(cases)} {problem.name}")
                seed = 1901 + index * slot_limit
                if label == "prompted":
                    result = prompted_retries(prover, problem, baseline, slot_limit, args.limit, seed)
                else:
                    result = grow(prover, writer, problem, baseline, table, growth_cfg, seed)
                result["theorem"] = problem.name
                save(result_path, result)
            results.append(result["metrics"])
            totals = {key: sum(row.get(key, 0) for row in results) for key in
                      ("solved", "families", "checks", "proof_tokens", "writer_tokens", "multiple_writes_required")}
            save(folder / "summary.json", dict(theorems=len(results), checks_cap=slot_limit,
                                               tokens_cap=slot_limit * args.limit, **totals))
        del writer
        gc.collect()
        mx.clear_cache()
        log(f"{label}: {totals}")


if __name__ == "__main__":
    main()
