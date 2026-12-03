"""Compare program search with and without feedback using one saved theorem."""
import argparse
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import random

from ..programs.grade import proof_key


def proposal_metrics(record, limit=None):
    events = [(entry, round_["trials"]) for round_ in record["rounds"] for entry in round_["proposals"]]
    events = events[:limit]
    counts = Counter(entry["status"] for entry, _ in events)
    compiled = {entry["source"] for entry, _ in events if "trial" in entry}
    results = [trials[entry["trial"]]["result"] for entry, trials in events if "trial" in entry]
    verified = {proof_key(result) for result in results if result["passed"]}
    return dict(proposals=len(events), distinct_compiled=len(compiled), duplicates=counts["duplicate"],
                invalid=counts["invalid"], rollout_errors=counts["rollout_error"],
                distinct_verified=len(verified - {()}))


def compare_traces(control, history):
    traces = dict(control=control, history=history)
    full = {mode: proposal_metrics(trace) for mode, trace in traces.items()}
    horizon = min(counts["proposals"] for counts in full.values())
    matched = {mode: proposal_metrics(trace, horizon) for mode, trace in traces.items()}
    return dict(full=full, matched=matched)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--prover", type=Path, required=True)
    parser.add_argument("--writer", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    from ..finetune.program_search import search
    from ..finetune.rl import Problem, atomic_write, digest_file
    from ..finetune.rollout import rollout_codes
    from ..finetune.verify import HEADER, check_many
    from ..instructions.table import load_table

    manifest = json.loads(args.trace.with_name("manifest.json").read_text())
    saved = json.loads(args.trace.read_text())
    bank = load_table(args.trace.with_name(saved["local_instruction_table"]))
    previous = manifest["behavior_training"]
    cfg = {**previous["archive"], "group": previous.get("group", previous.get("growth", {}).get("group", 2)),
           "rollout_batch": previous.get("rollout_batch", 2)}
    cfg["temperature"] = previous.get("temperature", previous.get("growth", {}).get("temperature", 0.55))
    if digest_file(args.prover / "adapters.safetensors") != manifest["prover_digest"]:
        parser.error("--prover must match the saved run's frozen prover")
    if digest_file(args.prover / "adapter_config.json") != manifest["prover_config_digest"]:
        parser.error("--prover configuration must match the saved run")
    statement = HEADER + "\n" + saved["statement"]
    probe = check_many([("valid", "theorem probe : True := by", "trivial"),
                        ("invalid", "theorem probe : False := by", "trivial")])
    if not probe["valid"][0] or probe["invalid"][0]:
        parser.error(f"Lean verifier failed preflight: {probe}")

    import mlx.core as mx
    from ..model.live import Live

    args.out.mkdir(parents=True, exist_ok=False)
    provenance = dict(trace=str(args.trace.resolve()), seed=args.seed, model=manifest["model"],
                      writer_digest=digest_file(args.writer / "adapters.safetensors"),
                      prover_digest=manifest["prover_digest"], proof_tokens=previous["proof_tokens"], search=cfg)
    atomic_write(args.out / "manifest.json", json.dumps(provenance, indent=2) + "\n")
    prover = Live(manifest["model"], str(args.prover))
    prover.model.freeze()
    prover.model.eval()
    writer = Live(manifest["model"], str(args.writer))
    writer.model.eval()
    problem = Problem(prover, saved["problem"], statement)
    traces = {}
    for mode in ("control", "history"):
        cache = {}
        mx.random.seed(args.seed)
        record = deepcopy({key: saved[key] for key in ("problem", "statement", "baseline", "starter")})
        record["rounds"] = []
        target = args.out / f"{mode}.json"

        def execute(codes, scales=None):
            return rollout_codes(prover, problem, codes, bank, previous["proof_tokens"], cfg["rollout_batch"],
                                 verdict_cache=cache, vectorized=True, steering_scales=scales)

        def save(trace):
            atomic_write(target, json.dumps(trace, indent=2) + "\n")

        trace, _ = search(writer, problem, cfg, random.Random(args.seed), bank, saved["instruction_tool"],
                          saved["starter"]["code"], record, execute, save, feedback=mode == "history")
        traces[mode] = trace
        print(mode, proposal_metrics(trace), flush=True)
    comparison = compare_traces(**traces)
    atomic_write(args.out / "comparison.json", json.dumps(comparison, indent=2) + "\n")


if __name__ == "__main__":
    main()
