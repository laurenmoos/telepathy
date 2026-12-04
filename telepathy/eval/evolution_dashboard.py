"""Serve a read-only dashboard for an evolution.json trace or a labeled demo."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import fmean, median

from ..programs.grade import line_diff, proof_delta
from .local_dashboard import serve_page


def proposal_changes(problem, proposal):
    """Present applied changes for traces saved before they were recorded."""
    proposal.pop("edit", None)
    proposal.pop("output", None)
    if "changes" in proposal:
        return
    individuals = problem["individuals"]
    child = individuals.get(proposal.get("child"), {})
    if "source" not in child or "proof" not in child.get("lean", {}):
        return
    changes = []
    for index, key in enumerate(proposal.get("parents") or [None]):
        parent = individuals.get(key, {}) if key is not None else {"source": "", "lean": problem.get("baseline", {})}
        if "source" not in parent:
            continue
        change = dict(reference=key, program_diff=line_diff(parent["source"], child["source"]),
                      **proof_delta(parent.get("lean", {}), {**child["lean"], "error": child.get("error")}))
        if index == 0 and "changed_active_writes" in proposal:
            change["changed_active_writes"] = proposal["changed_active_writes"]
        changes.append(change)
    if changes:
        proposal["changes"] = changes


def snapshot(path: Path) -> dict:
    try:
        trace = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(trace, dict) or trace.get("version") != 1 or not isinstance(trace.get("problems"), list):
            raise ValueError("Expected a version 1 evolution trace.")
        panel_generations = defaultdict(list)
        newly_cracked = defaultdict(list)
        previously_cracked = []
        baselines = []
        for problem in trace["problems"]:
            individuals = problem["individuals"]
            baseline = problem.get("baseline", {}).get("passed")
            baselines.append(baseline)
            verified_generations = []
            for generation in problem["generations"]:
                for proposal in generation["proposals"]:
                    proposal_changes(problem, proposal)
                fitness = [individuals[key]["fitness"] for key in generation["survivors"]]
                best = max(fitness, default=None)
                verified = {key for key in generation["survivors"]
                            if individuals[key].get("lean", {}).get("passed") is True}
                panel_generations[generation["number"]].append((best, bool(verified)))
                if verified:
                    imported = any(proposal.get("operator") == "archive" and proposal.get("child") in verified
                                   for proposal in generation["proposals"])
                    verified_generations.append((generation["number"], imported))
                statuses = [proposal["status"] for proposal in generation["proposals"]]
                generation["metrics"] = {
                    "best": best,
                    "median": median(fitness) if fitness else None,
                    "rollouts": (statuses.count("evaluated") + statuses.count("error")
                                 + generation.get("baseline_rollouts", 0) + generation.get("robustness_checks", 0)),
                    "cache_hits": statuses.count("cached"),
                    "invalid": statuses.count("invalid"),
                }
            if baseline is False and verified_generations:
                first_generation, imported = min(verified_generations)
                if imported:
                    previously_cracked.append(problem["id"])
                else:
                    newly_cracked[first_generation].append(problem["id"])
        generations = []
        for number, results in sorted(panel_generations.items()):
            scores = [best for best, _ in results if best is not None]
            generations.append({
                "number": number,
                "completed": len(results),
                "scored": len(scores),
                "verified": sum(verified for _, verified in results),
                "mean_best": fmean(scores) if scores else None,
                "newly_cracked": newly_cracked[number],
            })
        panel = {
            "theorems": len(trace.get("manifest", {}).get("statements") or trace["problems"]),
            "baseline_checked": sum(isinstance(passed, bool) for passed in baselines),
            "baseline_verified": sum(passed is True for passed in baselines),
            "previously_cracked": previously_cracked,
            "generations": generations,
        }
        return {**trace, "status": "ready", "panel": panel}
    except FileNotFoundError:
        return {"status": "waiting", "message": f"Waiting for {path.name}."}
    except (OSError, ValueError, TypeError, KeyError) as exc:
        return {"status": "error", "message": f"Unable to read {path.name}. {exc}"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("trace", nargs="?", type=Path, help="Path to evolution.json")
    source.add_argument("--demo", action="store_true", help="Display illustrative data")
    parser.add_argument("--port", type=int, default=8766, help="Local port (default: 8766)")
    args = parser.parse_args()
    directory = Path(__file__).parent
    path = directory / "evolution_demo.json" if args.demo else args.trace.resolve()
    page = (directory / "evolution_dashboard.html").read_text(encoding="utf-8")
    serve_page(page, lambda: snapshot(path), args.port, "Telepathy Evolution")


if __name__ == "__main__":
    main()
