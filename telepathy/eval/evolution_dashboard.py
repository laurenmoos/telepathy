"""Serve a read-only dashboard for an evolution.json trace or a labeled demo."""

import argparse
import json
from pathlib import Path
from statistics import median

from .local_dashboard import serve_page


def snapshot(path: Path) -> dict:
    try:
        trace = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(trace, dict) or trace.get("version") != 1 or not isinstance(trace.get("problems"), list):
            raise ValueError("Expected a version 1 evolution trace.")
        for problem in trace["problems"]:
            individuals = problem["individuals"]
            for generation in problem["generations"]:
                fitness = [individuals[key]["fitness"] for key in generation["survivors"]]
                statuses = [proposal["status"] for proposal in generation["proposals"]]
                generation["metrics"] = {
                    "best": max(fitness, default=None),
                    "median": median(fitness) if fitness else None,
                    "rollouts": (statuses.count("evaluated") + statuses.count("error")
                                 + generation.get("baseline_rollouts", 0) + generation.get("robustness_checks", 0)),
                    "cache_hits": statuses.count("cached"),
                    "invalid": statuses.count("invalid"),
                }
        return {**trace, "status": "ready"}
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
