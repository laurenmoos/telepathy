"""Serve a read-only dashboard for an evolution.json trace."""

import argparse
from collections import defaultdict
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from statistics import fmean, median
from urllib.parse import urlsplit

from ..programs.grade import line_diff, proof_delta
from ..tasks.arc.task import demonstration_fold, is_grid, load_problem, prompt_input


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


def shared_arc_panel(trace):
    count = len(trace["manifest"]["statements"])
    record = next(iter(trace["problems"]), {})
    baseline = record.get("baseline", {}).get("result", {}).get("panel")
    if trace["manifest"]["config"].get("panel_metric") == "practice_logprob":
        return practice_arc_panel(trace, record, count)
    panel = dict(theorems=count, baseline_checked=count if baseline else 0,
                 baseline_verified=baseline["exact"] if baseline else 0, generations=[],
                 instruction_count=len(record["feature_labels"]) if record else None)
    first_solves = set()
    for generation in record.get("generations", []):
        winner = next(iter(generation["survivors"]), None)
        best = record["individuals"][winner]["result"]["panel"] if winner else None
        gains = {name for name, row in best["problems"].items()
                 if row["passed"] and not baseline["problems"][name]["passed"]} if best else set()
        panel["generations"].append(dict(
            number=generation["number"], completed=count, scored=count if best else 0,
            verified=best["exact"] if best else 0, mean_best=best["cell_accuracy"] if best else None,
            newly_cracked=sorted(gains - first_solves),
        ))
        first_solves.update(gains)
    if "test_evaluation" in trace:
        panel["test_evaluation"] = trace["test_evaluation"]
    return panel


def practice_arc_panel(trace, record, count):
    def metrics(guesses):
        if not guesses:
            return None
        return dict(total=len(guesses), dimensions=sum(row["dimensions_correct"] for row in guesses.values()),
                    cell_accuracy=fmean(row["cell_accuracy"] for row in guesses.values()),
                    solved=sum(row["passed"] for row in guesses.values()))

    panel = dict(theorems=count, generations=[], practice_baseline=metrics(trace.get("practice_baseline")),
                 instruction_count=len(record["feature_labels"]) if record else None)
    for generation in record.get("generations", []):
        winner = next(iter(generation["survivors"]), None)
        best = record["individuals"][winner]["result"]["panel"] if winner else None
        panel["generations"].append(dict(
            number=generation["number"], completed=count if best else 0, scored=count if best else 0,
            mean_best=best["mean_logprob"] if best else None,
            practice=metrics(generation["practice_guesses"]["guesses"]),
        ))
    if "test_evaluation" in trace:
        panel["test_evaluation"] = trace["test_evaluation"]
    return panel


def arc_examples(problem, manifest, puzzle_dir, trace_dir, evaluation):
    name = problem["id"]
    if Path(name).name != name:
        return
    try:
        puzzle = load_problem(puzzle_dir / f"{name}.json", require_test_outputs=False)
        fold = demonstration_fold(puzzle)
    except (OSError, ValueError):
        return
    if prompt_input(fold) != problem.get("statement"):
        return
    problem["demonstrations"] = fold["train"]
    problem["practice_demo"] = fold["test"][0]
    fingerprint = hashlib.sha256(prompt_input(puzzle).encode()).hexdigest()
    if fingerprint != manifest.get("test_inputs", {}).get(name):
        return
    real_test = {"examples": puzzle["test"]}
    problem["real_test"] = real_test
    generation = evaluation.get("generation")
    if type(generation) is not int or generation < 0:
        return
    filename = f"predictions-generation-{generation}.json"
    if evaluation.get("predictions") != filename:
        return
    try:
        prediction = json.loads((trace_dir / filename).read_text(encoding="utf-8"))[name]
        reply = prediction["steered"]["proof"]
        answer = json.loads(reply)
        grids = answer.get("outputs") if isinstance(answer, dict) else answer
    except (OSError, ValueError, KeyError, TypeError):
        return
    if isinstance(grids, list) and len(grids) == len(puzzle["test"]) and all(map(is_grid, grids)):
        real_test.update(generation=generation, program=prediction.get("program"), guesses=grids)


def snapshot(path: Path, arc_demo_dir: Path | None = None) -> dict:
    try:
        trace = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(trace, dict) or trace.get("version") != 1 or not isinstance(trace.get("problems"), list):
            raise ValueError("Expected a version 1 evolution trace.")
        manifest = trace.get("manifest", {})
        config = manifest.get("config", {})
        if config.get("fitness_scope") == "panel":
            return {**trace, "status": "ready", "panel": shared_arc_panel(trace)}
        panel_generations = defaultdict(list)
        newly_cracked = defaultdict(list)
        previously_cracked = []
        baselines = []
        grid_search = trace.get("manifest", {}).get("config", {}).get("arc_mode") == "grid_programs"
        for problem in trace["problems"]:
            if arc_demo_dir and config.get("task") == "arc" and (
                config.get("puzzle_metric") == "target_logprob_gain" or config.get("demonstration_partial_credit")
            ):
                arc_examples(problem, manifest, arc_demo_dir, path.parent, trace.get("test_evaluation", {}))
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
                            if individuals[key].get("result", individuals[key].get("lean", {})).get("passed") is True}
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
            if (baseline is False or grid_search) and verified_generations:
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
        if "test_evaluation" in trace:
            panel["test_evaluation"] = trace["test_evaluation"]
        return {**trace, "status": "ready", "panel": panel}
    except FileNotFoundError:
        return {"status": "waiting", "message": f"Waiting for {path.name}."}
    except (OSError, ValueError, TypeError, KeyError) as exc:
        return {"status": "error", "message": f"Unable to read {path.name}. {exc}"}


def serve_dashboard(trace: Path, arc_demo_dir: Path | None, port: int) -> None:
    page = Path(__file__).with_suffix(".html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            # Reject arbitrary Host headers so a remote site cannot rebind to this service.
            valid_hosts = {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}
            if self.headers.get("Host") not in valid_hosts:
                self.send_error(403)
                return

            path = urlsplit(self.path).path
            if path == "/":
                body = page
                content_type = "text/html; charset=utf-8"
            elif path == "/api/run":
                body = json.dumps(snapshot(trace, arc_demo_dir)).encode("utf-8")
                content_type = "application/json; charset=utf-8"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        print(f"Telepathy Evolution · http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path, help="Path to evolution.json")
    parser.add_argument("--port", type=int, default=8766, help="Local port (default: 8766)")
    parser.add_argument("--arc-demo-dir", type=Path, help="Directory containing the original ARC puzzle JSON files")
    args = parser.parse_args()
    serve_dashboard(args.trace.resolve(), args.arc_demo_dir, args.port)


if __name__ == "__main__":
    main()
