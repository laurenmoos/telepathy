"""Score summaries shared by the ARC terminal and dashboard."""


def valid_guess(entry):
    return not entry.get("error") and bool(entry.get("result", {}).get("state"))


def best_cells(entries, total):
    return max((round(entry["result"]["demonstration_accuracy"] * total)
                for entry in entries if valid_guess(entry)), default=None)


def round_summary(problem, record, generation, explore_rounds):
    target = problem.puzzle["test"][0]["output"]
    total = sum(map(len, target))
    entries = record["individuals"]
    evaluated = {event["child"] for event in generation["proposals"] if event["status"] == "evaluated"}
    valid = [entries[key] for key in sorted(evaluated) if valid_guess(entries[key])]
    earlier = [entry for key, entry in entries.items() if key not in evaluated]
    baseline = record["baseline"]
    unsteered = best_cells([baseline], total) or 0
    previous_best = best_cells(earlier, total)
    this_round = best_cells(valid, total)
    best = max((score for score in (previous_best, this_round) if score is not None), default=None)
    known = {entry["result"]["state"] for entry in [baseline, *earlier] if valid_guess(entry)}
    new_grids = len({entry["result"]["state"] for entry in valid} - known)
    genotype = generation.get("genotype")
    duplicates = sum(event["status"] == "cached" for event in generation["proposals"])
    phase, number = generation["phase"], generation["number"]
    if phase == "seed":
        label = "Evaluate migrated programs" if problem.name.endswith("/held-out") else "First programs"
    elif phase == "explore":
        label = f"Explore {number}/{explore_rounds}"
    else:
        label = f"Optimize {number - explore_rounds}"
    parts = []
    if phase == "explore" and valid:
        parts.append(f"{new_grids} new grids from {len(valid)} valid guesses")
    if this_round is not None:
        parts.append(f"best this round {this_round}/{total} cells")
    else:
        parts.append("no new valid guesses")
    if best is not None:
        parts.append(f"best so far {best}/{total} vs {unsteered}/{total} unsteered ({best - unsteered:+d} cells)")
        if previous_best is not None:
            increase = best - previous_best
            parts.append(f"up {increase} this round" if increase else "no improvement this round")
    if genotype:
        parts.append(f"{genotype['distinct_programs']} programs / {genotype['distinct_write_target_sets']} write-target sets")
    if duplicates:
        parts.append(f"{duplicates} duplicates skipped")
    return dict(label=label, cells_total=total, unsteered_cells=unsteered,
                round_best_cells=this_round, best_cells=best, previous_best_cells=previous_best,
                valid_guesses=len(valid), new_grids=new_grids, genotype=genotype, duplicates=duplicates,
                text=" · ".join([label, *parts]))


def migration_summary(metrics):
    count = metrics["examples"]
    if count:
        text = (f"improved {metrics['helped']}/{count} other demos · hurt {metrics['hurt']} · "
                f"exact {metrics['exact']}/{count} · mean cell accuracy "
                f"{metrics['baseline_cell_accuracy']:.1%} → {metrics['cell_accuracy']:.1%}")
    else:
        text = "no other visible demos to score"
    return dict(metrics, text=text)


def comparison_summary(comparison):
    examples = comparison["examples"]
    targets = [pair["output"] for pair in examples]
    counts = {}
    for mode in ("baseline", "steered"):
        result = comparison[mode]
        counts[mode] = 0 if result["error"] else sum(
            guess == target for guess, target in zip(result["grids"], targets)
        )
    total = len(targets)
    cells = (f" · {comparison['steered']['cell_accuracy']:.1%} cells "
             f"vs {comparison['baseline']['cell_accuracy']:.1%} unsteered")
    return dict(total_grids=total, baseline_exact=counts["baseline"], steered_exact=counts["steered"],
                text=f"{counts['steered']}/{total} grids exact vs {counts['baseline']}/{total} unsteered" + cells)


def ignore_summary(stage, summary):
    """Default observer for callers that only want the structured trace."""
