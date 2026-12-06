"""Pick diverse grid behaviors during exploration and log program structure."""

from ...programs.vector import compile_program


def phenotype(entry):
    if not entry["error"] and entry["active_writes"]:
        return entry["result"]["state"]
    return ""


def explore_survivors(entries, keys, population, *, seen):
    """Prefer unseen grids, with one survivor per grid and no accuracy score."""
    by_grid = {}
    for key in keys:
        grid = phenotype(entries[key])
        if grid:
            by_grid.setdefault(grid, key)
    # Stable sorting keeps the proposal order within each novelty tier.
    grids = sorted(by_grid, key=lambda grid: grid in seen)
    return [by_grid[grid] for grid in grids[:population]]


def genotype_summary(entries, bank):
    """Count canonical programs and the instruction targets they write to."""
    sources = {entry["source"] for entry in entries if not entry["error"]}
    signatures = {
        tuple(sorted({operation.name for operation in compile_program(source, bank)}))
        for source in sources
    }
    return dict(distinct_programs=len(sources), distinct_write_target_sets=len(signatures))


def learning_candidates(record, population):
    """Keep accurate and distinct partial programs for transfer."""
    from ...finetune.evolution import rank

    entries = record["individuals"]
    valid = [key for key, entry in entries.items() if phenotype(entry)]
    ranked = sorted(valid, key=lambda key: rank(entries[key], grid_first=True), reverse=True)
    baseline = record["baseline"]["result"]["state"]
    first_for_grid = {}
    for key in ranked:
        grid = phenotype(entries[key])
        if grid != baseline:
            first_for_grid.setdefault(grid, key)
    preferred = list(first_for_grid.values())
    unchanged = next((key for key in ranked if phenotype(entries[key]) == baseline), None)
    if unchanged is not None:
        preferred.append(unchanged)
    return list(dict.fromkeys([*preferred, *ranked]))[:population]
