"""ARC’s learn, migrate, held-out evolution, and final test sequence."""

from .curriculum_utils import CurriculumStage, comparisons, migrate_patterns, migration_seeds
from .reporting import comparison_summary, ignore_summary


def run_curriculum(tasks, state, learn_patterns, evaluate, evolve_held_out, save, *, report=ignore_summary, prepare_generalization=None):
    if CurriculumStage.MIGRATE not in state:
        candidates = learn_patterns(tasks["isolated"])
        if candidates is None:
            return None
        if prepare_generalization is not None:
            candidates = prepare_generalization(candidates)
        migrate_patterns(tasks["visible"], candidates, state, evaluate, save)
        report("Migration", state[CurriculumStage.MIGRATE]["summary"])
    seeds = migration_seeds(state)
    if CurriculumStage.EVOLVE_HELD_OUT not in state:
        state[CurriculumStage.EVOLVE_HELD_OUT] = evolve_held_out(tasks["held_out"], seeds)
        save()
        if (summary := state[CurriculumStage.EVOLVE_HELD_OUT].get("summary")) is not None:
            report("Held-out winner", summary)
    if CurriculumStage.FINAL_TEST not in state:
        winner = state[CurriculumStage.EVOLVE_HELD_OUT]
        baseline, steered = evaluate(tasks["final"], [None, winner["source"]], likelihood=False)
        final = dict(program=winner["program"], **comparisons(tasks["final"], baseline, steered))
        final["summary"] = comparison_summary(final)
        state[CurriculumStage.FINAL_TEST] = final
        save()
        report("Final test", final["summary"])
    return seeds
