"""Counts of program structure."""

from ...programs.vector import compile_program


def genotype_summary(entries, bank):
    """Count canonical programs and the instruction targets they write to."""
    sources = {entry["source"] for entry in entries if not entry["error"]}
    signatures = {
        tuple(sorted({operation.name for operation in compile_program(source, bank)}))
        for source in sources
    }
    return dict(distinct_programs=len(sources), distinct_write_target_sets=len(signatures))
