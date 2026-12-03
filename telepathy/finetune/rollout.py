"""Run and verify batches of compiled steering programs."""

from ..programs.stream import generate_many
from .proof_execution import CAP, lean_and_grade, rollout_row


def rollout_codes(prover, problem, codes, bank, limit, batch, verdict_cache=None, vectorized=False,
                  steering_scales=None):
    rows = generate_rollouts(prover, problem, codes, bank, limit, batch, vectorized, steering_scales)
    return lean_and_grade(rows, {problem.name: problem}, verdict_cache=verdict_cache)


def generate_rollouts(prover, problem, codes, bank, limit, batch, vectorized=False,
                      steering_scales=None, record_tokens=False):
    """Run GPU waves without waiting for Lean. Preserve row order for one Lean check."""
    rows = []
    for offset in range(0, len(codes), batch):
        wave = codes[offset:offset + batch]
        audits = [{} for _ in wave]
        options = {"vectorized": True} if vectorized else {}
        if steering_scales is not None:
            options["steering_scales"] = steering_scales[offset:offset + batch]
        outputs = generate_many(prover, problem.ids, wave, bank, problem.first, limit, cap=CAP, audits=audits,
                                capture_tokens=record_tokens, **options)
        for code, audit, (proof, errors, stats) in zip(wave, audits, outputs):
            row = rollout_row(problem, code, code, proof, errors, stats, require_write=False)
            row["write_lines"] = sorted(audit.get("writes", []))
            if record_tokens:
                row["proof_token_ids"] = stats["token_ids"]
                row["proof_stop_token"] = stats.get("stop_token")
            rows.append(row)
    return rows
