"""Run and score batches of compiled steering programs."""
from ..programs.grade import PROOF_CHANGE_CREDIT, proof_key
from ..programs.stream import generate_many
from .rl import CAP, lean_and_grade, rollout_row


def composition_reward(joint, controls, seen_outputs=()):
    """Compare a program output with its controls and any previously seen outputs."""
    if joint["error"] or any(row["error"] for row in controls):
        return 0, 0, 0
    proof = proof_key(joint)
    changed = proof and proof not in seen_outputs and all(proof != proof_key(row) for row in controls)
    dense = PROOF_CHANGE_CREDIT if changed else 0.0
    verified = [row for row in controls if row["passed"]]
    complete = int(joint["passed"] and not verified)
    novel = joint["passed"] and joint["family"] and all(joint["family"] != row["family"] for row in verified)
    return dense, complete, 0.5 * bool(novel)


def rollout_codes(prover, problem, codes, bank, limit, batch, verdict_cache=None, vectorized=False,
                  steering_scales=None):
    rows = []
    for offset in range(0, len(codes), batch):
        wave = codes[offset:offset + batch]
        audits = [{} for _ in wave]
        options = {"vectorized": True} if vectorized else {}
        if steering_scales is not None:
            options["steering_scales"] = steering_scales[offset:offset + batch]
        outputs = generate_many(prover, problem.ids, wave, bank, problem.first, limit, cap=CAP, audits=audits, **options)
        for code, audit, (proof, errors, stats) in zip(wave, audits, outputs):
            row = rollout_row(problem, code, code, proof, errors, stats, require_write=False)
            row["write_lines"] = sorted(audit.get("writes", []))
            rows.append(row)
    lean_and_grade(rows, {problem.name: problem}, verdict_cache=verdict_cache)
    return rows
