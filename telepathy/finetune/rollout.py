"""Run and verify batches of compiled steering programs."""

import re

from ..programs.stream import generate, generate_many


CAP = 4.0


def code_of(reply):
    m = re.search(r"```python\n(.*?)```", reply, re.S)
    return (m[1] if m else reply).strip()


def run_proof(prover, problem, table, reply, limit, temperature=0.0, audit=None, require_write=True,
              capture_tokens=False):
    code = code_of(reply) if reply is not None else None
    if reply is not None and not code:
        return dict(problem=problem.name, reply=reply, code="", proof="", error="Empty program", proof_tokens=0)
    stats = {}
    text, errors = generate(prover, problem.ids, code, table, problem.first, limit,
                            cap=CAP, temperature=temperature, stats=stats, audit=audit,
                            **({"capture_tokens": True} if capture_tokens else {}))
    row = rollout_row(problem, reply, code, text, errors, stats, require_write)
    if capture_tokens:
        row["proof_token_ids"] = stats["token_ids"]
        row["proof_stop_token"] = stats.get("stop_token")
    return row


def rollout_row(problem, reply, code, text, errors, stats, require_write=True):
    suffix = problem.parse_reply(text)
    error = errors[0] if errors else None
    if require_write and code is not None and not stats.get("applied"):
        error = error or "No activation write took effect"
    return dict(problem=problem.name, reply=reply, code=code, proof=(problem.prefix + suffix).strip(),
                error=error, proof_tokens=stats.get("tokens", 0))


def generate_rollouts(prover, problem, codes, bank, limit, batch, vectorized=False,
                      steering_scales=None, record_tokens=False, measure_activations=False, fixed_batch=False,
                      ban_overlapping_writes=False):
    """Run GPU waves and preserve row order for batch verification."""
    rows = []
    for offset in range(0, len(codes), batch):
        wave = list(codes[offset:offset + batch])
        count = len(wave)
        padding = batch - count if fixed_batch else 0
        wave.extend([None] * padding)
        audits = [{} for _ in wave]
        options = {"vectorized": True} if vectorized else {}
        if fixed_batch:
            options["fixed_batch"] = True
        if ban_overlapping_writes:
            options["ban_overlapping_writes"] = True
        if measure_activations:
            options["measure_activations"] = True
        if steering_scales is not None:
            options["steering_scales"] = list(steering_scales[offset:offset + batch]) + [1.0] * padding
        if any(len(feature) > 4 for feature in bank.values()):
            options["output_context"] = problem.output_context
        if hasattr(problem, "reply_settled"):
            options["settled"] = problem.reply_settled
        outputs = generate_many(prover, problem.ids, wave, bank, problem.first, limit, cap=CAP, audits=audits,
                                capture_tokens=record_tokens, **options)
        for code, audit, (proof, errors, stats) in zip(wave[:count], audits[:count], outputs[:count], strict=True):
            row = rollout_row(problem, code, code, proof, errors, stats, require_write=False)
            row["write_lines"] = sorted(audit.get("writes", []))
            if "activation_counts" in audit:
                row["activation_coverage"] = activation_coverage(audit["activation_counts"])
            if record_tokens:
                row["proof_token_ids"] = stats["token_ids"]
                row["proof_stop_token"] = stats.get("stop_token")
            rows.append(row)
    return rows


def activation_coverage(counts_by_layer):
    def summarize(counts):
        return dict(counts, changed_vector_pct=100 * counts["changed_vectors"] / counts["eligible_vectors"],
                    changed_value_pct=100 * counts["changed_values"] / counts["eligible_values"])

    layers = {str(layer): summarize(counts) for layer, counts in counts_by_layer.items()}
    totals = {field: sum(counts[field] for counts in counts_by_layer.values())
              for field in ("eligible_vectors", "changed_vectors", "eligible_values", "changed_values")}
    return dict(summarize(totals), layers=layers)


def score_target_tokens(prover, prompt, target, codes, bank, first, reply_from, batch, scales=None, *, output_context=None, fixed_batch=False,
                        ban_overlapping_writes=False):
    """Mean target-token log probability with the same causal hooks used for generation."""
    import mlx.core as mx
    from ..model.forward import forward_batch
    from ..programs.vector import VectorBatch

    if not target:
        raise ValueError("Scoring requires at least one target token")
    sequence = prompt + target[:-1]
    cells = colors = None
    uses_input_color = any(code and "input_color" in code for code in codes)
    if output_context is not None and (uses_input_color or any(len(feature) > 4 for feature in bank.values())):
        contexts = [(None, -1)] * (reply_from - 1)
        contexts += [output_context(prover.tok.decode(sequence[reply_from:end]))
                     for end in range(reply_from, len(sequence) + 1)]
        cells = [site for site, _ in contexts]
        if uses_input_color:
            colors = [color for _, color in contexts]
    rows = []
    for offset in range(0, len(codes), batch):
        wave = list(codes[offset:offset + batch])
        count = len(wave)
        padding = batch - count if fixed_batch else 0
        wave.extend([None] * padding)
        wave_scales = list(scales[offset:offset + batch]) + [1.0] * padding if scales is not None else None
        vector = VectorBatch(wave, bank, CAP, wave_scales, ban_overlapping_writes=ban_overlapping_writes)
        hook = vector.pass_(list(range(len(wave))), 0, len(sequence), first, reply_from,
                            output_cells=[cells] * len(wave) if cells is not None else None,
                            input_colors=[colors] * len(wave) if colors is not None else None)
        logits = forward_batch(prover.model, [sequence] * len(wave), hook, output_from=len(prompt) - 1)
        logits = logits.astype(mx.float32)
        chosen = logits[:, mx.arange(len(target)), mx.array(target)]
        means = (chosen - mx.logsumexp(logits, axis=-1)).mean(axis=-1)
        # Exact: every target token is the most likely token at its position.
        exact = (mx.argmax(logits, axis=-1) == mx.array(target)[None, :]).all(axis=-1)
        audits = [{} for _ in wave]
        effects = hook.finish(means, audits)
        rows.extend(dict(logprob=value, tokens=len(target), exact=bool(hit), write_lines=sorted(audit.get("writes", [])),
                         error=error)
                    for value, hit, (_, error), audit in zip(means.tolist()[:count], exact.tolist()[:count],
                                                             effects[:count], audits[:count], strict=True))
    return rows
