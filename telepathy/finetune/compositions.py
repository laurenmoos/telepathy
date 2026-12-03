"""Train Qwen to select a legal extension to a steering program."""
import gc
import json
import math
import random
import time
from pathlib import Path

from ..instructions.table import contexts
from ..programs.grade import PROOF_CHANGE_CREDIT, proof_key
from ..programs.stream import generate_many
from ..setup.log import log
from .rl import CAP, Learner, Problem, atomic_write, lean_and_grade, rollout_row, run_proof, select_unsolved


def program_variants(first, second, gated):
    starter = f"write({first!r}, 2.0)"
    amount = f"[2.0 if signal > 0 else 0.0 for signal in read({first!r})]" if gated else "2.0"
    extension = f"write({second!r}, {amount})"
    return starter, extension, starter + "\n" + extension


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


def choose_programs(writer, problem, baseline, table, count, rng, temperature):
    """Sample single-token choices from explicit legal Python extensions."""
    early = {name.rsplit("@", 1)[0]: name for name, data in table.items() if data[0] == 12}
    late = {name.rsplit("@", 1)[0]: name for name, data in table.items() if data[0] == 24}
    common = ("rw", "field_simp", "ring_nf", "simp", "nlinarith", "linarith", "omega", "norm_num")
    observed = list(contexts(baseline["proof"], early))
    starters = list(dict.fromkeys(word for word in observed + list(common) if word in early))
    first = rng.choice(starters[:4])
    alternatives = list(dict.fromkeys(contexts(baseline["proof"], late))) + list(common)
    alternatives = list(dict.fromkeys(word for word in alternatives if word != first and word in late))
    options = [program_variants(early[first], late[second], gated)
               for second in alternatives[:4] for gated in (False, True)]
    rng.shuffle(options)
    labels = {chr(65 + i): option for i, option in enumerate(options)}
    choices = "\n".join(f"{label}. {option[1]}" for label, option in labels.items())
    text = (f"Choose one Python instruction to add to a steering program for this Lean theorem:\n"
            f"{problem.thm}\n\nThe frozen prover's failed proof:\n{baseline['proof'][:600]}\n"
            f"Lean feedback:\n{baseline['lean'][:500]}\n\n"
            f"The program already starts with {options[0][0]}. Choose which second write would help it make "
            f"progress or try a different approach. A read returns a per-token list.\n{choices}\n"
            "Respond with the letter of the option only.")
    return sample_choices(writer, text, labels, count, rng, temperature)


def sample_choices(writer, text, labels, count, rng, temperature, history=(), tools=None):
    messages = [*history, {"role": "user", "content": text}]
    ids = writer.view(messages, think=False, **({"tools": tools} if tools else {})).ids
    scores = writer.logprobs(writer.prefill(ids))
    options = []
    for label, variant in labels.items():
        token, = writer.tok.encode(label, add_special_tokens=False)
        options.append((label, token, variant, float(scores[token])))
    selected = []
    for _ in range(min(count, len(options))):
        top = max(option[3] for option in options)
        weights = [math.exp((option[3] - top) / temperature) for option in options]
        index = rng.choices(range(len(options)), weights)[0]
        selected.append(options.pop(index))
    return ids, text, selected


def check_programs(prover, problem, baseline, proposals, table, limit, batch):
    codes = list(dict.fromkeys(code for _, _, options, _ in proposals for code in options))
    rows = check_codes(prover, problem, codes, table, limit, batch)
    results = []
    seen = set()
    for label, token, (first, second, joint), logprob in proposals:
        control = [baseline, rows[first], rows[second]]
        result = rows[joint]
        dense, complete, novel = composition_reward(result, control)
        duplicate = proof_key(result) in seen
        if not result["error"]:
            seen.add(proof_key(result))
        if duplicate or len(result["write_lines"]) != 2:
            dense = complete = novel = 0
        results.append(dict(letter=label, token=token, logprob=logprob, program=joint,
                            rewards=dict(dense=dense, complete=complete, novel=novel),
                            reward=dense + complete + novel, joint=result, first=rows[first], second=rows[second]))
    return results


def check_codes(prover, problem, codes, table, limit, batch):
    bank = {name: table[name] for code in codes
            for name in table if repr(name) in code}
    return {row["code"]: row for row in rollout_codes(prover, problem, codes, bank, limit, batch)}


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


def train_compositions(prover, writer, training, table, cfg, out, state):
    out = Path(out)
    cache_path = out / "unsteered.json"
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else cfg.get("matched_baselines", {})
    used = set(state.get("used_theorems", []))
    learner = Learner(writer, cfg)
    limit = cfg.get("train_proof_tokens") or cfg["proof_tokens"]
    log(f"Training steering program extensions, updates {state['step'] + 1}–{cfg['steps']}")
    for step in range(state["step"] + 1, cfg["steps"] + 1):
        rng = random.Random(cfg["seed"] + step)
        selected = select_unsolved(prover, training, table, limit, cfg["problems"], rng, cache, cache_path,
                                   used, cfg.get("matched_audit", {}))
        if not selected:
            raise ValueError("No unsolved training theorems")
        started = time.monotonic()
        items, records = [], []
        for problem, baseline in selected:
            log(f"Update {step}: testing extensions on {problem.name}")
            ids, prompt, proposals = choose_programs(writer, problem, baseline, table, cfg["group"],
                                                      rng, cfg["temperature"])
            results = check_programs(prover, problem, baseline, proposals, table, limit, cfg["rollout_batch"])
            mean = sum(row["reward"] for row in results) / (1 + len(results))
            items.extend((ids + [row["token"]], len(ids), row["reward"] - mean)
                         for row in results if row["reward"] != mean)
            records.append(dict(problem=problem.name, statement=problem.thm, baseline=baseline,
                                prompt=prompt, programs=results))
            atomic_write(out / f"programs-{step:04d}.json", json.dumps(records, indent=2) + "\n")
            log(f"{problem.name}: {sum(row['joint']['passed'] for row in results)}/{len(results)} verified, "
                f"{sum(row['reward'] > 0 for row in results)} improved on the controls")
        norm = learner.step(items)
        learner.save(str(out / "checkpoints" / str(step)), cfg["start"])
        used.update(problem.name for problem, _ in selected)
        state.update(step=step, stage="explore", used_theorems=sorted(used))
        atomic_write(out / "state.json", json.dumps(state))
        log(f"Saved checkpoint {step}; gradient norm {norm:.3g}; {time.monotonic() - started:.0f}s")


def export_verified_programs(out):
    """Export runnable Python and an index pointing back to the matched proofs."""
    out = Path(out)
    folder = out / "verified-programs"
    folder.mkdir(exist_ok=True)
    index, seen = [], set()
    for report in sorted(out.glob("programs-*.json")):
        for case in json.loads(report.read_text()):
            for program in case["programs"]:
                key = (case["problem"], program["program"])
                if key in seen or not program["joint"]["passed"] or len(program["joint"]["write_lines"]) != 2:
                    continue
                seen.add(key)
                relative = f"{len(index) + 1:03d}.py"
                atomic_write(folder / relative, program["program"] + "\n")
                index.append(dict(file=relative, problem=case["problem"], reward=program["reward"],
                                  report=report.name, proof=program["joint"]["proof"]))
    atomic_write(folder / "index.json", json.dumps(index, indent=2) + "\n")
    return index


def evaluate_compositions(prover, model, held, table, cfg, out, step):
    """Compare starting and trained writers with identical prompts and budgets."""
    import mlx.core as mx

    from ..model.live import Live

    if not step:
        raise ValueError("A saved training checkpoint is required")
    limit = cfg.get("train_proof_tokens") or cfg["proof_tokens"]
    out = Path(out)
    exports = export_verified_programs(out)
    log(f"Exported {len(exports)} verified steering programs")
    path = out / f"held-out-{step:04d}.json"
    cases = []
    for entry in held:
        problem = Problem(prover, *entry)
        plain = run_proof(prover, problem, table, None, limit)
        lean_and_grade([plain], {problem.name: problem})
        if (not plain["error"] and not plain["passed"] and
                (not plain["proof"] or plain["lean"].startswith("proof.lean:"))):
            cases.append((problem, plain, {}))
        if len(cases) == cfg["problems"]:
            break
    if not cases:
        raise ValueError("No held-out theorems verified as unsolved by greedy decoding")

    for label, adapter in (("starting", cfg["start"]),
                           ("trained", str(out / "checkpoints" / str(step) / "adapters"))):
        writer = Live(model, adapter)
        for i, (problem, plain, outputs) in enumerate(cases):
            rng = random.Random(cfg["seed"] + i)
            _, _, proposals = choose_programs(writer, problem, plain, table, cfg["group"], rng, cfg["temperature"])
            outputs[label] = proposals
        del writer
        gc.collect()
        mx.clear_cache()

    report = dict(step=step, cap=limit, cases=[])
    for problem, plain, outputs in cases:
        row = dict(problem=problem.name, statement=problem.thm, plain=plain)
        checked = {}
        for label, proposals in outputs.items():
            key = tuple(variant for _, _, variant, _ in proposals)
            if key not in checked:
                checked[key] = check_programs(prover, problem, plain, proposals, table, limit, cfg["rollout_batch"])
            row[label] = [dict(result, logprob=proposal[3]) for result, proposal in zip(checked[key], proposals)]
        report["cases"].append(row)
        report["totals"] = {
            label: dict(solved=sum(any(p["joint"]["passed"] for p in case[label]) for case in report["cases"]),
                        improving_programs=sum(p["reward"] > 0 for case in report["cases"] for p in case[label]))
            for label in ("starting", "trained")
        }
        atomic_write(path, json.dumps(report, indent=2) + "\n")
        log(f"Held out {problem.name}: " + ", ".join(
            f"{label} verified {sum(p['joint']['passed'] for p in row[label])}/{len(row[label])}, "
            f"{sum(p['reward'] > 0 for p in row[label])} improved on the controls"
            for label in ("starting", "trained")))
