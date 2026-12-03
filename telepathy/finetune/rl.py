"""Train and evaluate a Python steering writer against a frozen Lean prover."""
import argparse
import hashlib
import json
import os
import random
import re
import shutil
import time

import numpy as np
import yaml

from ..eval.steering import evaluate_budget
from ..instructions.table import build_table, instructions_text, load_table, save_table, view_of
from ..programs.grade import (ARCHIVE_REWARD_VERSION, REWARD_COMPONENTS, REWARD_VERSION, names,
                              portfolio_rewards, proof_key, similarity, uncomment)
from ..programs.stream import generate, generate_many, score
from ..programs.tokens import first_tactic, pairs, split_pairs
from ..setup.log import log
from ..setup.settings import settings
from ..tasks.lean import task as lean
from ..tasks.lean.approach import signature
from .lean_data import WORKBOOK, held_out
from .verify import check_many

CAP = 4.0
FAMILY_VERSION = 2


def code_of(reply):
    m = re.search(r"```python\n(.*?)```", reply, re.S)
    return (m[1] if m else reply).strip()


def a_and_b(pair, words):
    name, statement, proofs = pair
    a = next((p for p in proofs if first_tactic(p) in words), None)
    b = next((p for p in proofs if a and first_tactic(p) in words and first_tactic(p) != first_tactic(a)), None)
    return (name, statement, a, b) if b is not None else None


def prompt_text(statement, table, A="", B="", prior=(), prefix=""):
    parts = [f"Write a short Python program to steer your Lean proof of this theorem:\n{statement}",
             instructions_text(table)]
    if B:
        parts.append(f"Translate from proof A toward the valid approach B.\nA:\n{A}\nB:\n{B}")
    else:
        tried = ", ".join(" ".join(family) for family in prior)
        parts.append("Explore a different valid lemma, intermediate claim, or goal decomposition. "
                     f"Verified approaches already tried: {tried or 'none'}.")
    if prefix:
        parts.append(f"The Lean proof already starts with:\n{prefix}\nSteer the continuation.")
    parts.append(
        "Reply with one Python code block. read(name) returns one standardized value per current token; "
        "write(name, amount) accepts a scalar or one amount per current token. in_reply marks reply tokens. "
        "Try combining one or two named writes that serve different roles in the proof. "
        "Use Python conditions and bounded for loops. At each layer only writes for that layer are applied.")
    return "\n\n".join(parts)


class Problem:
    def __init__(self, prover, name, statement, A="", B="", continuation=False):
        self.name, self.statement, self.A, self.B = name, statement, A, B
        self.thm = statement[statement.index("theorem"):].strip()
        self.v, self.first = view_of(prover, statement)
        self.prefix = initial_prefix(B) if continuation else ""
        self.ids = self.v.ids + prover.tok.encode(self.prefix, add_special_tokens=False)
        self.names = {k: proof_names(p, self.thm) for k, p in (("A", A), ("B", B))}

    def messages(self, table, prior=()):
        return [{"role": "user", "content": prompt_text(self.thm, table, self.A if self.B else "",
                                                         self.B, prior, self.prefix)}]


def initial_prefix(proof):
    lines = lean.tactics(uncomment(proof)).splitlines()
    for i, line in enumerate(lines[1:], 1):
        if line and not line[0].isspace() and not line.startswith(("·", "|")):
            return "\n".join(lines[:i]) + "\n"
    if len(lines) > 1 and lines[0] == "constructor":
        return "constructor\n"
    return ""


def proof_names(proof, statement):
    proof = uncomment(proof)
    aliases = set(re.findall(r"\b(?:have|let|obtain)\s+(\w+)\s*:", proof))
    for body in re.findall(r"^\s*intro\s+([\w\s]+)$", proof, flags=re.M):
        aliases.update(body.split())
    return [name for name, _, _ in names(proof, statement) if name not in aliases]


def family_of(proof, statement):
    tactics = ["tactic:" + name for name in signature(uncomment(proof))]
    references = ["name:" + name for name in set(proof_names(proof, statement))]
    return tuple(sorted(set(tactics + references)))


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
    return row


def rollout_row(problem, reply, code, text, errors, stats, require_write=True):
    suffix = lean.tactics(text)
    error = errors[0] if errors else None
    if require_write and code is not None and not stats.get("applied"):
        error = error or "No activation write took effect"
    return dict(problem=problem.name, reply=reply, code=code, proof=(problem.prefix + suffix).strip(),
                error=error, proof_tokens=stats.get("tokens", 0))


def run_proof_batch(prover, problem, table, replies, limit):
    codes = [code_of(reply) for reply in replies]
    unique = list(dict.fromkeys(code for code in codes if code))
    results = dict(zip(unique, generate_many(prover, problem.ids, unique, table, problem.first, limit, cap=CAP)))
    return [rollout_row(problem, reply, code, *results.get(code, ("", ["Empty program"], {})))
            for reply, code in zip(replies, codes)]


def check_unique(items, canonical=False, cache=None):
    """Reuse verification when the exact same proof was generated for the same statement."""
    first, original = {}, {}
    for key, statement, proof in items:
        original[key] = first.setdefault((statement, proof), key)
    options = {"canonical": True} if canonical else {}
    cache = {} if cache is None else cache
    missing = [(key, statement, proof) for (statement, proof), key in first.items()
               if (statement, proof) not in cache]
    verdicts = check_many(missing, lines=True, **options) if missing else {}
    for key, statement, proof in missing:
        verdict = verdicts[key]
        if verdict[0] or verdict[1].startswith("proof.lean:"):
            cache[statement, proof] = verdict
    return {key: cache[statement, proof] if (statement, proof) in cache else verdicts[original[key]]
            for key, statement, proof in items}


def reward_metrics(rows):
    return dict(
        programs=len(rows),
        distinct_programs=len({(row["problem"], row["code"]) for row in rows if row["code"]}),
        triggers={key: sum(row["reward_components"][key] > 0 for row in rows) for key in REWARD_COMPONENTS},
        credit={key: sum(row["reward_components"][key] for row in rows) for key in REWARD_COMPONENTS},
        zero_reward=sum(row["reward"] == 0 for row in rows),
        runtime_errors=sum(bool(row["error"]) for row in rows),
    )


def lean_and_grade(rows, problems, verdict_cache=None):
    """Verify proof outputs and identify the families of completed proofs."""
    items = [(str(i), problems[row["problem"]].thm, row["proof"]) for i, row in enumerate(rows)
             if row["proof"] and not row["error"] and "_verdict" not in row]
    verdicts = check_unique(items, canonical=True, cache=verdict_cache)
    for i, row in enumerate(rows):
        pr = problems[row["problem"]]
        verdict = row.pop("_verdict", None) or verdicts.get(str(i), (False, "", []))
        row["passed"], msg, _ = verdict[:3]
        family_proof = verdict[3] if len(verdict) > 3 else row["proof"]
        row["lean"] = msg[:1000]
        actual = proof_names(family_proof, pr.thm)
        row["sim_a"] = similarity(actual, pr.names["A"])
        row["sim_b"] = similarity(actual, pr.names["B"])
        row["follows_target"] = row["sim_b"] >= 0.8 and row["sim_b"] > row["sim_a"]
        row["family"] = family_of(family_proof, pr.thm) if row["passed"] else ()
    for name, problem in problems.items():
        portfolio_rewards([row for row in rows if row["problem"] == name], targeted=bool(problem.B))
    return rows


def grade_against_baseline(rows, baselines):
    """Credit each changed proof output once per theorem."""
    for name, baseline in baselines.items():
        group = [row for row in rows if row["problem"] == name]
        original = proof_key(baseline)
        seen = {original}
        for row in group:
            proof = proof_key(row)
            row["proof_changed"] = bool(proof and proof != original)
            row["duplicate_proof"] = bool(proof and proof in seen)
            if proof:
                seen.add(proof)
        portfolio_rewards([row for row in group if not row["duplicate_proof"]], targeted=False)
        for row in group:
            if row["duplicate_proof"]:
                row["reward"] = 0.0
                row["reward_components"] = dict.fromkeys(REWARD_COMPONENTS, 0.0)


def advantages(rows, probs, anchor_zero=False):
    """Each graded program's grade minus its group's mean, over the group's spread (0 if all equal)."""
    for name in probs:
        grp = [r for r in rows if r["problem"] == name and r["reward"] is not None]
        rs = np.array([r["reward"] for r in grp])
        if anchor_zero:
            rs = np.append(rs, 0.0)
        sd = rs.std() if len(rs) > 1 else 0.0
        for r in grp:
            r["advantage"] = float((r["reward"] - rs.mean()) / sd) if sd > 1e-6 else 0.0


def relabel(rows, probs, below, step):
    """Passing proofs that follow neither B nor A: examples of "turn A into this proof"."""
    return [dict(name=r["problem"], statement=probs[r["problem"]].thm, A=probs[r["problem"]].A, C=r["proof"],
                 reply=r["reply"], step=step)
            for r in rows if r["passed"] and r["error"] is None and r.get("stage") != "continuation"
            and r["sim_b"] < below and r["sim_a"] < below
            and r["proof"].strip() != probs[r["problem"]].A.strip()]


# ---- learning

class Learner:
    """Gradient steps on the trained weights (LoRA) of live.model."""

    def __init__(self, live, cfg):
        import mlx.optimizers as optim
        from mlx.utils import tree_flatten
        from mlx_lm.tuner.trainer import grad_checkpoint
        self.live, self.cfg = live, cfg
        m = live.model
        m.freeze()
        for _, mod in m.named_modules():
            if hasattr(mod, "lora_a"):
                mod.unfreeze(keys=["lora_a", "lora_b"], strict=False)
        # Recompute layer activations during the backward pass (less memory), but only while learning.
        self.cls = type(m.model.layers[0])
        self.plain = self.cls.__call__
        self.ckpt = self.plain
        if cfg.get("gradient_checkpoint", True):
            grad_checkpoint(m.model.layers[0])
            self.ckpt, self.cls.__call__ = self.cls.__call__, self.plain
        self.opt = optim.Adam(learning_rate=cfg["learning_rate"])
        log(f"trainable values: {sum(v.size for _, v in tree_flatten(m.trainable_parameters()))}")

    def step(self, items, loss_function=None, on_batch=None):
        """items: [(token ids, number of prompt tokens, coefficient)]. One step on the mean over items
        of coefficient * (mean negative log-probability of the completion). A positive coefficient
        makes the completion more likely. Returns the gradient norm before clipping."""
        import mlx.core as mx
        import mlx.nn as nn
        import mlx.optimizers as optim
        from mlx.utils import tree_map
        from ..model.forward import batched_nll
        if not items:
            return 0.0
        m = self.live.model
        loss_and_grad = nn.value_and_grad(m, loss_function or batched_nll)
        acc = None
        self.cls.__call__ = self.ckpt
        try:
            ordered = sorted(items, key=lambda row: len(row[0]))
            width = self.cfg["gradient_batch"]
            for start in range(0, len(ordered), width):
                batch = ordered[start:start + width]
                loss, g = loss_and_grad(m, batch)
                acc = g if acc is None else tree_map(lambda a, b: a + b, acc, g)
                if on_batch is not None:
                    mx.eval(acc, loss)
                    on_batch(loss.item() / len(batch))
                else:
                    mx.eval(acc)
        finally:
            self.cls.__call__ = self.plain
        acc, norm = optim.clip_grad_norm(tree_map(lambda a: a / len(items), acc), self.cfg["clip"])
        self.opt.update(m, acc)
        mx.eval(m.parameters(), self.opt.state)
        return float(norm)

    def save(self, out, start):
        import mlx.core as mx
        from mlx.utils import tree_flatten
        os.makedirs(f"{out}/adapters", exist_ok=True)
        mx.save_safetensors(f"{out}/adapters/adapters.safetensors",
                            dict(tree_flatten(self.live.model.trainable_parameters())))
        if not os.path.exists(f"{out}/adapters/adapter_config.json"):
            shutil.copy(f"{start}/adapter_config.json", f"{out}/adapters/adapter_config.json")


def encode(live, prompt_ids, reply):
    c = live.tok.encode(reply.strip() + "<|im_end|>\n", add_special_tokens=False)
    return prompt_ids + c, len(prompt_ids)


def learn_items(writer, rows, prompts, replay, cfg, table, rng):
    items = [(*encode(writer, prompts[i], row["reply"]), row["advantage"])
             for i, row in enumerate(rows) if row.get("advantage")]
    for row in rng.sample(replay, min(len(replay), cfg["relabeled"])):
        msg = prompt_text(row["statement"], table, row["A"], row["C"])
        ids = writer.view([{"role": "user", "content": msg}], think=False).ids
        items.append((*encode(writer, ids, row["reply"]), 1.0))
    return items


def grade_attempt(prover, problem, table, reply, limit, temperature, writer_tokens=0, audit=None,
                  require_write=True):
    row = run_proof(prover, problem, table, reply, limit, temperature, audit, require_write)
    lean_and_grade([row], {problem.name: problem})
    row["tokens"] = writer_tokens + row["proof_tokens"]
    return row


def evaluate(prover, writer, problems, table, cfg, temperature, include_steered=True):
    import mlx.core as mx

    reports = []
    for index, problem in enumerate(problems):
        mx.random.seed(cfg["seed"] + index)
        def plain(limit, previous):
            return grade_attempt(prover, problem, table, None, min(limit, cfg["proof_tokens"]), temperature)

        row = {"problem": problem.name, "plain": evaluate_budget(plain, cfg["eval_tokens"], cfg["eval_checks"])}
        if include_steered:
            mx.random.seed(cfg["seed"] + index)
            def steered(limit, previous):
                prior = [r["family"] for r in previous if r["passed"]]
                stats = {}
                reply = writer.generate(problem.messages(table, prior), min(cfg["max_tokens"], limit - 1),
                                        cfg["temperature"], False, stats=stats)
                used = stats["tokens"]
                return grade_attempt(prover, problem, table, reply, min(limit - used, cfg["proof_tokens"]),
                                     0.0, used)

            row["steered"] = evaluate_budget(steered, cfg["eval_tokens"], cfg["eval_checks"], min_tokens=2)
        reports.append(row)
    return reports


def totals(reports, mode):
    rows = [r[mode] for r in reports]
    return dict(theorems=len(rows), solved=sum(r["solved"] for r in rows),
                families=sum(r["families"] for r in rows), tokens=sum(r["tokens"] for r in rows),
                attempts=sum(r["attempts"] for r in rows),
                checks=sum(bool(c["proof"] and not c["error"]) for r in rows for c in r["rows"]),
                seconds=sum(r["seconds"] for r in rows))


def prover_report(prover, validation, cfg, out):
    reports = evaluate(prover, None, validation, {}, cfg, 0.0, False)
    summary = totals(reports, "plain")
    diagnostics = [row["lean"].lower() for report in reports for row in report["plain"]["rows"] if not row["passed"]]
    summary["syntax_errors"] = sum("unexpected token" in msg or "expected token" in msg for msg in diagnostics)
    summary["elaboration_errors"] = sum(any(t in msg for t in ("unknown identifier", "unknown tactic",
                                                               "type mismatch", "failed to synthesize"))
                                        for msg in diagnostics)
    append_json(f"{out}/prover.jsonl", dict(summary=summary, rows=reports))
    log(f"Plain prover validation: {summary}")


def tuned_temperature(prover, validation, table, cfg, path):
    if os.path.exists(path):
        return json.load(open(path))["temperature"]
    candidates = []
    for temperature in cfg["baseline_temperatures"]:
        report = totals(evaluate(prover, None, validation, table, cfg, temperature, False), "plain")
        candidates.append(dict(report, temperature=temperature))
    selected = max(candidates, key=lambda row: (row["families"], row["solved"]))
    with open(path, "w") as f:
        json.dump(dict(selected, candidates=candidates), f, indent=2)
    return selected["temperature"]


def checkpoint_eval(prover, writer, problems, table, cfg, temperature, out, step, final=False):
    from ..eval.steering import audit_program

    reports = evaluate(prover, writer, problems, table, cfg, temperature)
    summary = {mode: totals(reports, mode) for mode in ("plain", "steered")}
    audit = []
    if not final:
        for problem, report in zip(problems, reports):
            best = next((r for r in report["steered"]["rows"] if r["passed"]), None)
            if best is None:
                continue

            def probe(reply, trace=None):
                return grade_attempt(prover, problem, table, reply, cfg["proof_tokens"], 0.0,
                                     audit=trace, require_write=False)

            audit.append(dict(problem=problem.name, **audit_program(best["code"], probe, cfg["audit_fragments"])))
            if len(audit) >= cfg["audit_problems"]:
                break
    path = "final.jsonl" if final else "validation.jsonl"
    append_json(f"{out}/{path}", dict(step=step, temperature=temperature, summary=summary, rows=reports, audit=audit))
    log(f"{'test' if final else 'validation'} at update {step}: {summary}")
    return summary


def append_json(path, record):
    with open(path, "a") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def digest_file(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def frozen_table(prover, inst, construction, out):
    path = f"{out}/table.npz"
    if os.path.exists(path):
        return load_table(path)
    examples = [(statement, p) for _, statement, proofs in construction for p in proofs[:2]]
    log(f"Discovering instructions from {len(examples)} proofs")
    table = build_table(prover, examples, inst["words"], inst["layers"],
                        checkpoint_dir=f"{out}/instruction-progress")
    if not table:
        raise ValueError("No instructions recurred across proofs; expand the construction set")
    save_table(table, path)
    log(f"Saved {len(table)} instructions for the frozen prover")
    return table


def restore_table(source, manifest, out):
    keys = ("model", "prover_digest", "prover_config_digest", "data_digest", "instructions", "split", "lean_data")
    with open(f"{source}/manifest.json") as f:
        saved = json.load(f)
    if any(saved.get(key) != manifest[key] for key in keys):
        raise ValueError("The saved instruction table uses a different prover, dataset, or construction settings")
    table = load_table(f"{source}/table.npz")
    save_table(table, f"{out}/table.npz")
    log(f"Reused {len(table)} discovered instructions from {source}")


def collect_warmup_theorem(prover, entry, table, cfg):
    """Find one verified supervised example and record the attempts that led to it."""
    pr = Problem(prover, *entry)
    word = first_tactic(pr.B)
    ids = prover.tok.encode(word, add_special_tokens=False)
    choices = []
    base = score(prover, pr.ids, ids, None, table, pr.first)[0]
    for name in table:
        if name.rsplit("@", 1)[0] != word:
            continue
        for amount in (1.0, 2.0, 3.0):
            code = f"write({name!r}, {amount})"
            value, errs = score(prover, pr.ids, ids, code, table, pr.first, cap=CAP)
            if value > base and not errs:
                choices.append((value - base, code))
    ranked = sorted(choices, reverse=True)[:cfg["warmup_candidates"]]
    rows = run_proof_batch(prover, pr, table, [code for _, code in ranked], cfg["proof_tokens"])
    lean_and_grade(rows, {pr.name: pr})
    attempts = [dict(row, split="warmup", gain=gain) for (gain, _), row in zip(ranked, rows)]
    return select_warmup_record(prover, entry, table, cfg, attempts, problem=pr), attempts


def select_warmup_record(prover, entry, table, cfg, attempts, problem=None):
    """Use a verified novel route even when the requested B did not materialize."""
    verified = [row for row in attempts if row["passed"] and not row["error"] and row["code"] and row["proof"]]
    if not verified:
        return None
    pr = problem if problem is not None else Problem(prover, *entry)
    family_a = family_of(pr.A, pr.thm)
    eligible = [row for row in verified if family_of(row["proof"], pr.thm) != family_a]
    if not eligible:
        return None
    plain = run_proof(prover, pr, table, None, cfg["proof_tokens"])
    plain_family = family_of(plain["proof"], pr.thm) if plain["proof"] else ()
    eligible = [row for row in eligible if family_of(row["proof"], pr.thm) != plain_family]
    if not eligible:
        return None
    row = max(eligible, key=lambda item: item["follows_target"])
    target = pr.B if row["follows_target"] else row["proof"]
    messages = [{"role": "user", "content": prompt_text(pr.thm, table, pr.A, target)}]
    prompt = prover.view(messages, think=False).text
    return dict(prompt=prompt, completion=f"```python\n{row['code']}\n```<|im_end|>\n",
                statement=pr.name, target="B" if row["follows_target"] else "C")


def atomic_write(path, data):
    pending = f"{path}.tmp"
    with open(pending, "w") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(pending, path)


def warmup(prover, training, table, cfg, out):
    """Save each completed theorem, including attempts that yielded no accepted example."""
    path = f"{out}/warmup"
    progress = f"{out}/warmup-progress"
    os.makedirs(path, exist_ok=True)
    os.makedirs(progress, exist_ok=True)
    records, attempts = [], []
    reused = 0
    warmup_theorems = training[:cfg["warmup_theorems"]]
    bank = f"{out}/table.npz"
    table_digest = digest_file(bank) if os.path.exists(bank) else None
    for index, entry in enumerate(warmup_theorems, 1):
        checkpoint = f"{progress}/{index:05d}.json"
        payload = json.dumps([1, entry, table_digest, cfg["warmup_candidates"], cfg["proof_tokens"]])
        fingerprint = hashlib.sha256(payload.encode()).hexdigest()
        if os.path.exists(checkpoint):
            with open(checkpoint) as f:
                item = json.load(f)
            if item["fingerprint"] != fingerprint:
                raise ValueError(f"Warm-up checkpoint does not match its theorem: {checkpoint}")
            reused += 1
            if item.get("selection_version") != 2:
                item["record"] = select_warmup_record(prover, entry, table, cfg, item["attempts"])
                item["selection_version"] = 2
                atomic_write(checkpoint, json.dumps(item, ensure_ascii=False))
        else:
            record, generated = collect_warmup_theorem(prover, entry, table, cfg)
            item = dict(fingerprint=fingerprint, selection_version=2, record=record, attempts=generated)
            atomic_write(checkpoint, json.dumps(item, ensure_ascii=False))
        if item["record"] is not None:
            records.append(item["record"])
        attempts.extend(item["attempts"])
        if index % 5 == 0 or index == len(warmup_theorems):
            suffix = f" ({reused} restored)" if reused else ""
            log(f"Writer warm-up: {index}/{len(warmup_theorems)} theorems, {len(records)} verified examples{suffix}")
        if len(records) >= cfg.get("warmup_examples", len(warmup_theorems)):
            break
    write_jsonl = lambda target, rows: atomic_write(target, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    write_jsonl(f"{out}/warmup.jsonl", attempts)
    if len(records) < 2:
        raise ValueError("Warm-start needs at least two successful theorems; increase warmup_theorems")
    n_valid = max(1, len(records) // 10)
    write_jsonl(f"{path}/valid.jsonl", records[:n_valid])
    write_jsonl(f"{path}/train.jsonl", records[n_valid:])
    relabeled = sum(row.get("target") == "C" for row in records)
    log(f"Warm-start dataset: {len(records) - n_valid} training and {n_valid} validation examples; "
        f"{relabeled} relabeled as A-to-C")


def target_validation(prover, writer, entries, table, cfg, continuation):
    cases = [Problem(prover, *entry, continuation=continuation) for entry in entries]
    if continuation:
        cases = [p for p in cases if p.prefix]
    if not cases:
        raise ValueError("No held-out targeted pairs for the current curriculum stage")
    reports = evaluate(prover, writer, cases, table, cfg, 0.0)
    return sum(any(r["passed"] and r["follows_target"] for r in x["steered"]["rows"])
               for x in reports) / len(cases)


STARTER_PATHS = ("examples/steering/redirect_simplification.py", "examples/steering/route_arithmetic.py")


def behavior_messages(pr, table, prior, starter, baseline, group, slot):
    messages = pr.messages(table, prior)
    parts = ["Here is a legal example of composing instructions. Adapt the structure to this theorem.\n"
             f"```python\n{starter.rstrip()}\n```",
             f"Without steering the frozen prover wrote:\n{baseline['proof'][:600]}\n"
             f"Lean reported:\n{baseline['lean'][:500]}"]
    failed = next((row for row in reversed(group) if row.get("_verdict") and not row["_verdict"][0]), None)
    if failed:
        parts.append(f"A failed retry used:\n{failed['code'][:400]}\n"
                     f"It produced:\n{failed['proof'][:600]}\nLean reported:\n{failed['_verdict'][1][:500]}")
    choices = ("Combine writes that serve different roles in the proof.",
               "Use a read to choose between two useful writes.",
               "Try a different lemma or tactic direction from the failed proof.",
               "Use a read from an earlier layer to control a later write.")
    parts.append(choices[slot % len(choices)] + " Return a different program from any program shown above.")
    messages[-1]["content"] += "\n\n" + "\n\n".join(parts)
    return messages


def select_unsolved(prover, training, table, limit, count, rng, cache, path, used, audit, capture_tokens=False):
    """Screen only training theorems and retain the exact greedy baseline across restarts."""
    entries = rng.sample(training, len(training))
    entries.sort(key=lambda entry: (entry[0] in used, entry[0] not in audit, entry[0] not in cache))
    selected = []
    for name, statement, A, _ in entries:
        if name in cache and cache[name]["passed"]:
            continue
        pr = Problem(prover, name, statement, A)
        if name not in cache or (capture_tokens and "proof_token_ids" not in cache[name]):
            saved = audit.get(name)
            baseline = dict(saved["plain"]) if saved and saved["statement"] == pr.thm and not capture_tokens else None
            if baseline is None:
                options = {"capture_tokens": True} if capture_tokens else {}
                baseline = run_proof(prover, pr, table, None, limit, **options)
            lean_and_grade([baseline], {name: pr})
            diagnostic = baseline["lean"]
            if baseline["error"] or (baseline["proof"] and not baseline["passed"] and
                                    not diagnostic.startswith("proof.lean:")):
                raise RuntimeError(f"Could not screen {name}: {baseline['error'] or diagnostic}")
            if not baseline["proof"]:
                baseline["lean"] = "The prover produced no proof."
            cache[name] = baseline
            atomic_write(path, json.dumps(cache, ensure_ascii=False) + "\n")
            log(f"Unsteered {name}: {'verified' if baseline['passed'] else 'failed'}")
        if not cache[name]["passed"]:
            selected.append((pr, cache[name]))
            if len(selected) == count:
                break
    return selected


def train(prover, writer, training, validation, targeted, table, cfg, out, state, temperature):
    import mlx.core as mx

    learner = Learner(writer, cfg)
    replay_path = f"{out}/replay.jsonl"
    replay = [json.loads(line) for line in open(replay_path)] if os.path.exists(replay_path) else []
    schedule = cfg.get("stage_schedule")
    measure = not cfg.get("defer_eval", False)
    proof_limit = cfg.get("train_proof_tokens") or cfg["proof_tokens"]
    behavior = cfg.get("unsolved_only", False)
    starters = [open(path).read() for path in STARTER_PATHS] if behavior else []
    baseline_path = f"{out}/unsteered.json"
    baselines = json.load(open(baseline_path)) if behavior and os.path.exists(baseline_path) else {}
    used = set(state.get("used_theorems", []))
    audit = cfg.get("matched_audit", {})
    metrics_path = f"{out}/reward-metrics"
    os.makedirs(metrics_path, exist_ok=True)
    log(f"Training updates {state['step'] + 1}–{cfg['steps']}; "
        f"{cfg['problems']} theorems × {cfg['group']} programs per update")
    if not state["step"] and measure:
        initial = checkpoint_eval(prover, writer, validation, table, cfg, temperature, out, 0)
        steered, plain = initial["steered"], initial["plain"]
        state.update(best_rank=[steered["solved"] >= plain["solved"], steered["families"], steered["solved"]],
                     best_step=0)
    for step in range(state["step"] + 1, cfg["steps"] + 1):
        started = time.monotonic()
        mx.random.seed(cfg["seed"] + step)
        rng = random.Random(cfg["seed"] + step)
        stage = schedule[(step - 1) % len(schedule)] if schedule else state.get("stage", "continuation")
        problems, rows, prompts = {}, [], []
        eligible = [entry for entry in training if initial_prefix(entry[3])] if stage == "continuation" else training
        if not eligible:
            raise ValueError("No verified proof pairs with a continuation prefix")
        if behavior:
            selected = select_unsolved(prover, training, table, proof_limit, cfg["problems"],
                                       rng, baselines, baseline_path, used, audit)
            if not selected:
                raise ValueError("No training theorems remain unsolved by the frozen prover")
        else:
            selected = []
            for name, statement, A, B in rng.sample(eligible, min(len(eligible), cfg["problems"])):
                target = B if stage != "explore" or rng.random() < cfg["targeted_replay"] else ""
                selected.append((Problem(prover, name, statement, A, target,
                                         stage == "continuation"), None))
        log(f"Update {step}: sampling {len(selected) * cfg['group']} programs ({stage})")
        proposed = skipped = 0
        for i, (pr, baseline) in enumerate(selected):
            problems[pr.name] = pr
            prior = []
            group = []
            seen = set()
            cached = ({baseline["proof"]: (False, baseline["lean"], [])} if baseline else {})
            for offset in range(0, cfg["group"], cfg["rollout_batch"]):
                width = min(cfg["rollout_batch"], cfg["group"] - offset)
                if behavior:
                    prompts_batch = [writer.view(behavior_messages(
                        pr, table, prior, starters[(i + step - 1) % len(starters)], baseline, group, slot),
                        think=False).ids for slot in range(offset, offset + width)]
                else:
                    prompt_ids = writer.view(pr.messages(table, prior), think=False).ids
                    prompts_batch = [prompt_ids] * width
                completions = writer.generate_batch(prompts_batch, cfg["max_tokens"], cfg["temperature"])
                proposed += len(completions)
                if behavior:
                    accepted = []
                    for completion, prompt_ids in zip(completions, prompts_batch):
                        code = code_of(completion[0])
                        if code and code in seen:
                            skipped += 1
                            continue
                        seen.add(code)
                        accepted.append((completion, prompt_ids))
                    if not accepted:
                        continue
                    completions, prompts_batch = zip(*accepted)
                wave = run_proof_batch(prover, pr, table, [reply for reply, _ in completions], proof_limit)
                for row, (_, tokens) in zip(wave, completions):
                    row.update(split="train", stage=stage, step=step, writer_tokens=tokens)
                prompts.extend(prompts_batch)
                group.extend(wave)
                if not pr.B:
                    items = [(str(i), pr.thm, r["proof"]) for i, r in enumerate(wave)
                             if r["proof"] and not r["error"] and r["proof"] not in cached]
                    for key, verdict in check_unique(items, canonical=True).items():
                        cached[wave[int(key)]["proof"]] = verdict
                    for row in wave:
                        if row["proof"] and not row["error"]:
                            row["_verdict"] = cached[row["proof"]]
                        if row.get("_verdict", (False,))[0]:
                            family = family_of(row["_verdict"][3], pr.thm)
                            if family not in prior:
                                prior.append(family)
            rows.extend(group)
        lean_and_grade(rows, problems)
        if behavior:
            grade_against_baseline(rows, {pr.name: baseline for pr, baseline in selected})
        advantages(rows, problems, anchor_zero=behavior)
        new = [] if behavior else relabel(rows, problems, cfg["relabel_below"], step)
        for row in new:
            append_json(replay_path, row)
        replay.extend(new)
        items = learn_items(writer, rows, prompts, replay, cfg, table, rng)
        norm = learner.step(items)
        learner.save(f"{out}/checkpoints/{step}", cfg["start"])
        for row in rows:
            append_json(f"{out}/samples.jsonl", row)
        passed = sum(r["passed"] for r in rows)
        tokens = sum(row["writer_tokens"] + row["proof_tokens"] for row in rows)
        elapsed = time.monotonic() - started
        metrics = dict(reward_metrics(rows), update=step, stage=stage, elapsed_seconds=elapsed,
                       gradient_norm=norm, training_examples=len(items),
                       nonzero_advantage=sum(bool(row.get("advantage")) for row in rows),
                       targeted_theorems=sum(bool(problem.B) for problem in problems.values()))
        if behavior:
            metrics.update(proposed_programs=proposed, skipped_duplicate_programs=skipped,
                           changed_proofs=sum(row["proof_changed"] for row in rows),
                           duplicate_proofs=sum(row["duplicate_proof"] for row in rows))
            log(f"Proposed {proposed} programs; skipped {skipped} exact duplicates before proof generation; "
                f"{metrics['changed_proofs']} changed the proof")
        atomic_write(f"{metrics_path}/{step:05d}.json", json.dumps(metrics, indent=2) + "\n")
        log(f"Update {step}, {stage}: {passed}/{len(rows)} verified; {tokens / elapsed:.1f} generated tokens/s "
            f"end to end; gradient norm {norm:.3g}")
        log(f"Reward triggers: {metrics['triggers']}; zero reward: {metrics['zero_reward']}; "
            f"runtime errors: {metrics['runtime_errors']}; nonzero advantage: {metrics['nonzero_advantage']}")

        state.update(step=step, stage=stage)
        if behavior:
            used.update(problems)
            state["used_theorems"] = sorted(used)
        if measure and (step % cfg["test_every"] == 0 or step == cfg["steps"]):
            summary = checkpoint_eval(prover, writer, validation, table, cfg, temperature, out, step)
            steered, plain = summary["steered"], summary["plain"]
            rank = [steered["solved"] >= plain["solved"], steered["families"], steered["solved"]]
            if rank > state.get("best_rank", []):
                state.update(best_rank=rank, best_step=step)
            if not schedule and stage != "explore":
                rate = target_validation(prover, writer, targeted, table, cfg, stage == "continuation")
                log(f"Targeted validation solve rate for {stage}: {rate:.1%}")
                if rate >= cfg["promote_solve_rate"]:
                    state["stage"] = "translate" if stage == "continuation" else "explore"
        with open(f"{out}/state.tmp", "w") as f:
            json.dump(state, f)
        os.replace(f"{out}/state.tmp", f"{out}/state.json")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="telepathy/finetune/rl.yaml")
    parser.add_argument("--stage", choices=("prover", "warmup", "train", "validation", "test", "composition-test"),
                        default="train")
    parser.add_argument("--set", action="append", default=[])
    args = parser.parse_args(argv)
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    for override in args.set:
        key, value = override.split("=", 1)
        cfg[key] = yaml.safe_load(value)
    if cfg["rollout_batch"] < 1 or cfg["gradient_batch"] < 1:
        parser.error("rollout_batch and gradient_batch must be positive")
    schedule = cfg.get("stage_schedule")
    if schedule and (not isinstance(schedule, list) or
                     any(stage not in ("continuation", "translate", "explore") for stage in schedule)):
        parser.error("stage_schedule must list continuation, translate, or explore")
    if args.stage == "train" and cfg.get("defer_eval") and not schedule:
        parser.error("defer_eval needs an explicit stage_schedule")
    if cfg.get("unsolved_only") and schedule != ["explore"] and args.stage == "train":
        parser.error("unsolved_only requires stage_schedule=[explore]")
    if cfg.get("compose") and (not cfg.get("unsolved_only") or cfg["temperature"] <= 0):
        parser.error("compose requires unsolved_only and positive temperature")
    if cfg.get("grow"):
        if not cfg.get("compose") or cfg.get("growth_rounds", 0) < 1 or cfg.get("min_writes", 0) < 1:
            parser.error("grow requires compose and positive growth_rounds and min_writes")
        if cfg.get("growth_seed_problem") and not cfg.get("growth_seed_writes"):
            parser.error("growth_seed_problem requires growth_seed_writes")
    if cfg.get("episode_tool"):
        cfg.setdefault("tool_gradient_passes", 2)
        if not cfg.get("grow") or not 0 <= cfg["tool_gradient_passes"] <= 3:
            parser.error("episode_tool requires growth training and 0–3 gradient passes")
    if cfg.get("archive_search"):
        if (not cfg.get("grow") or min(cfg.get(key, 0) for key in
                ("archive_epochs", "archive_cases", "archive_trials", "archive_width",
                 "features_per_layer", "train_proof_tokens", "group")) < 1 or cfg.get("table_source")):
            parser.error("archive_search requires growth training and valid search and feature budgets")
        panel = cfg.get("archive_panel")
        if panel and (not isinstance(panel, list) or len(set(panel)) != cfg["archive_cases"] or
                      len(panel) != cfg["archive_cases"]):
            parser.error("archive_panel must name archive_cases distinct training theorems")
        proposals = cfg.get("archive_python_edits", 0)
        if type(proposals) is not int or not 0 <= proposals <= 4:
            parser.error("archive_python_edits must be between 0 and 4")
        if proposals and not cfg.get("archive_vectorized"):
            parser.error("archive_python_edits requires archive_vectorized")
        if cfg.get("archive_program_diffs"):
            if not cfg.get("archive_vectorized"):
                parser.error("archive_program_diffs requires archive_vectorized")
            tokens = cfg.get("archive_program_tokens", 160)
            if type(tokens) is not int or not 1 <= tokens <= 256:
                parser.error("archive_program_tokens must be between 1 and 256")
    if args.stage == "composition-test" and not cfg.get("compose"):
        parser.error("composition-test requires compose")
    main_cfg, _ = settings([])
    inst = main_cfg["instructions"]
    cfg["feature_layers"] = inst["layers"]
    out = cfg["out"]
    os.makedirs(out, exist_ok=True)

    from ..model.live import Live

    state_path = f"{out}/state.json"
    state = json.load(open(state_path)) if os.path.exists(state_path) else dict(step=0)
    model_path = main_cfg["model_path"]
    if args.stage == "prover":
        prover = Live(model_path, cfg["prover"])
        prover.model.freeze()
        prover.model.eval()
        rows = held_out(main_cfg["ftlean"], cfg["validation_theorems"])
        if not rows:
            raise ValueError("No held-out theorems for prover validation")
        prover_report(prover, [Problem(prover, *row) for row in rows.items()], cfg, out)
        return
    prover_weights = os.path.join(cfg["prover"], "adapters.safetensors")
    manifest = dict(model=model_path, prover_digest=digest_file(prover_weights), instructions=inst,
                    prover_config_digest=digest_file(os.path.join(cfg["prover"], "adapter_config.json")),
                    data_digest={path: digest_file(path) for path in (
                        WORKBOOK, "runs/ft_lean/data/train.jsonl", "runs/ft_lean/data/valid.jsonl")},
                    split={key: cfg[key] for key in ("construction_theorems",
                                                     "validation_theorems", "test_theorems", "seed")},
                    lean_data=main_cfg["ftlean"],
                    settings={key: cfg[key] for key in ("eval_tokens", "eval_checks",
                                                       "proof_tokens", "baseline_temperatures")})
    manifest_path = f"{out}/manifest.json"
    saved_manifest = json.load(open(manifest_path)) if os.path.exists(manifest_path) else None
    if saved_manifest is None or args.stage == "train":
        manifest["reward_version"] = ARCHIVE_REWARD_VERSION if cfg.get("archive_search") else REWARD_VERSION
    elif saved_manifest and "reward_version" in saved_manifest:
        manifest["reward_version"] = saved_manifest["reward_version"]
    if args.stage in ("validation", "test") and saved_manifest and "behavior_training" in saved_manifest:
        manifest["behavior_training"] = saved_manifest["behavior_training"]
    elif cfg.get("unsolved_only"):
        manifest["behavior_training"] = dict(
            proof_tokens=cfg.get("train_proof_tokens") or cfg["proof_tokens"],
            starters={path: digest_file(path) for path in STARTER_PATHS})
        if cfg.get("compose"):
            manifest["behavior_training"]["compose"] = True
        if cfg.get("grow"):
            manifest["behavior_training"]["growth"] = {
                key: cfg.get(key) for key in ("growth_rounds", "min_writes", "growth_seed_problem",
                                              "growth_seed_writes", "group", "temperature")}
            manifest["behavior_training"]["starting_writer_digest"] = digest_file(
                os.path.join(cfg["start"], "adapters.safetensors"))
            if cfg.get("episode_tool"):
                from ..instructions.episode import SELECTION_VERSION

                manifest["behavior_training"]["instruction_tool"] = dict(
                    selection_version=SELECTION_VERSION, gradient_passes=cfg["tool_gradient_passes"])
            if cfg.get("archive_search"):
                from ..instructions.features import FEATURE_VERSION

                manifest["behavior_training"]["archive"] = dict(
                    feature_version=FEATURE_VERSION, feature_scope="theorem", proof_families=FAMILY_VERSION,
                    **{key: cfg.get(key) for key in ("archive_epochs", "archive_cases", "archive_trials", "archive_width",
                                                   "archive_panel", "features_per_layer")})
                for key in ("archive_vectorized", "archive_python_edits"):
                    if cfg.get(key):
                        manifest["behavior_training"]["archive"][key] = cfg[key]
                if cfg.get("archive_program_diffs"):
                    manifest["behavior_training"]["archive"].update(
                        archive_program_diffs=True, archive_program_tokens=cfg.get("archive_program_tokens", 160))
    if cfg.get("baseline_audit") and cfg.get("unsolved_only"):
        audit_path = cfg["baseline_audit"]
        with open(f"{audit_path}/manifest.json") as f:
            audit_manifest = json.load(f)
        if (any(audit_manifest.get(key) != manifest[key]
                for key in ("model", "prover_digest", "prover_config_digest")) or
                audit_manifest["proof_tokens"] != manifest["behavior_training"]["proof_tokens"]):
            raise ValueError("The baseline audit uses a different prover or token limit")
        with open(f"{audit_path}/results.json") as f:
            cfg["matched_audit"] = {row["problem"]: row for row in json.load(f)
                                    if not row["prefix"] and not row["plain"]["error"]}
    if cfg.get("baseline_source") and cfg.get("compose"):
        source = cfg["baseline_source"]
        with open(f"{source}/manifest.json") as f:
            baseline_manifest = json.load(f)
        if (any(baseline_manifest.get(key) != manifest[key]
                for key in ("model", "prover_digest", "prover_config_digest", "data_digest", "split")) or
                baseline_manifest.get("behavior_training", {}).get("proof_tokens") !=
                manifest["behavior_training"]["proof_tokens"]):
            raise ValueError("The saved unsteered attempts use different model, data, or decoding inputs")
        with open(f"{source}/unsteered.json") as f:
            cfg["matched_baselines"] = json.load(f)
    if os.path.exists(manifest_path):
        if saved_manifest != manifest:
            raise ValueError("Prover, instruction settings, or theorem split changed; choose a new out directory")
    else:
        if os.path.exists(f"{out}/table.npz"):
            raise ValueError("Instruction table has no run manifest; choose a new out directory")
        with open(manifest_path, "w") as f:
            json.dump(manifest, f, indent=2)

    prover = Live(model_path, cfg["prover"])
    prover.model.freeze()
    prover.model.eval()
    construction, raw_training = split_pairs(
        pairs(main_cfg["ftlean"], 100000, seed=cfg["seed"]),
        cfg["construction_theorems"])
    if cfg.get("table_source") and not os.path.exists(f"{out}/table.npz"):
        restore_table(cfg["table_source"], manifest, out)
    if cfg.get("archive_search"):
        training = [(name, statement, *proofs[:2]) for name, statement, proofs in raw_training]
        table = {}
    else:
        table = frozen_table(prover, inst, construction, out)
        words = {name.rsplit("@", 1)[0] for name in table}
        training = [p for row in raw_training if (p := a_and_b(row, words))]
    if args.stage == "warmup":
        warmup(prover, training, table, cfg, out)
        return

    held = list(held_out(main_cfg["ftlean"], cfg["validation_theorems"] + cfg["test_theorems"]).items())
    if len(held) != cfg["validation_theorems"] + cfg["test_theorems"]:
        raise ValueError("Not enough disjoint validation and test theorems")
    if args.stage == "composition-test":
        from .compositions import evaluate_compositions

        evaluate_compositions(prover, model_path, held[cfg["validation_theorems"]:], table, cfg, out, state["step"])
        return
    validation = [Problem(prover, *row) for row in held[:cfg["validation_theorems"]]]
    defer = args.stage == "train" and cfg.get("defer_eval")
    temperature = None if defer else tuned_temperature(prover, validation, table, cfg, f"{out}/baseline.json")
    checkpoint_step = state.get("best_step", state["step"]) if args.stage == "test" else state["step"]
    checkpoint = f"{out}/checkpoints/{checkpoint_step}/adapters" if checkpoint_step else cfg["start"]
    writer = Live(model_path, checkpoint)
    if args.stage == "train":
        if not training:
            raise ValueError("No training theorem pairs use the discovered instructions")
        if cfg.get("archive_search"):
            from .archive import train_archive

            train_archive(prover, writer, training, cfg, out, state)
            return
        if cfg.get("grow"):
            from .growth import train_growth

            train_growth(prover, writer, training, table, cfg, out, state)
            return
        if cfg.get("compose"):
            from .compositions import train_compositions

            train_compositions(prover, writer, training, table, cfg, out, state)
            return
        targeted = [] if cfg.get("unsolved_only") else [
            p for row in pairs(main_cfg["ftlean"], 100000, seed=cfg["seed"], partition="valid")
            if (p := a_and_b(row, words))]
        targeted.sort(key=lambda row: not initial_prefix(row[3]))
        train(prover, writer, training, validation, targeted[:cfg["validation_theorems"]],
              table, cfg, out, state, temperature)
    else:
        cases = ([Problem(prover, *row) for row in held[cfg["validation_theorems"]:]]
                 if args.stage == "test" else validation)
        checkpoint_eval(prover, writer, cases, table, cfg, temperature, out, checkpoint_step,
                        final=args.stage == "test")


if __name__ == "__main__":
    main()
