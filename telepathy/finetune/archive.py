"""Search several steering programs and train on the checked sibling edits."""
import ast
import json
import math
import random
import time
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path

from ..instructions.episode import TOOL, call_tool, select_features
from ..instructions.features import discover_theorem
from ..instructions.table import save_table
from ..model.forward import menu_nll
from ..programs.grade import ARCHIVE_REWARD_VERSION, proof_key
from ..programs.vector import compile_program
from ..setup.log import log
from .compositions import composition_reward, rollout_codes, sample_choices
from .growth import NOOP_COST, Write, render, same_proof
from .rl import Learner, Problem, atomic_write, code_of, lean_and_grade, run_proof, select_unsolved


def actions(program, bank):
    used = {op.name for op in program}
    for name, entry in bank.items():
        if name in used:
            continue
        for strength in (1.0, -1.0):
            yield f"Write {name} at {strength:g}", program + (Write(name, strength),)
        gate = next((op.name for op in program if bank[op.name][0] < entry[0]), None)
        if gate:
            yield f"Write {name} when {gate} is positive", program + (Write(name, 1.0, gate),)
    for i, op in enumerate(program):
        yield f"Reverse {op.name}", program[:i] + (replace(op, strength=-op.strength),) + program[i + 1:]
        if len(program) > 1:
            yield f"Remove the write to {op.name}", program[:i] + program[i + 1:]
        if op.gate:
            yield f"Remove the gate on {op.name}", program[:i] + (replace(op, gate=None),) + program[i + 1:]


def python_edit(parent, reply, bank):
    """Turn a validated Python write into an append or a replacement by target."""
    source = code_of(reply)
    if len(source) > 4096:
        return None
    try:
        compiled = compile_program(source, bank)
        (statement,) = ast.parse(source).body
        if len(compiled) != 1 or not isinstance(statement, ast.Expr):
            return None
        target, amount = statement.value.args
        if not isinstance(amount, ast.ListComp):
            return None
        patch = Write(target.value, 1.0, expression=ast.unparse(amount))
        child = tuple(patch if op.name == patch.name else op for op in parent)
        if not any(op.name == patch.name for op in parent):
            child = (*parent, patch)
        compile_program(render(child), bank)
        return child
    except (SyntaxError, ValueError):
        return None


def propose_python_edits(writer, parents, nodes, problem, bank, history, count, temperature):
    if not count:
        return {}
    names = ", ".join(f"{name} (layer {entry[0]})" for name, entry in bank.items())
    early, target = min(bank, key=lambda n: bank[n][0]), max(bank, key=lambda n: bank[n][0])
    prompts = []
    for parent in parents:
        row = nodes[parent]
        prompt = (f"Theorem:\n{problem.thm}\nCurrent program:\n{render(parent)}\n"
                  f"Proof:\n{row['proof'][:600]}\nLean feedback:\n{row['lean'][:450]}\n"
                  f"Features: {names}.\n"
                  "Propose one new or replacement write using a Python list comprehension. "
                  "Read signals from the target layer or an earlier layer. Combine reads with zip, "
                  "and use arithmetic, comparisons, and if/else. Return one write(...) line. Example:\n"
                  f"write({target!r}, [2.0 if x > 0 and not reply else 0.0 "
                  f"for x, reply in zip(read({early!r}), in_reply)])")
        prompts.append(writer.view([*history, {"role": "user", "content": prompt}], think=False, tools=[TOOL]).ids)
    replies = writer.generate_batch([ids for ids in prompts for _ in range(count)], 128, temperature)
    edits = {}
    for i, parent in enumerate(parents):
        for reply, _ in replies[i * count:(i + 1) * count]:
            child = python_edit(parent, reply, bank)
            if child is not None and child != parent:
                edits.setdefault(parent, {})[child] = code_of(reply)
    return edits


def signature(row):
    return tuple(row["family"]) if row["passed"] else ()


ROBUST_ROUTE_BONUS = 2.0
STRENGTH_SCALES = (0.8, 1.2)
PROOF_WRAPPERS = {"have", "let", "show", "exact", "refine", "refine'"}


def output_displacement(parent, child):
    """Cosine distance between sparse vectors of proof tokens and adjacent token pairs."""
    if not child or child == parent:
        return 0.0
    if not parent:
        return 1.0
    before, after = Counter(parent), Counter(child)
    before.update(zip(parent, parent[1:]))
    after.update(zip(child, child[1:]))
    overlap = sum(count * after[term] for term, count in before.items())
    scale = math.hypot(*before.values()) * math.hypot(*after.values())
    return max(0.0, 1.0 - overlap / scale)


def route_signature(row):
    """Ignore common proof scaffolding when comparing verified routes."""
    family = signature(row)
    return tuple(part for part in family if part.split(":", 1)[-1] not in PROOF_WRAPPERS) or family


def robust_families(routes, execute):
    """Recheck representative programs at two nearby write strengths."""
    if len(routes) < 2:
        return set(), 0
    variants = {
        family: [tuple(replace(op, strength=op.strength * scale) for op in program)
                 for scale in STRENGTH_SCALES]
        for family, program in routes.items()
    }
    programs = list(dict.fromkeys(program for group in variants.values() for program in group))
    results = execute(programs)
    winners = {routes[family] for family, group in variants.items()
               if all(route_signature(results[program]) == family for program in group)}
    return winners, len(programs)


def frontier(nodes, expanded, width):
    def quality(program):
        row = nodes[program]
        return (bool(row["passed"]), bool(row["proof"]), -len(program))

    pool = [p for p, r in nodes.items() if p not in expanded and not r["error"]]
    pool.sort(key=quality, reverse=True)
    if len(pool) <= width:
        return pool
    selected = [pool[0]]
    rest = pool[1:]
    for _ in range(width - 1):
        def diversity(program):
            families = {signature(nodes[p]) for p in selected}
            family = signature(nodes[program])
            distinct = min(len(set(program) ^ set(other)) for other in selected)
            return (bool(family and family not in families), distinct, quality(program))
        alternative = max(rest, key=diversity)
        selected.append(alternative)
        rest.remove(alternative)
    return selected


def training_items(groups):
    """Back up checked rewards to ancestors, then contrast the sibling actions."""
    values, examples = {}, []
    for parent, ids, tokens, children in reversed(groups):
        returns = [reward + 0.8 * max(0.0, values.get(child, 0.0)) for _, child, reward in children]
        if not returns:
            continue
        values[parent] = max(values.get(parent, float("-inf")), max(returns))
        mean = sum(returns) / (1 + len(returns))
        weights = dict((token, (value - mean) / len(returns))
                       for (token, _, _), value in zip(children, returns))
        if any(weights.values()):
            examples.append((ids, tokens, [weights.get(token, 0.0) for token in tokens]))
    return examples, values


def search_episode(prover, writer, problem, cfg, rng, table_path, save, baseline=None):
    budget, width = cfg["archive_trials"], cfg["archive_width"]
    limit = cfg["train_proof_tokens"]
    if baseline is None or "proof_token_ids" not in baseline:
        log(f"{problem.name}: prompting the frozen prover before discovering features")
        baseline = run_proof(prover, problem, {}, None, limit, capture_tokens=True)
        lean_and_grade([baseline], {problem.name: problem})
    verdict_cache = {}

    def inspect(count):
        table, activation = discover_theorem(prover, problem, baseline["proof_token_ids"], cfg["feature_layers"],
                                             cfg["features_per_layer"])
        log(f"{problem.name}: discovered {len(table)} local features from this prompt and attempt")
        return select_features(table, activation, count, rng)

    bank, history, _ = call_tool(writer, prover, problem, {}, 0, rng, cfg["temperature"], inspect=inspect)
    save_table(bank, table_path)
    root = (Write(next(iter(bank)), 1.0),)

    def execute_rows(codes, scales=None):
        # The complete episode bank is fixed across sibling batches.
        options = {"steering_scales": scales} if scales is not None else {}
        return rollout_codes(prover, problem, codes, bank, limit, cfg["rollout_batch"],
                             verdict_cache=verdict_cache, vectorized=cfg.get("archive_vectorized", False),
                             **options)

    def execute(programs):
        return dict(zip(programs, execute_rows([render(p) for p in programs]), strict=True))

    seed = render(root)
    starter, = execute_rows([seed])
    record = dict(problem=problem.name, statement=problem.thm, baseline=baseline, starter=starter,
                  instruction_tool=history, local_instruction_table=table_path.name,
                  reward_version=ARCHIVE_REWARD_VERSION, rounds=[])
    if cfg.get("archive_program_diffs"):
        from .program_search import search

        return search(writer, problem, cfg, rng, bank, history, seed, record, execute_rows, save)
    nodes = {root: starter}
    seen_proofs = {signature(baseline), signature(nodes[root])}
    seen_outputs = {proof_key(baseline), proof_key(nodes[root])}
    save(record)
    expanded, groups, checked = set(), [], 0
    trial_records = {}
    log(f"{problem.name}: selected {len(bank)} local activation features")
    while checked < budget:
        parents = frontier(nodes, expanded, min(width, budget - checked))
        if not parents:
            break
        wave, allocated = [], set()
        proposals = propose_python_edits(writer, parents, nodes, problem, bank, history,
                                         cfg.get("archive_python_edits", 0), cfg["temperature"])
        for index, parent in enumerate(parents):
            expanded.add(parent)
            moves = [(label, p) for label, p in actions(parent, bank) if p not in nodes and p not in allocated]
            rng.shuffle(moves)
            custom = [(source, child) for child, source in proposals.get(parent, {}).items()
                      if child not in nodes and child not in allocated]
            moves = custom + [move for move in moves if move[1] not in proposals.get(parent, {})][:24 - len(custom)]
            if not moves:
                continue
            if custom:
                rng.shuffle(moves)
            labels = {chr(65 + i): move for i, move in enumerate(moves)}
            row = nodes[parent]
            choices = "\n".join(f"{letter}. {move[0]}" for letter, move in labels.items())
            prompt = (f"Theorem:\n{problem.thm}\n\nCurrent program:\n{render(parent)}\n\n"
                      f"Proof:\n{row['proof'][:600]}\nLean feedback:\n{row['lean'][:450]}\n\n"
                      f"Choose one legal edit that may open a different proof route. Reply with a letter.\n{choices}")
            count = min(cfg["group"], (budget - checked + len(parents) - 1 - index) // len(parents))
            ids, _, picked = sample_choices(writer, prompt, labels, count, rng, cfg["temperature"], history, [TOOL])
            allocated.update(move[1] for _, _, move, _ in picked)
            tokens = [writer.tok.encode(letter, add_special_tokens=False)[0] for letter in labels]
            wave.append((parent, ids, tokens, picked))
        children = [move[1] for _, _, _, picked in wave for _, _, move, _ in picked]
        if not children:
            continue
        results = execute(children)
        checked += len(children)
        for parent, ids, tokens, picked in wave:
            trials, edges = [], []
            for label, token, (description, child), score in picked:
                row = results[child]
                proof = proof_key(row)
                displacement = output_displacement(proof_key(nodes[parent]), proof)
                dense, complete, novel = composition_reward(row, [baseline, nodes[parent]], seen_outputs)
                seen_outputs.add(proof)
                fam = signature(row)
                if fam in seen_proofs:
                    novel = complete = 0
                if fam:
                    seen_proofs.add(fam)
                before = {op.name: op for op in parent}
                changed = [i for i, op in enumerate(child, 1) if before.get(op.name) != op]
                penalty = NOOP_COST * sum(i not in row["write_lines"] or same_proof(nodes[parent], row) for i in changed)
                dense = dense * displacement if not penalty else 0.0
                net = dense + complete + novel - penalty
                trial = dict(letter=label, edit=description, logprob=score, result=row,
                             rewards=[dense, complete, novel], displacement=displacement,
                             noop_penalty=penalty, robust_reward=0.0, net_reward=net)
                trial_records[child] = trial
                trials.append(trial)
                edges.append((token, child, net))
            groups.append((parent, ids, tokens, edges))
            record["rounds"].append(dict(parent=render(parent), trials=trials))
        nodes.update(results)
        save(record)
        log(f"{problem.name}: {checked}/{budget} edits checked; {len(seen_proofs - {()})} verified families")

    archive = {}
    for p in sorted(nodes, key=len):
        if signature(nodes[p]) and signature(nodes[p]) != signature(baseline):
            archive.setdefault(signature(nodes[p]), p)
    routes = {}
    for program in archive.values():
        family = route_signature(nodes[program])
        trial = trial_records.get(program)
        if trial and not trial["noop_penalty"] and family != route_signature(baseline):
            routes.setdefault(family, program)
    if len(routes) >= 2:
        log(f"{problem.name}: rechecking {len(routes)} verified routes at nearby steering strengths")
    stable, checks = robust_families(routes, execute)
    if len(stable) >= 2:
        for program in stable:
            trial = trial_records[program]
            trial["robust_reward"] = ROBUST_ROUTE_BONUS
            trial["net_reward"] += ROBUST_ROUTE_BONUS
    record["archive"] = [dict(program=[asdict(op) for op in p], proof=nodes[p],
                              robust=p in stable) for p in archive.values()]
    record.update(edits_checked=checked, robust_families=len(stable), robustness_checks=checks)
    save(record)
    updated = [(parent, ids, tokens, [(token, child, trial_records[child]["net_reward"])
                                      for token, child, _ in children])
               for parent, ids, tokens, children in groups]
    return record, training_items(updated)[0]


def train_archive(prover, writer, training, cfg, out, state):
    import mlx.core as mx

    out = Path(out)
    path = out / "unsteered.json"
    cache = json.loads(path.read_text()) if path.exists() else cfg.get("matched_baselines", {})
    learner = Learner(writer, cfg)
    panel_size = cfg["archive_cases"]
    panel = list(state.get("panel") or [])
    requested = cfg.get("archive_panel") or []
    if not panel and requested:
        pool = [entry for entry in training if entry[0] in requested]
        matched = select_unsolved(prover, pool, {}, cfg["train_proof_tokens"], panel_size,
                                 random.Random(cfg["seed"]), cache, path, set(), {}, capture_tokens=True)
        if len(matched) != panel_size:
            raise ValueError("Could not assemble the archive training panel")
        panel = list(requested)
        atomic_write(path, json.dumps(cache, ensure_ascii=False) + "\n")
    statements = {name: statement for name, statement, _, _ in training}
    log(f"Archive training: {cfg['archive_epochs']} epochs over {panel_size} theorems")
    for step in range(state["step"] + 1, cfg["archive_epochs"] * panel_size + 1):
        episode_start = time.perf_counter()
        index = (step - 1) % panel_size
        if index == len(panel):
            selected = set(panel)
            remaining = [entry for entry in training if entry[0] not in selected]
            matched = select_unsolved(prover, remaining, {}, cfg["train_proof_tokens"], 1,
                                     random.Random(cfg["seed"] + step), cache, path, set(), {},
                                     capture_tokens=True)
            if not matched:
                raise ValueError("Could not complete the archive training panel")
            panel.append(matched[0][0].name)
        name = panel[index]
        rng = random.Random(cfg["seed"] + step)
        problem = Problem(prover, name, statements[name])
        target = out / f"{step:04d}-{name}.json"
        def save(record):
            atomic_write(target, json.dumps(record, indent=2) + "\n")
        record, items = search_episode(prover, writer, problem, cfg, rng, target.with_suffix(".npz"), save,
                                       baseline=cache.get(name))
        for i, row in enumerate(record["archive"], 1):
            code = row.get("source")
            if code is None:
                code = render(tuple(Write(**op) for op in row["program"]))
            atomic_write(target.with_name(f"{target.stem}-{i}.py"), code + "\n")
        update_start = time.perf_counter()
        record["batch_losses"] = []

        def report_batch(loss):
            record["batch_losses"].append(loss)
            save(record)

        loss = None if record.get("policy_mode") == "program_diff" else menu_nll
        norm = learner.step(items, loss, on_batch=report_batch)
        checkpoint_start = time.perf_counter()
        record["peak_gpu_gib"] = mx.get_peak_memory() / 2**30
        learner.save(str(out / "checkpoints" / str(step)), cfg["start"])
        save(record)
        state.update(step=step, panel=panel, epoch=(step - 1) // panel_size + 1)
        atomic_write(out / "state.json", json.dumps(state))
        log(f"Epoch {state['epoch']}: saved checkpoint {step}; {len(record['archive'])} archived; "
            f"gradient {norm:.3g}; peak GPU {record['peak_gpu_gib']:.2f} GiB; "
            f"screen/search {update_start - episode_start:.1f}s; update {checkpoint_start - update_start:.1f}s; "
            f"checkpoint {time.perf_counter() - checkpoint_start:.1f}s")
