"""Grow a steering program by checking one edit at a time with Lean."""
import ast
import json
import random
from dataclasses import dataclass, replace
from pathlib import Path

from ..instructions.episode import TOOL, call_tool
from ..instructions.table import contexts
from ..programs.grade import PROOF_CHANGE_CREDIT, proof_key
from ..setup.log import log
from .compositions import check_codes, composition_reward, sample_choices
from .rl import Learner, atomic_write, select_unsolved

NOOP_COST = PROOF_CHANGE_CREDIT


@dataclass(frozen=True)
class Write:
    name: str
    strength: float = 2.0
    gate: str | None = None
    expression: str | None = None


def render(program):
    lines = []
    for instruction in program:
        amount = str(instruction.strength)
        if instruction.expression is not None:
            expression = ast.parse(instruction.expression, mode="eval").body
            if instruction.strength != 1:
                expression.elt = ast.BinOp(left=expression.elt, op=ast.Mult(),
                                           right=ast.Constant(instruction.strength))
            amount = ast.unparse(expression)
        elif instruction.gate:
            amount = f"[{amount} if signal > 0 else 0.0 for signal in read({instruction.gate!r})]"
        lines.append(f"write({instruction.name!r}, {amount})")
    return "\n".join(lines)


def legal_edits(program, table, proof, min_writes=3, episode_tool=False):
    names = {instruction.name for instruction in program}
    words = {name.rsplit("@", 1)[0] for name in names}
    common = ("rw", "simp", "ring_nf", "field_simp", "nlinarith", "linarith", "ring", "norm_num", "exact")
    bank = {}
    for name, (layer, *_) in table.items():
        word = name.rsplit("@", 1)[0]
        if word not in words:
            bank.setdefault(word, []).append((layer, name))
    hints = list(dict.fromkeys([*contexts(proof, bank), *(() if episode_tool else common), *bank]))
    gate = min(names, key=lambda name: table[name][0])
    last_layer = max(table[name][0] for name in names)
    choices = []
    for word in (word for word in hints if word in bank):
        layer, name = min(bank[word], key=lambda pair: (pair[0] <= last_layer, abs(pair[0] - 24)))
        choices.append((f"Add {name}", program + (Write(name),)))
        if table[gate][0] < layer:
            choices.append((f"Add {name} gated on {gate}", program + (Write(name, gate=gate),)))
        if len(choices) >= 6:
            break
    if len(program) >= min_writes:
        choices.extend((f"Change {op.name} strength to {op.strength / 2:g}",
                        program[:i] + (replace(op, strength=op.strength / 2),) + program[i + 1:])
                       for i, op in enumerate(program[-2:], start=max(0, len(program) - 2)))
        if table[gate][0] < table[program[-1].name][0]:
            active_gate = None if program[-1].gate else gate
            choices.append((f"{'Remove' if program[-1].gate else 'Add'} the gate on {program[-1].name}",
                            program[:-1] + (replace(program[-1], gate=active_gate),)))
        choices.append(("Stop and keep this program", program))
    return choices


def starter_program(baseline, table):
    early = {name.rsplit("@", 1)[0]: name for name, values in table.items() if values[0] == 12}
    observed = next(iter(contexts(baseline["proof"], early)), None)
    return (Write(early[observed] if observed else early.get("simp", next(iter(early.values())))),)


def same_proof(left, right):
    return (not left["error"] and not right["error"] and
            proof_key(left) == proof_key(right))


def noop_edits(before, after, parent, result):
    unchanged = same_proof(parent, result)
    fired = set(result["write_lines"])
    return sum((i > len(before) or before[i - 1] != op) and (unchanged or i not in fired)
               for i, op in enumerate(after, 1))


def redundant_writes(final, ablations):
    return [line for line, ablated in enumerate(ablations, 1) if same_proof(final, ablated)]


def grow_episode(prover, writer, problem, baseline, start, table, cfg, rng, on_round):
    limit = cfg.get("train_proof_tokens") or cfg["proof_tokens"]
    history, tool_choice = [], None
    if cfg.get("episode_tool"):
        table, history, tool_choice = call_tool(writer, prover, problem, table, cfg["tool_gradient_passes"],
                                               rng, cfg["temperature"])
        start = (Write(next(iter(table))),)
        log(f"{problem.name}: select_instructions kept {len(table)} directions: {', '.join(table)}")
    cache = {}

    def checked(codes):
        missing = list(dict.fromkeys(code for code in codes if code not in cache))
        if missing:
            cache.update(check_codes(prover, problem, missing, table, limit, cfg["rollout_batch"]))
        return [cache[code] for code in codes]

    program = start
    parent, = checked([render(program)])
    record = dict(problem=problem.name, statement=problem.thm, baseline=baseline, starter=parent, rounds=[],
                  noop_cost=NOOP_COST)
    if history:
        record["instruction_tool"] = history
        on_round(record)
    items, followed = [], []
    seen_families = {tuple(baseline["family"]), tuple(parent["family"])}
    seen_outputs = {proof_key(baseline), proof_key(parent)}
    for turn in range(cfg["growth_rounds"]):
        moves = legal_edits(program, table, parent["proof"], cfg["min_writes"], bool(history))
        if not moves:
            break
        rng.shuffle(moves)
        labels = {chr(65 + i): move for i, move in enumerate(moves)}
        options = "\n".join(f"{letter}. {move[0]}" for letter, move in labels.items())
        prompt = (f"Improve this steering program for a Lean prover.\n{problem.thm}\n\n"
                  f"Current Python program:\n{render(program)}\n\nLean proof:\n{parent['proof'][:600]}\n"
                  f"Lean feedback:\n{parent['lean'][:500] or ('verified' if parent['passed'] else 'no proof')}\n\n"
                  f"Make one edit using the discovered instructions. A gate uses the earlier read only on "
                  f"tokens where it is positive. Choose a letter only.\n{options}")
        if writer is None:
            ids = []
            proposals = [(label, 0, labels[label], None)
                         for label in rng.sample(list(labels), min(cfg["group"], len(labels)))]
        else:
            ids, _, proposals = sample_choices(writer, prompt, labels, cfg["group"], rng, cfg["temperature"],
                                               history=history, tools=[TOOL] if history else None)
        codes = [render(move[1]) for _, _, move, _ in proposals]
        trials = []
        for (label, token, (description, edited), logprob), result in zip(proposals, checked(codes)):
            dense, complete, novel = composition_reward(result, [baseline, parent], seen_outputs)
            seen_outputs.add(proof_key(result))
            family = tuple(result["family"])
            if family in seen_families:
                complete = novel = 0
            if family:
                seen_families.add(family)
            penalty = NOOP_COST * noop_edits(program, edited, parent, result)
            rewards = (0.0 if penalty or edited == program else dense, complete, novel)
            trials.append(dict(letter=label, token=token, edit=description, logprob=logprob,
                               stopped=edited == program, rewards=list(rewards), noop_penalty=penalty,
                               net_reward=sum(rewards) - penalty, result=result))
        choice = max(range(len(trials)), key=lambda i: (not trials[i]["result"]["error"], trials[i]["net_reward"],
                     trials[i]["result"]["passed"],
                     bool(trials[i]["result"]["proof"])))
        selected = trials[choice]
        record["rounds"].append(dict(prompt=prompt, selected=selected["letter"], trials=trials))
        items.append((ids, trials, choice))
        followed.append(selected["net_reward"])
        program, parent = proposals[choice][2][1], selected["result"]
        log(f"{problem.name}: edit {turn + 1}: {selected['edit']}; {len(program)} writes; "
            f"{'verified' if parent['passed'] else 'unverified'}; reward {followed[-1]:g}")
        on_round(record)
        if selected["stopped"]:
            break

    ablations = []
    terminal = (0, 0, 0)
    if len(program) >= 2 and (parent["passed"] or (proof_key(parent) and not same_proof(parent, baseline))):
        ablations = checked([render(program[:i] + program[i + 1:]) for i in range(len(program))])
        _, complete, novel = composition_reward(parent, [baseline, *ablations])
        terminal = (0, complete, novel)
    redundant = redundant_writes(parent, ablations)
    final_reward = sum(terminal) - NOOP_COST * len(redundant)
    record.update(final=parent, ablations=ablations, terminal_rewards=terminal,
                  redundant_write_lines=redundant, terminal_net_reward=final_reward)
    on_round(record)
    returns = []
    if writer is None or cfg.get("evaluation"):
        return record, returns
    future = 0.8 * final_reward
    for (ids, trials, choice), selected_reward in zip(reversed(items), reversed(followed)):
        rewards = [trial["net_reward"] for trial in trials]
        rewards[choice] = selected_reward + future
        mean = sum(rewards) / (1 + len(rewards))
        returns.extend((ids + [trial["token"]], len(ids), reward - mean)
                       for trial, reward in zip(trials, rewards) if reward != mean)
        future = 0.8 * rewards[choice]
    if tool_choice and future:
        returns.append((*tool_choice, 0.25 * future))
    return record, returns


def train_growth(prover, writer, training, table, cfg, out, state):
    out = Path(out)
    cache_path = out / "unsteered.json"
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else cfg.get("matched_baselines", {})
    used = set(state.get("used_theorems", []))
    learner = Learner(writer, cfg)
    limit = cfg.get("train_proof_tokens") or cfg["proof_tokens"]
    seed_problem = cfg.get("growth_seed_problem")
    log(f"Training program growth, updates {state['step'] + 1}–{cfg['steps']}, up to {cfg['growth_rounds']} edits")
    for step in range(state["step"] + 1, cfg["steps"] + 1):
        rng = random.Random(cfg["seed"] + step)
        audit = {seed_problem: None} if seed_problem else {}
        replay_every = cfg.get("growth_replay_every", 0)
        candidates = training
        if replay_every and step % replay_every == 0:
            replay = cfg["growth_replay_problem"]
            candidates = [entry for entry in training if entry[0] == replay]
        selected = select_unsolved(prover, candidates, table, limit, cfg["problems"], rng, cache, cache_path,
                                   used, audit)
        if not selected:
            raise ValueError("No unsolved training theorems")
        loss_items = []
        for problem, baseline in selected:
            start = () if cfg.get("episode_tool") else (
                tuple(Write(name) for name in cfg["growth_seed_writes"]) if problem.name == seed_problem
                else starter_program(baseline, table))
            if any(instruction.name not in table for instruction in start):
                raise ValueError("The starter refers to an undiscovered instruction")
            path = out / f"{step:04d}-{problem.name}.json"

            def save(record):
                atomic_write(path, json.dumps(record, indent=2) + "\n")

            record, items = grow_episode(prover, writer, problem, baseline, start, table, cfg, rng, save)
            loss_items.extend(items)
            final = record["final"]
            if final["passed"]:
                atomic_write(path.with_suffix(".py"), final["code"] + "\n")
        norm = learner.step(loss_items)
        learner.save(str(out / "checkpoints" / str(step)), cfg["start"])
        used.update(problem.name for problem, _ in selected)
        state.update(step=step, stage="explore", used_theorems=sorted(used))
        atomic_write(out / "state.json", json.dumps(state))
        log(f"Saved growth checkpoint {step}; gradient norm {norm:.3g}")
