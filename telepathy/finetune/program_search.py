"""Archive search in which the writer samples patches against a parent program."""

import ast
from collections import Counter
import re

from ..instructions.episode import TOOL
from ..programs.grade import PROOF_CHANGE_CREDIT, proof_key
from ..programs.vector import Expr, compile_program
from ..setup.log import log
from .archive import ROBUST_ROUTE_BONUS, STRENGTH_SCALES, output_displacement, route_signature, signature
from .rollout import composition_reward


DIFF_PREFIX = "<<<<<<< SEARCH\n"


def submitted_program(reply, bank):
    """Keep one complete, compilable program and canonicalize cosmetic differences."""
    code = reply.strip()
    fenced = re.fullmatch(r"```(?:python)?\s*\n([\s\S]+?)\n?```", code)
    if fenced:
        code = fenced[1].strip()
    if not code or len(code) > 4096:
        return None
    try:
        normalized = ast.unparse(ast.parse(code))
        if compile_program(normalized, bank):
            return normalized
    except (SyntaxError, ValueError, RecursionError):
        pass
    return None


def apply_diff(parent, reply, bank):
    """Apply nonoverlapping SEARCH/REPLACE hunks to the exact parent, then compile."""
    patch = reply.strip()
    if not patch or len(patch) > 4096:
        return None
    fenced = re.fullmatch(r"```(?:diff|patch|python|text)?[ \t]*\n([\s\S]+?)\n?```", patch)
    if fenced:
        patch = fenced[1]
    original, lines = parent.splitlines(), patch.splitlines()
    markers = {"<<<<<<< SEARCH", "=======", ">>>>>>> REPLACE"}
    edits, cursor = [], 0
    while cursor < len(lines):
        if not lines[cursor].strip():
            cursor += 1
            continue
        if lines[cursor] != "<<<<<<< SEARCH" or len(edits) >= 8:
            return None
        try:
            middle = lines.index("=======", cursor + 1)
            end = lines.index(">>>>>>> REPLACE", middle + 1)
        except ValueError:
            return None
        before, after = lines[cursor + 1:middle], lines[middle + 1:end]
        if not before or markers.intersection(before + after):
            return None
        matches = [i for i in range(len(original) - len(before) + 1)
                   if original[i:i + len(before)] == before]
        if len(matches) != 1:
            return None
        start, = matches
        edits.append((start, start + len(before), after))
        cursor = end + 1
    if not edits:
        return None
    edits.sort(key=lambda edit: edit[0])
    if any(left[1] > right[0] for left, right in zip(edits, edits[1:])):
        return None
    for start, stop, after in reversed(edits):
        original[start:stop] = after
    return submitted_program("\n".join(original), bank)


def expression_key(node):
    if not isinstance(node, Expr):
        return node
    return node.op, tuple(expression_key(arg) for arg in node.args)


def changed_lines(parent, child, bank):
    """Identify changed writes even if their operands changed through an assignment."""
    old = Counter((write.name, expression_key(write.amount)) for write in compile_program(parent, bank))
    changed = []
    for write in compile_program(child, bank):
        entry = write.name, expression_key(write.amount)
        if old[entry]:
            old[entry] -= 1
        else:
            changed.append(write.line)
    return changed


def revision_signature(parent, child, bank, parent_lines, child_lines):
    """Classify edits to active writes by structure, ignoring strengths and feature IDs."""
    def operations(expr):
        if expr.op == "each":
            return operations(expr.args[0])
        if expr.op == "where" and expression_key(expr.args[1]) == expression_key(expr.args[2]):
            return operations(expr.args[1])
        return {expr.op}.union(*(operations(arg) for arg in expr.args if isinstance(arg, Expr)))

    def key(write):
        ops = operations(write.amount)
        signal = "read" if "read" in ops else "reply" if "in_reply" in ops else "scalar"
        return write.name, ("conditional_" + signal if "where" in ops and signal != "scalar" else signal)

    old, new = compile_program(parent, bank), compile_program(child, bank)

    def delta(operation, source, reference, active):
        kept = Counter(map(key, reference))
        for write in source:
            target, shape = key(write)
            if kept[target, shape]:
                kept[target, shape] -= 1
            elif write.line in active:
                yield operation, shape

    return frozenset((*delta("remove", old, new, parent_lines),
                      *delta("add", new, old, child_lines)))


def completion_training_items(groups):
    """Weight the actual sampled completion tokens by sibling-relative tree returns."""
    values, items = {}, []
    for parent, prompt, children in reversed(groups):
        if not children:
            continue
        returns = [reward + 0.8 * max(0.0, values.get(child, 0.0))
                   for child, _, reward in children]
        values[parent] = max(values.get(parent, float("-inf")), max(returns))
        baseline = sum(returns) / (1 + len(returns))
        for (_, tokens, _), value in zip(children, returns, strict=True):
            if tokens and value != baseline:
                items.append((prompt + tokens, len(prompt), value - baseline))
    return items


def ranked_programs(nodes, trials, width):
    ranked = sorted(nodes, key=lambda code: (nodes[code]["passed"],
                    trials.get(code, {}).get("net_reward", 0.0)), reverse=True)
    selected, deferred, families = [], [], set()
    for code in ranked:
        family = route_signature(nodes[code])
        if family and family in families:
            deferred.append(code)
        else:
            families.add(family)
            selected.append(code)
    return (selected + deferred)[:width]


def render_feedback(tried, parent):
    """Show a few distinct evaluated programs, with verified attempts first."""
    heading = "Previously tried programs (use as evidence; edit only the current program):"
    entries = []
    size = len(heading)
    candidates = sorted(reversed(tried.items()), key=lambda entry: entry[1]["passed"], reverse=True)
    for code, result in candidates:
        if code == parent:
            continue
        outcome = ("Rollout error" if result["error"] else
                   "Lean passed" if result["passed"] else "Lean did not verify")
        detail = result["error"] or result["lean"]
        entry = f"Program:\n{code}\nOutcome: {outcome}\nProof: {result['proof'][:200]}"
        if detail:
            entry += f"\nDiagnostic: {detail[:200]}"
        if size + 2 + len(entry) > 2400:
            continue
        entries.append(entry)
        size += 2 + len(entry)
        if len(entries) == 4:
            break
    return "\n\n".join([heading, *entries]) if entries else ""


def prompt_for(writer, problem, bank, history, parent, result, reference, feedback=""):
    features = ", ".join(f"{name} (layer {entry[0]})" for name, entry in bank.items())
    early, late = min(bank, key=lambda name: bank[name][0]), max(bank, key=lambda name: bank[name][0])
    parent_lines = parent.splitlines()
    copies = Counter(parent_lines)
    anchor = next((line for line in parent_lines if line.startswith("write(") and copies[line] == 1),
                  parent_lines[0])
    prompt = (f"Theorem:\n{problem.thm}\nCurrent Python program:\n{parent}\n"
              f"Proof it produced:\n{result['proof'][:600]}\nLean feedback:\n{result['lean'][:450]}\n"
              f"Features: {features}.\n"
              "Write a diff that changes the current program to produce a different Lean-verified proof. "
              "You decide what to add, replace or remove. Return only SEARCH/REPLACE blocks. "
              "Copy each SEARCH span exactly from the current program. Include enough lines to match once. "
              "Keep the exact quotes, spaces, and indentation in the lines you copy. "
              "Each block must match the original program and must not overlap another block. "
              "An empty REPLACE span deletes the matched lines. "
              "Use read, write, assignments to reads or lists, arithmetic, zip and length-preserving "
              "list comprehensions. A write can read its own layer or earlier layers. "
              "Example that adds a conditional write:\n"
              f"<<<<<<< SEARCH\n{anchor}\n=======\n{anchor}\n"
              f"write({late!r}, [1.5 if x > 0 else -0.5 for x in read({early!r})])\n>>>>>>> REPLACE")
    if reference:
        prompt += f"\nAnother verified program for this theorem:\n{reference}"
    if feedback:
        prompt += f"\n\n{feedback}\n\nReturn only a SEARCH/REPLACE diff against the current program."
    ids = writer.view([*history, {"role": "user", "content": prompt}], think=False, tools=[TOOL]).ids
    return ids + writer.tok.encode(DIFF_PREFIX, add_special_tokens=False)


def search(writer, problem, cfg, rng, bank, history, root, record, execute, save, *, feedback=None):
    budget, width = cfg["archive_trials"], cfg["archive_width"]
    baseline, starter = record["baseline"], record["starter"]
    nodes, trials, groups = {root: starter}, {}, []
    canonical_root = submitted_program(root, bank) or root
    tried = {canonical_root: starter}
    if feedback is None:
        feedback = cfg.get("edit_feedback", False)
    expanded = Counter()
    outputs = {proof_key(baseline), proof_key(starter)}
    families = {signature(baseline), signature(starter)}
    revision_weight = cfg.get("revision_novelty", 0.0)
    revision_types = set()
    attempted = checked = rejected = 0
    record.update(policy_mode="program_diff", edit_feedback=feedback, attempted_programs=0,
                  rejected_programs=0, rejected_diffs=[])
    while checked < budget and attempted < 3 * budget:
        ranked = ranked_programs(nodes, trials, width)
        fewest = min(expanded[code] for code in ranked)
        parent = rng.choice([code for code in ranked if expanded[code] == fewest])
        expanded[parent] += 1
        reference = next((code for code in ranked if code != parent and nodes[code]["passed"]
                          and route_signature(nodes[code]) != route_signature(nodes[parent])), None)
        canonical_parent = canonical_root if parent == root else parent
        context = render_feedback(tried, canonical_parent) if feedback else ""
        prompt = prompt_for(writer, problem, bank, history, parent, nodes[parent], reference, context)
        count = min(cfg["group"], cfg["rollout_batch"], budget - checked, 3 * budget - attempted)
        generated = writer.generate_batch([prompt] * count, cfg.get("archive_program_tokens", 160),
                                          cfg["temperature"], return_token_ids=True)
        candidates, batch_codes, proposals, visited = [], [], [], set(tried)
        for text, _, tokens in generated:
            attempted += 1
            patch = DIFF_PREFIX + text
            code = apply_diff(parent, patch, bank)
            event = dict(edit=patch, source=code)
            proposals.append(event)
            if code is None or code in visited:
                rejected += 1
                event["status"] = "invalid" if code is None else "duplicate"
                record["rejected_diffs"].append({"patch": patch, "reason": event["status"]})
                reward = -PROOF_CHANGE_CREDIT if code is None or code == canonical_parent else 0.0
                candidates.append((None, patch, tokens, reward))
                continue
            visited.add(code)
            batch_codes.append(code)
            candidates.append((code, patch, tokens, None))

        results = dict(zip(batch_codes, execute(batch_codes), strict=True)) if batch_codes else {}
        checked += len(batch_codes)
        recorded, children = [], []
        for (code, patch, tokens, rejected_reward), event in zip(candidates, proposals, strict=True):
            if code is None:
                children.append((None, tokens, rejected_reward))
                continue
            row = results[code]
            event.update(status="rollout_error" if row["error"] else "scored", trial=len(recorded))
            proof = proof_key(row)
            displacement = output_displacement(proof_key(nodes[parent]), proof)
            dense, complete, novel = composition_reward(row, [baseline, nodes[parent]], outputs)
            family = signature(row)
            if family in families:
                complete = novel = 0
            outputs.add(proof)
            families.add(family)
            changed = changed_lines(parent, code, bank)
            penalty = PROOF_CHANGE_CREDIT * sum(line not in row["write_lines"] or proof == proof_key(nodes[parent])
                                     for line in changed)
            if row["error"]:
                penalty = max(penalty, PROOF_CHANGE_CREDIT)
            dense = dense * displacement if not penalty else 0.0
            revision, revision_reward = frozenset(), 0.0
            if revision_weight and not row["error"] and not nodes[parent]["error"]:
                revision = revision_signature(parent, code, bank, nodes[parent].get("write_lines", ()),
                                              row["write_lines"])
                if revision and revision not in revision_types:
                    revision_reward = revision_weight
                    revision_types.add(revision)
            trial = dict(edit=patch, result=row, rewards=[dense, complete, novel], displacement=displacement,
                         noop_penalty=penalty, robust_reward=0.0, revision_reward=revision_reward,
                         revision_signature=sorted(revision),
                         net_reward=dense + complete + novel + revision_reward - penalty)
            trials[code] = trial
            recorded.append(trial)
            children.append((code, tokens, None))
        groups.append((parent, prompt, children))
        record["rounds"].append(dict(parent=parent, trials=recorded, proposals=proposals, feedback=context))
        record.update(edits_checked=checked, attempted_programs=attempted, rejected_programs=rejected)
        nodes.update({code: row for code, row in results.items() if not row["error"]})
        tried.update(results)
        save(record)
        log(f"{problem.name}: {checked}/{budget} programs checked; {rejected} rejected before rollout")

    archive, routes = {}, {}
    for code in sorted(nodes, key=lambda source: len(compile_program(source, bank))):
        row = nodes[code]
        if signature(row) and signature(row) != signature(baseline):
            archive.setdefault(signature(row), code)
            if code in trials and not trials[code]["noop_penalty"] and route_signature(row) != route_signature(baseline):
                routes.setdefault(route_signature(row), code)
    stable, checks = set(), 0
    if len(routes) >= 2:
        codes = [code for code in routes.values() for _ in STRENGTH_SCALES]
        checks = len(codes)
        scaled = execute(codes, list(STRENGTH_SCALES) * len(routes))
        for offset, (family, code) in enumerate(routes.items()):
            if all(route_signature(row) == family for row in
                   scaled[offset * len(STRENGTH_SCALES):(offset + 1) * len(STRENGTH_SCALES)]):
                stable.add(code)
    if len(stable) >= 2:
        for code in stable:
            trials[code]["robust_reward"] = ROBUST_ROUTE_BONUS
            trials[code]["net_reward"] += ROBUST_ROUTE_BONUS
    record["archive"] = [dict(source=code, proof=nodes[code], robust=code in stable) for code in archive.values()]
    record.update(robust_families=len(stable), robustness_checks=checks)
    save(record)
    scored = [(parent, prompt, [(code, tokens, trials[code]["net_reward"] if code is not None else reward)
                                for code, tokens, reward in children]) for parent, prompt, children in groups]
    return record, completion_training_items(scored)
