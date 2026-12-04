"""Run frozen prover programs and check their proofs with Lean."""
import re

from ..instructions.table import view_of
from ..programs.grade import names, uncomment
from ..programs.stream import generate
from ..programs.tokens import SUFFIX
from ..tasks.lean import task as lean
from ..tasks.lean.approach import signature
from .verify import check_many, statement_of


CAP = 4.0


def code_of(reply):
    m = re.search(r"```python\n(.*?)```", reply, re.S)
    return (m[1] if m else reply).strip()


class Problem:
    def __init__(self, prover, name, statement, *, prompt_template=lean.TASK_PROMPT, reply_prefix=SUFFIX):
        self.name = name
        self.thm = statement[statement.index("theorem"):].strip()
        self.statement = self.thm
        self.v, self.first = view_of(prover, statement, prompt_template=prompt_template, reply_prefix=reply_prefix)
        self.ids = self.v.ids
        self.prefix = ""

    parse_reply = staticmethod(lean.tactics)

    def verify(self, rows, *, verdict_cache=None):
        lean_and_grade(rows, {self.name: self}, verdict_cache=verdict_cache)
        for row in rows:
            if (row["proof"] and not row["passed"] and not row["error"] and not row["error_lines"]
                    and row["lean"].startswith(("Lean process failed", "Lean could not run", "Lean failed without",
                                                 "Lean took too long", "Unmapped Lean diagnostic"))):
                raise RuntimeError(row["lean"])
        return rows


def load_statements(files):
    statements = {}
    for file in files:
        statement = statement_of(file.read_text(encoding="utf-8"))
        match = re.fullmatch(r"\s*theorem\s+(\S+)[\s\S]*:= by", statement)
        if not match or match[1] in statements:
            raise ValueError(f"Expected a single theorem with a unique name ending in ':= by' in {file}")
        statements[match[1]] = statement.strip()
    return statements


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
        row["proof_stop_token"] = stats.get("stop_token")
    return row


def rollout_row(problem, reply, code, text, errors, stats, require_write=True):
    suffix = getattr(problem, "parse_reply", lean.tactics)(text)
    error = errors[0] if errors else None
    if require_write and code is not None and not stats.get("applied"):
        error = error or "No activation write took effect"
    return dict(problem=problem.name, reply=reply, code=code, proof=(problem.prefix + suffix).strip(),
                error=error, proof_tokens=stats.get("tokens", 0))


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
        row["error_lines"] = verdict[2]
        row["family"] = family_of(family_proof, pr.thm) if row["passed"] else ()
    return rows
