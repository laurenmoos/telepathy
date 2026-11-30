import json

from telepathy.eval.k_proofs import problems_for
from telepathy.finetune.lean_data import eligible
from telepathy.setup.settings import settings


def test_workbook_problems_are_held_out():
    cfg, _ = settings(["--set", "kproofs.source=workbook", "--set", "kproofs.problems=50"])
    got = problems_for(cfg)
    _, sample = eligible(cfg["ftlean"])
    used = {x["formal_statement"].split(":", 1)[0].split()[1] for x in sample}
    assert len(got) == 50
    assert not set(got) & used
    assert all(s.startswith("import Mathlib") and s.rstrip().endswith(":= by") for s in got.values())


def test_offset_moves_on():
    a, _ = settings(["--set", "kproofs.source=workbook", "--set", "kproofs.problems=5"])
    b, _ = settings(["--set", "kproofs.source=workbook", "--set", "kproofs.problems=5", "--set", "kproofs.offset=5"])
    assert not set(problems_for(a)) & set(problems_for(b))
