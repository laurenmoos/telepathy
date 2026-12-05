import json

from telepathy.tasks.lean import data as lean_data
from telepathy.tasks.lean.settings import settings


def test_workbook_partitions_exclude_aliases(monkeypatch, tmp_path):
    path = tmp_path / "workbook.json"
    statements = ["theorem a : True := by", "theorem alias : True := by",
                  "theorem b : 0 = 0 := by", "theorem c : 1 = 1 := by", "theorem d : 2 = 2 := by"]
    path.write_text(json.dumps([dict(formal_statement=s, proof=["rfl"]) for s in statements]))
    monkeypatch.setattr(lean_data, "WORKBOOK", str(path))
    monkeypatch.setattr(lean_data, "problems", lambda split: {})
    cfg, _ = settings(["--set", "ftlean.statements=1", "--set", "ftlean.seed=2"])
    _, sample = lean_data.eligible(cfg["ftlean"])
    valid = lean_data.held_out(cfg["ftlean"], 1)
    test = lean_data.held_out(cfg["ftlean"], 5, offset=1)
    assert len(valid) == 1 and len(test) == 2
    assert not set(valid) & set(test)
    assert lean_data.norm(sample[0]["formal_statement"]) not in {
        lean_data.norm(s) for s in list(valid.values()) + list(test.values())}
