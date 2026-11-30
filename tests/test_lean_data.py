import os

import pytest

from telepathy.finetune.lean_data import candidates, norm, record


@pytest.fixture(scope="module")
def tok():
    os.environ["HF_HUB_OFFLINE"] = "1"
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained("mlx-community/Qwen3-8B-4bit")


def test_norm_ignores_name_and_spacing():
    assert norm("theorem a :\n  71 % 3 = 2  :=  by sorry") == norm("theorem mathd_x : 71 % 3 = 2 := by")


def test_banned_statements_are_dropped():
    wb = [{"formal_statement": "theorem x : 71 % 3 = 2  :=  by sorry", "proof": ["norm_num"]}]
    assert candidates(wb, banned={norm("theorem y : 71 % 3 = 2 := by")}, per=4) == []


def test_candidates_differ_in_tactics():
    wb = [{"formal_statement": "theorem x : 1 + 1 = 2  :=  by sorry",
           "proof": ["norm_num", "norm_num [add_comm]", "rfl", "simp"]}]
    got = [p for _, _, p in candidates(wb, banned=set(), per=4)]
    assert got == ["norm_num", "rfl", "simp"]


def test_record_format(tok):
    r = record(tok, "theorem x : 1 + 1 = 2 := by", "norm_num")
    assert r["prompt"].endswith("<think>\n\n</think>\n\n")
    assert "Complete this Lean 4 proof" in r["prompt"]
    assert "theorem x : 1 + 1 = 2 := by" in r["prompt"]
    assert r["completion"] == "```lean\nnorm_num\n```<|im_end|>\n"
