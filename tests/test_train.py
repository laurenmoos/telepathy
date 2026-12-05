import json, os

from telepathy.tasks.lean.train import Records


def test_only_the_completion_is_after_the_offset(tmp_path):
    os.environ["HF_HUB_OFFLINE"] = "1"
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("mlx-community/Qwen3-8B-4bit")
    r = dict(prompt="<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
             completion="```lean\nnorm_num\n```<|im_end|>\n")
    (tmp_path / "x.jsonl").write_text(json.dumps(r) + "\n")
    tokens, offset = Records(tmp_path / "x.jsonl", tok)[0]
    assert tok.decode(tokens[offset:]) == r["completion"]
    assert tok.decode(tokens[:offset]) == r["prompt"]
