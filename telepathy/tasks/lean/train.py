"""LoRA fine-tuning on records {"prompt": text, "completion": text}. Only the completion is learned.

The prompt is the text exactly as the model reads it (chat template applied, generation prompt and
any thinking block included), so what is masked is decided when the record is made, not here.

    telepathy/run.sh finetune [telepathy/tasks/lean/lora.yaml] [--set iters=10]

The YAML holds mlx_lm's LoRA settings (mlx_lm.lora.CONFIG_DEFAULTS); data: a folder with
train.jsonl and valid.jsonl. The adapter goes to adapter_path.
"""
import argparse, json, types
from pathlib import Path

import yaml


DEFAULT_CONFIG = Path(__file__).with_name("lora.yaml")
LEGACY_CONFIG = Path(__file__).parents[2] / "finetune" / "lora_lean.yaml"


class Records:
    """Tokenized records: item i is (prompt and completion tokens, number of prompt tokens)."""

    def __init__(self, path, tok):
        self.items = []
        for line in open(path):
            d = json.loads(line)
            p = tok.encode(d["prompt"], add_special_tokens=False)
            c = tok.encode(d["completion"], add_special_tokens=False)
            self.items.append((p + c, len(p)))

    def __getitem__(self, i):
        return self.items[i]

    def process(self, item):          # mlx_lm wraps the dataset in CacheDataset, which calls this
        return item

    def __len__(self):
        return len(self.items)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("config", type=Path, nargs="?", default=DEFAULT_CONFIG)
    ap.add_argument("--set", action="append", default=[])
    a = ap.parse_args(argv)
    from mlx_lm import load
    from mlx_lm.lora import CONFIG_DEFAULTS, train_model

    config = DEFAULT_CONFIG if a.config.resolve() == LEGACY_CONFIG and not a.config.exists() else a.config
    args = dict(CONFIG_DEFAULTS, **yaml.safe_load(config.read_text(encoding="utf-8")))
    for kv in a.set:
        k, v = kv.split("=", 1)
        args[k] = yaml.safe_load(v)
    args["train"] = True
    args = types.SimpleNamespace(**args)
    model, wrap = load(args.model)
    tok = wrap._tokenizer
    train, valid = Records(f"{args.data}/train.jsonl", tok), Records(f"{args.data}/valid.jsonl", tok)
    print(f"{len(train)} train and {len(valid)} valid records; "
          f"longest {max(len(t) for t, _ in train.items)} tokens", flush=True)
    train_model(args, model, train, valid)


if __name__ == "__main__":
    main()
