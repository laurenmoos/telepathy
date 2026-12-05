"""Settings for Lean proof attempts and training data."""
import argparse
from pathlib import Path
import yaml

CONFIG = Path(__file__).with_name("config.yaml")


def read_settings(path=CONFIG, overrides=()):
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    for kv in overrides:
        k, v = kv.split("=", 1)
        d = cfg
        *path, last = k.split(".")
        for p in path:
            d = d.setdefault(p, {})
        d[last] = yaml.safe_load(v)
    cfg["model_path"] = cfg["models"].get(cfg["model"], cfg["model"])
    return cfg


def settings(argv=None, extra=None):
    """Read Lean configuration and apply command-line overrides."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=CONFIG)
    ap.add_argument("--set", action="append", default=[], help="override a setting, e.g. task.sample=10")
    if extra:
        extra(ap)
    a = ap.parse_args(argv)
    return read_settings(a.config, a.set), a
