"""Parse theorem spans and convert Lean byte positions to tokenizer offsets."""

import json
from pathlib import Path
import subprocess

from .judge import ROOT


def statement_spans(statement):
    helper = Path(__file__).with_name("feature_spans.lean").resolve()
    try:
        result = subprocess.run(["lake", "env", "lean", "--run", str(helper)],
                                cwd=ROOT, input=statement, capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired) as error:
        raise RuntimeError(f"Could not parse theorem spans with Lean: {error}") from error
    if result.returncode:
        raise ValueError(f"Lean could not parse theorem spans: {(result.stderr + result.stdout).strip()}")

    offsets = {0: 0}
    byte = 0
    for index, char in enumerate(statement, 1):
        byte += len(char.encode("utf-8"))
        offsets[byte] = index
    return [(label, offsets[start], offsets[stop]) for label, start, stop in json.loads(result.stdout)]
