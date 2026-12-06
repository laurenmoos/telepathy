"""Command entry point for Telepathy."""

import argparse
from importlib import import_module
import os
import sys


COMMANDS = {
    "arc": ".finetune.evolution",
    "steering": ".finetune.evolution",
    "attempt": ".tasks.lean.attempt",
    "lean-data": ".tasks.lean.data",
    "finetune": ".tasks.lean.train",
}


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(prog="telepathy", description=__doc__)
    parser.add_argument("command", choices=COMMANDS)
    if not args:
        parser.print_help()
        return
    command = parser.parse_args(args[:1]).command
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    options = args[1:]
    if command == "arc":
        options = [*options, "--task", "arc"]
    return import_module(COMMANDS[command], "telepathy").main(options)


if __name__ == "__main__":
    main()
