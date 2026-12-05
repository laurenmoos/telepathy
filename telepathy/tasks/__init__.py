"""Select an in-repo task adapter without importing the other tasks."""

from importlib import import_module

DEFAULT_TASK = "arc"
TASK_MODULES = {"arc": ".arc.adapter", "lean": ".lean.adapter"}


def adapter_for(name):
    try:
        module = TASK_MODULES[name]
    except KeyError:
        raise ValueError(f"Unknown evolution task: {name}") from None
    return import_module(module, __name__)
