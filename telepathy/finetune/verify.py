"""Compatibility import for telepathy.tasks.lean.verify."""
import sys

from telepathy.tasks.lean import verify as implementation

sys.modules[__name__] = implementation
