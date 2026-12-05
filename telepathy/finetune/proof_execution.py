"""Compatibility import for telepathy.tasks.lean.proof_execution."""
import sys

from telepathy.tasks.lean import proof_execution as implementation

sys.modules[__name__] = implementation
