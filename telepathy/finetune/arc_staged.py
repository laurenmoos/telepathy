"""Compatibility import for telepathy.tasks.arc.staged."""
import sys

from telepathy.tasks.arc import staged as implementation

sys.modules[__name__] = implementation
