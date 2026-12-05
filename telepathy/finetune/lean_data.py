"""Compatibility entry point for Lean data preparation."""
import sys

from ..tasks.lean import data as implementation

if __name__ == "__main__":
    implementation.main()
else:
    sys.modules[__name__] = implementation
