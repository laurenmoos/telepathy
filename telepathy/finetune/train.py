"""Compatibility entry point for Lean LoRA training."""
import sys

from ..tasks.lean import train as implementation

if __name__ == "__main__":
    implementation.main()
else:
    sys.modules[__name__] = implementation
