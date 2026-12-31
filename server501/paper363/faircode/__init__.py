"""FAIR-Code: blind static review, release candidate."""
__version__ = "1.0.0rc1"
if not __debug__:
    raise RuntimeError("Invariant checks require Python without -O")
