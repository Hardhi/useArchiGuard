"""
Public V76 graph-schema interface.

The exact historical GraphSpec implementation is re-exported from
exact_core so checkpoint compatibility is preserved.
"""

from .exact_core import GraphSpec

__all__ = [
    "GraphSpec",
]
