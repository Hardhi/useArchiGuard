"""
Public V76 HGT model interface.

This module exposes the exact checkpoint-compatible model classes
mechanically extracted from the historical V76 implementation.
"""

from .exact_core import (
    HGTLayer,
    HGTPairContrastEncoder,
    HGTClassifier,
)

V76HGTModel = HGTClassifier

__all__ = [
    "HGTLayer",
    "HGTPairContrastEncoder",
    "HGTClassifier",
    "V76HGTModel",
]
