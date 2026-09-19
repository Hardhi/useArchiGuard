"""
Historical V76 evaluation-function interface.

These functions are mechanically extracted into training_core.py.
No replacement threshold-selection formula is invented here.
"""

from .training_core import (
    threshold_candidates,
    selection_score,
    tune_threshold,
)

HISTORICAL_EVALUATION_FUNCTIONS = [
    "threshold_candidates",
    "selection_score",
    "tune_threshold",
]

__all__ = HISTORICAL_EVALUATION_FUNCTIONS
