"""CodeCriticBench public input and checklist contracts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Tuple


TASK_DIMENSIONS = {
    "CODE_GENERATION": ("Correctness Verification", "Maintainability"),
    "CODE_QA": ("Correctness", "Reliability"),
}
PUBLIC_DATASET_FIELDS = (
    "source",
    "subset",
    "question",
    "answer",
    "public_test",
    "difficulty",
    "checklists",
    "checklist_dimensions",
    "language",
)
TARGET_FIELDS = frozenset(
    (
        "checklist_scores",
        "score",
        "overall_score",
        "correctness",
        "label",
        "ground_truth",
        "private_test",
        "private_tests",
    )
)


def task_family(source: str) -> str:
    return "CODE_QA" if source.strip().lower() == "stackoverflow" else "CODE_GENERATION"


@dataclass(frozen=True)
class ChecklistItem:
    item_index: int
    raw_checklist_index: int
    dimension: str
    checklist: str

    def as_dict(self) -> Dict[str, Any]:
        return {
            "item_index": self.item_index,
            "raw_checklist_index": self.raw_checklist_index,
            "dimension": self.dimension,
            "checklist": self.checklist,
        }


def normalize_checklists(
    checklists: Any,
    dimensions: Any,
) -> Tuple[List[ChecklistItem], Dict[str, Any]]:
    if not isinstance(checklists, list) or not isinstance(dimensions, list):
        raise ValueError("checklists and checklist_dimensions must be lists")

    normalized = []
    for raw_index, value in enumerate(checklists):
        if not isinstance(value, str):
            raise ValueError(f"non-string checklist item at index {raw_index}")
        if value.strip():
            normalized.append((raw_index, value.strip()))
    if len(normalized) != len(dimensions):
        raise ValueError("normalized checklist and dimension lengths differ")

    aligned = []
    for item_index, ((raw_index, checklist), dimension) in enumerate(
        zip(normalized, dimensions)
    ):
        if not isinstance(dimension, str) or not dimension.strip():
            raise ValueError(f"invalid dimension at index {item_index}")
        aligned.append(
            ChecklistItem(
                item_index=item_index,
                raw_checklist_index=raw_index,
                dimension=dimension.strip(),
                checklist=checklist,
            )
        )
    audit = {
        "raw_checklist_n": len(checklists),
        "canonical_item_n": len(aligned),
        "separator_removed_n": len(checklists) - len(aligned),
        "serialization_form": (
            "DIRECT_10"
            if len(checklists) == len(aligned)
            else "EMPTY_SEPARATOR_INTERLEAVED"
        ),
    }
    return aligned, audit


def selected_items(source: str, checklists: Any, dimensions: Any):
    aligned, audit = normalize_checklists(checklists, dimensions)
    family = task_family(source)
    allowed = set(TASK_DIMENSIONS[family])
    return [item for item in aligned if item.dimension in allowed], audit


__all__ = [
    "ChecklistItem",
    "PUBLIC_DATASET_FIELDS",
    "TARGET_FIELDS",
    "TASK_DIMENSIONS",
    "normalize_checklists",
    "selected_items",
    "task_family",
]
