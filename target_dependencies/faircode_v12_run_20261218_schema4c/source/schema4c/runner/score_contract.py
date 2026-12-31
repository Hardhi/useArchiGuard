"""Fail-closed validation for CodeCriticBench task-family score items."""

from __future__ import annotations

from typing import Any, Mapping, Sequence


class ScoreContractError(ValueError):
    """Raised when a row cannot be scored under the frozen benchmark contract."""


def infer_task_family(
    items: Sequence[Mapping[str, Any]],
    contract: Mapping[str, Any],
    declared_task_family: str | None = None,
) -> str:
    """Infer the single family from exact dimension names and validate its items.

    The checklist strings are treated as opaque, immutable inputs: validation
    never normalizes, rewrites, merges, or substitutes them.
    """
    families = contract.get("task_families")
    if not isinstance(families, Mapping) or not families:
        raise ScoreContractError("CONTRACT_HAS_NO_TASK_FAMILIES")
    if not isinstance(items, Sequence) or isinstance(items, (str, bytes)) or not items:
        raise ScoreContractError("SCORE_ITEMS_MUST_BE_A_NONEMPTY_SEQUENCE")

    indices: set[int] = set()
    observed: set[str] = set()
    for item in items:
        if not isinstance(item, Mapping):
            raise ScoreContractError("SCORE_ITEM_MUST_BE_AN_OBJECT")
        index = item.get("item_index")
        if type(index) is not int or index < 0 or index in indices:
            raise ScoreContractError("SCORE_ITEM_INDEX_INVALID_OR_DUPLICATED")
        indices.add(index)
        dimension = item.get("dimension")
        checklist = item.get("checklist")
        if not isinstance(dimension, str) or not dimension:
            raise ScoreContractError("SCORE_ITEM_DIMENSION_MISSING")
        if not isinstance(checklist, str) or not checklist.strip():
            raise ScoreContractError("ORIGINAL_CHECKLIST_MISSING")
        observed.add(dimension)

    matches = []
    for family, family_contract in families.items():
        allowed = set(family_contract.get("allowed_dimensions", ()))
        if observed and observed <= allowed:
            matches.append(str(family))
    if len(matches) != 1:
        raise ScoreContractError("MIXED_OR_UNKNOWN_CODECRITICBENCH_DIMENSIONS")

    inferred = matches[0]
    if declared_task_family is not None and declared_task_family != inferred:
        raise ScoreContractError("DECLARED_TASK_FAMILY_DIMENSION_MISMATCH")
    if declared_task_family is not None and declared_task_family not in families:
        raise ScoreContractError("UNKNOWN_DECLARED_TASK_FAMILY")

    family_contract = families[inferred]
    dimension_contracts = family_contract.get("dimensions", {})
    for item in items:
        dimension = item["dimension"]
        if dimension not in dimension_contracts:
            raise ScoreContractError("DIMENSION_HAS_NO_FROZEN_RUBRIC")
    return inferred


def rubric_for_item(
    item: Mapping[str, Any],
    contract: Mapping[str, Any],
    task_family: str | None = None,
) -> tuple[str, Mapping[str, Any]]:
    family = infer_task_family([item], contract, task_family)
    return family, contract["task_families"][family]["dimensions"][item["dimension"]]


def validate_benchmark_row(
    row: Mapping[str, Any], contract: Mapping[str, Any]
) -> str:
    """Validate a complete unlabeled benchmark row and return its one family."""
    if not isinstance(row, Mapping):
        raise ScoreContractError("BENCHMARK_ROW_MUST_BE_AN_OBJECT")
    items = row.get("items")
    declared_family = row.get("task_family")
    return infer_task_family(items, contract, declared_family)
