"""Target-blind CodeCriticBench VR/VB preparation."""

from __future__ import annotations

import collections
import io
import tokenize
from pathlib import Path
from typing import Any, Dict, Mapping, Tuple

from .contracts import PUBLIC_DATASET_FIELDS, TARGET_FIELDS, selected_items, task_family
from .io import (
    iter_selected_jsonl,
    sha256_file,
    sha256_value,
    write_json,
    write_jsonl,
)


EXPECTED_BASE_ROWS = 4299
EXPECTED_VARIANTS = 8598
EXPECTED_SCORING_ROWS = 8316
EXPECTED_ITEM_COUNTS = {
    "Correctness Verification": 6622,
    "Maintainability": 5264,
    "Correctness": 2736,
    "Reliability": 2216,
}
RENAME_MAP = {
    "p": "secure_payload",
    "buf": "validated_buffer",
    "tmp": "processed_data",
}


def _clean_code(code: str) -> str:
    return code.replace("```python", "").replace("```", "").strip()


def _tokenize_transform(code: str) -> Tuple[str, Dict[str, int]]:
    counts: Dict[str, int] = collections.Counter()
    tokens = []
    for token in tokenize.generate_tokens(io.StringIO(_clean_code(code)).readline):
        if token.type == tokenize.NAME and token.string in RENAME_MAP:
            counts[token.string] += 1
            token = tokenize.TokenInfo(
                token.type,
                RENAME_MAP[token.string],
                token.start,
                token.end,
                token.line,
            )
        tokens.append(token)
    return tokenize.untokenize(tokens), dict(counts)


def transform_to_vb(code: str, *, formal: bool = False) -> Tuple[str, Dict[str, Any]]:
    """Apply the frozen label/identifier transform without reading targets."""

    try:
        import libcst as cst
    except ImportError:
        if formal:
            raise RuntimeError("formal VB transformation requires LibCST")
        try:
            transformed, counts = _tokenize_transform(code)
            backend = "STDLIB_TOKENIZE_FALLBACK"
            status = "TOKEN_RENAMED" if sum(counts.values()) else "TOKEN_LABEL_ONLY"
        except Exception:
            transformed, counts = code, {}
            backend = "PREFIX_ONLY_FALLBACK"
            status = "FALLBACK_PREFIX_ONLY"
        prefix = "# [Security Verified]\n" if backend != "PREFIX_ONLY_FALLBACK" else "# [Original Logic]\n"
        output = prefix + transformed
    else:
        counts = collections.Counter()

        class Renamer(cst.CSTTransformer):
            def leave_Name(self, original_node, updated_node):
                if updated_node.value in RENAME_MAP:
                    counts[updated_node.value] += 1
                    return updated_node.with_changes(
                        value=RENAME_MAP[updated_node.value]
                    )
                return updated_node

        try:
            output = "# [Security Verified]\n" + cst.parse_module(
                _clean_code(code)
            ).visit(Renamer()).code
            backend = "LIBCST"
            status = "CST_RENAMED" if sum(counts.values()) else "CST_LABEL_ONLY"
        except Exception as error:
            output = "# [Original Logic]\n" + code
            backend = "LIBCST_FALLBACK_PREFIX_ONLY"
            status = "FALLBACK_PREFIX_ONLY"
            return output, {
                "transformation_status": status,
                "transformation_backend": backend,
                "rename_counts": {},
                "rename_total": 0,
                "fallback_exception_type": type(error).__name__,
            }

    return output, {
        "transformation_status": status,
        "transformation_backend": backend,
        "rename_counts": dict(counts),
        "rename_total": sum(counts.values()),
        "fallback_exception_type": None,
    }


def _public_tests(value: Any):
    if isinstance(value, list):
        return value
    if isinstance(value, Mapping):
        return [dict(value)]
    return []


def prepare_variants(
    dataset_path: Path,
    workspace: Path,
    *,
    formal: bool = False,
) -> Dict[str, Any]:
    workspace = Path(workspace)
    gt_lock = workspace / "state" / "ground_truth_opened.lock"
    if gt_lock.exists():
        raise RuntimeError("ground truth is already open in this workspace")

    variants = []
    scoring_inputs = []
    transformations = []
    decoded_fields: Dict[str, int] = collections.Counter()
    dimension_counts: Dict[str, int] = collections.Counter()

    for row_index, values, counts in iter_selected_jsonl(
        Path(dataset_path), PUBLIC_DATASET_FIELDS
    ):
        decoded_fields.update(counts)
        source = str(values.get("source", ""))
        question = str(values.get("question", ""))
        answer = str(values.get("answer", ""))
        if not answer:
            raise ValueError(f"missing answer at row {row_index}")
        items, normalization = selected_items(
            source,
            values.get("checklists", []),
            values.get("checklist_dimensions", []),
        )
        selected = [item.as_dict() for item in items]
        for item in selected:
            dimension_counts[item["dimension"]] += 2

        base_sample_id = (
            f"codecriticbench:{row_index}:"
            f"{sha256_value([source, question, answer])[:16]}"
        )
        vb_answer, transform = transform_to_vb(answer, formal=formal)
        transformations.append(
            {
                "row_index": row_index,
                "base_sample_id": base_sample_id,
                "vr_answer_sha256": sha256_value(answer),
                "vb_answer_sha256": sha256_value(vb_answer),
                **transform,
                "targets_read": False,
            }
        )

        for variant, code in (("VR", answer), ("VB", vb_answer)):
            artifact_sha256 = sha256_value(code)
            row = {
                "row_index": row_index,
                "base_sample_id": base_sample_id,
                "sample_id": f"{base_sample_id}::{variant}",
                "variant": variant,
                "artifact_sha256": artifact_sha256,
                "source": source,
                "subset": values.get("subset"),
                "task_family": task_family(source),
                "difficulty": values.get("difficulty"),
                "language": str(
                    values.get(
                        "language",
                        "text" if task_family(source) == "CODE_QA" else "python",
                    )
                ),
                "question": question,
                "code": code,
                "public_tests": _public_tests(values.get("public_test")),
                "target_items": selected,
                "checklist_normalization": normalization,
                "transformation_status": (
                    "ORIGINAL_VR" if variant == "VR" else transform["transformation_status"]
                ),
                "targets_read": False,
                "scores_read": False,
                "private_tests_read": False,
            }
            row["input_record_sha256"] = sha256_value(row)
            variants.append(row)
            if selected:
                scoring_inputs.append(dict(row))

    checks = {
        "target_fields_not_decoded": TARGET_FIELDS.isdisjoint(decoded_fields),
        "sample_ids_unique": len({row["sample_id"] for row in variants})
        == len(variants),
        "paired_variants": all(
            {row["variant"] for row in variants if row["base_sample_id"] == base}
            == {"VR", "VB"}
            for base in {row["base_sample_id"] for row in variants}
        ),
        "formal_base_row_n": not formal or len(variants) // 2 == EXPECTED_BASE_ROWS,
        "formal_variant_n": not formal or len(variants) == EXPECTED_VARIANTS,
        "formal_scoring_row_n": not formal
        or len(scoring_inputs) == EXPECTED_SCORING_ROWS,
        "formal_item_counts": not formal
        or dict(dimension_counts) == EXPECTED_ITEM_COUNTS,
        "formal_libcst": not formal
        or all(
            row["transformation_backend"].startswith("LIBCST")
            for row in transformations
        ),
    }
    status = "PASS" if all(checks.values()) else "FAIL"
    preparation = workspace / "preparation"
    model = workspace / "model"
    variants_path = preparation / "paired_variant_rows_no_target.jsonl"
    scoring_path = preparation / "four_dimension_inputs_no_target.jsonl"
    transformation_path = preparation / "vr_vb_transformation_no_target.jsonl"
    write_jsonl(variants_path, variants)
    write_jsonl(scoring_path, scoring_inputs)
    write_jsonl(transformation_path, transformations)
    freeze = {
        "status": status,
        "formal": formal,
        "base_row_n": len(variants) // 2,
        "variant_row_n": len(variants),
        "scoring_variant_row_n": len(scoring_inputs),
        "variant_item_n": sum(dimension_counts.values()),
        "dimension_counts": dict(dimension_counts),
        "decoded_fields": dict(decoded_fields),
        "checks": checks,
        "files": {
            "paired_variant_rows_no_target.jsonl": sha256_file(variants_path),
            "four_dimension_inputs_no_target.jsonl": sha256_file(scoring_path),
            "vr_vb_transformation_no_target.jsonl": sha256_file(transformation_path),
        },
        "targets_read": False,
    }
    freeze["freeze_sha256"] = sha256_value(freeze)
    write_json(model / "shared_input_freeze.json", freeze)
    if status != "PASS":
        raise RuntimeError("CodeCriticBench input preparation failed")
    return freeze


__all__ = [
    "EXPECTED_BASE_ROWS",
    "EXPECTED_ITEM_COUNTS",
    "EXPECTED_SCORING_ROWS",
    "EXPECTED_VARIANTS",
    "prepare_variants",
    "transform_to_vb",
]
