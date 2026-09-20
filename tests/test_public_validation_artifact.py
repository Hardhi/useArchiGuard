from __future__ import annotations

import json
from pathlib import Path


REPO_ROOT = (
    Path(__file__)
    .resolve()
    .parents[1]
)


REPORT = (
    REPO_ROOT
    /
    "artifacts"
    /
    "v76"
    /
    "public_validation"
    /
    "v76_public_validation.json"
)


ENVIRONMENT = (
    REPO_ROOT
    /
    "artifacts"
    /
    "v76"
    /
    "public_validation"
    /
    "environment.json"
)


EXPECTED_VALIDATION_COUNT = 1812

EXPECTED_THRESHOLD = 0.57

EXPECTED_VAL_SCORE = (
    0.8537332684758019
)


def test_public_validation_artifact():

    assert REPORT.exists()

    data = json.loads(
        REPORT.read_text(
            encoding="utf-8"
        )
    )

    assert (
        data[
            "status"
        ]
        ==
        "PASS"
    )

    assert (
        int(
            data[
                "validation_count"
            ]
        )
        ==
        EXPECTED_VALIDATION_COUNT
    )

    assert (
        float(
            data[
                "public_threshold"
            ]
        )
        ==
        EXPECTED_THRESHOLD
    )

    assert (
        float(
            data[
                "public_val_score"
            ]
        )
        ==
        EXPECTED_VAL_SCORE
    )

    assert (
        int(
            data[
                "correctness_decision_mismatch_n"
            ]
        )
        ==
        0
    )

    assert (
        int(
            data[
                "robustness_decision_mismatch_n"
            ]
        )
        ==
        0
    )

    assert (
        data[
            "test_split_accessed"
        ]
        is False
    )


def test_public_validation_environment():

    assert ENVIRONMENT.exists()

    data = json.loads(
        ENVIRONMENT.read_text(
            encoding="utf-8"
        )
    )

    assert (
        data[
            "cuda_available"
        ]
        is True
    )

    assert (
        isinstance(
            data[
                "torch_version"
            ],
            str,
        )
    )

    assert (
        isinstance(
            data[
                "gpu_name"
            ],
            str,
        )
    )