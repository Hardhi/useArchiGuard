from __future__ import annotations

import json
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]

MANIFEST = (
    REPO_ROOT
    / "data"
    / "manifests"
    / "v76_data_inventory.json"
)


EXPECTED_TRAIN_SHA256 = (
    "4d47415a3636ec483db28b51040cd1d03bc642da0f1fb40cb38b5c88b0c5be5f"
)

EXPECTED_VAL_SHA256 = (
    "7b782547684f2c4d1556a89e07c564fba32a467ddba4d6e15557728ee24ac2cd"
)

EXPECTED_TEST_SHA256 = (
    "e0a9b69ce94691dc56b9c7ab2d68b6981ca9eeae9d4125fc0eda2053d850cc51"
)


def test_v76_data_manifest_exists():

    assert MANIFEST.exists()


def test_v76_data_manifest_identity():

    data = json.loads(
        MANIFEST.read_text(
            encoding="utf-8"
        )
    )

    assert data["train"]["graphs_n"] == 15688
    assert data["val"]["graphs_n"] == 1812
    assert data["test"]["graphs_n"] == 1790

    assert (
        data["train"]["sha256"]
        ==
        EXPECTED_TRAIN_SHA256
    )

    assert (
        data["val"]["sha256"]
        ==
        EXPECTED_VAL_SHA256
    )

    assert (
        data["test"]["sha256"]
        ==
        EXPECTED_TEST_SHA256
    )


def test_v76_manifest_points_to_v75_graph_source():

    data = json.loads(
        MANIFEST.read_text(
            encoding="utf-8"
        )
    )

    train_path = data["train"]["path"]
    val_path = data["val"]["path"]

    expected_fragment = (
        "v75_step5s_b_runtime_profile_real_nodefeatures"
    )

    assert expected_fragment in train_path
    assert expected_fragment in val_path

    assert train_path.endswith(
        "augmented_graphs/"
        "step5d_patch_merged_graphs_train.pt"
    )

    assert val_path.endswith(
        "augmented_graphs/"
        "step5d_patch_merged_graphs_val.pt"
    )