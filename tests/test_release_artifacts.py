from __future__ import annotations

import hashlib
import json
from pathlib import Path


REPO_ROOT = (
    Path(__file__)
    .resolve()
    .parents[1]
)


EXPECTED_CHECKPOINT_SHA256 = (
    "15c0865a34ee48502df7fb5e7f7b26039ef38950a17be8d5d382cf9592ef7459"
)


def sha256_file(
    path: Path,
) -> str:

    hasher = hashlib.sha256()

    with path.open(
        "rb"
    ) as f:

        while True:

            block = f.read(
                1024
                *
                1024
            )

            if not block:
                break

            hasher.update(
                block
            )

    return hasher.hexdigest()


def test_root_release_manifest_and_hashes():

    manifest_path = (
        REPO_ROOT
        /
        "RELEASE_MANIFEST.json"
    )

    sums_path = (
        REPO_ROOT
        /
        "SHA256SUMS.txt"
    )

    audit_path = (
        REPO_ROOT
        /
        "RELEASE_AUDIT.json"
    )


    assert manifest_path.exists()

    assert sums_path.exists()

    assert audit_path.exists()


    manifest = json.loads(
        manifest_path.read_text(
            encoding="utf-8"
        )
    )


    audit = json.loads(
        audit_path.read_text(
            encoding="utf-8"
        )
    )


    sums = {}


    for raw_line in (
        sums_path
        .read_text(
            encoding="utf-8"
        )
        .splitlines()
    ):

        if not raw_line.strip():
            continue

        expected_sha, relative_path = (
            raw_line.split(
                "  ",
                1,
            )
        )

        sums[
            relative_path
        ] = (
            expected_sha
        )


    records = (
        manifest[
            "files"
        ]
    )


    assert (
        manifest[
            "file_count"
        ]
        ==
        len(
            records
        )
    )


    manifest_paths = {

        record[
            "path"
        ]

        for record in records

    }


    assert (
        set(
            sums
        )
        ==
        manifest_paths
    )


    for record in records:

        path = (
            REPO_ROOT
            /
            record[
                "path"
            ]
        )


        assert path.exists()


        assert (
            path.stat().st_size
            ==
            record[
                "size_bytes"
            ]
        )


        actual_sha = (
            sha256_file(
                path
            )
        )


        assert (
            actual_sha
            ==
            record[
                "sha256"
            ]
        )


        assert (
            sums[
                record[
                    "path"
                ]
            ]
            ==
            actual_sha
        )


    assert (
        audit[
            "status"
        ]
        ==
        "PASS"
    )


    assert (
        audit[
            "checks"
        ][
            "stage2_all_passed"
        ]
        is True
    )


    assert (
        audit[
            "checks"
        ][
            "checkpoint_sha256_exact"
        ]
        is True
    )


    assert (
        audit[
            "checkpoint_sha256"
        ]
        ==
        EXPECTED_CHECKPOINT_SHA256
    )


def test_stage2_internal_sha_manifest():

    stage2_root = (
        REPO_ROOT
        /
        "artifacts"
        /
        "v76"
        /
        "stage2"
    )


    sums_path = (
        stage2_root
        /
        "SHA256SUMS.txt"
    )


    assert sums_path.exists()


    for raw_line in (
        sums_path
        .read_text(
            encoding="utf-8"
        )
        .splitlines()
    ):

        if not raw_line.strip():
            continue


        expected_sha, relative_path = (
            raw_line.split(
                "  ",
                1,
            )
        )


        path = (
            stage2_root
            /
            relative_path
        )


        assert path.exists()


        assert (
            sha256_file(
                path
            )
            ==
            expected_sha
        )