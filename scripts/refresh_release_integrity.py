from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List


# ==================================================================================================
# ARCHIGUARD ROOT RELEASE INTEGRITY REFRESH
#
# PURPOSE
# --------------------------------------------------------------------------------------------------
# Rebuild:
#
#   RELEASE_MANIFEST.json
#   SHA256SUMS.txt
#   RELEASE_AUDIT.json
#
# from the CURRENT repository contents.
#
# This script:
#
#   - does NOT modify the V76 checkpoint
#   - does NOT modify Stage-1 artifacts
#   - does NOT modify Stage-2 artifacts
#   - does NOT train anything
#   - does NOT access train/val/test graphs
#
# It only recomputes repository-level integrity metadata.
#
# Intended environment:
#
#   Local GitHub working tree
#
# Example:
#
#   E:\Users\admin\Documents\GitHub\useArchiGuard
#
# Usage:
#
#   python scripts/refresh_release_integrity.py
#
# ==================================================================================================


SCRIPT_PATH = Path(__file__).resolve()

REPO_ROOT = SCRIPT_PATH.parent.parent


MANIFEST_PATH = (
    REPO_ROOT
    /
    "RELEASE_MANIFEST.json"
)


AUDIT_PATH = (
    REPO_ROOT
    /
    "RELEASE_AUDIT.json"
)


SHA256SUMS_PATH = (
    REPO_ROOT
    /
    "SHA256SUMS.txt"
)


CHECKPOINT_PATH = (
    REPO_ROOT
    /
    "checkpoints"
    /
    "wrsg_hgt_v76_seed42.pt"
)


TRAINER_PATH = (
    REPO_ROOT
    /
    "artifacts"
    /
    "v76"
    /
    "stage1"
    /
    "original"
    /
    "step5s_c_clean_masked_runtime_hgt_trainer.py"
)


GRAPH_SPEC_PATH = (
    REPO_ROOT
    /
    "artifacts"
    /
    "v76"
    /
    "stage1"
    /
    "config"
    /
    "graph_spec.json"
)


VARIANT_PLAN_PATH = (
    REPO_ROOT
    /
    "artifacts"
    /
    "v76"
    /
    "stage1"
    /
    "config"
    /
    "variant_plan.json"
)


METRICS_PATH = (
    REPO_ROOT
    /
    "artifacts"
    /
    "v76"
    /
    "stage1"
    /
    "results"
    /
    "metrics.json"
)


TRAINING_LOG_PATH = (
    REPO_ROOT
    /
    "artifacts"
    /
    "v76"
    /
    "stage1"
    /
    "results"
    /
    "training_log.csv"
)


STAGE1_SUMMARY_PATH = (
    REPO_ROOT
    /
    "artifacts"
    /
    "v76"
    /
    "stage1"
    /
    "audit"
    /
    "stage1_summary.json"
)


STAGE2_SUMMARY_PATH = (
    REPO_ROOT
    /
    "artifacts"
    /
    "v76"
    /
    "stage2"
    /
    "audit"
    /
    "stage2_summary.json"
)


MODEL_MANIFEST_PATH = (
    REPO_ROOT
    /
    "MODEL_MANIFEST.md"
)


README_PATH = (
    REPO_ROOT
    /
    "README.md"
)


PYPROJECT_PATH = (
    REPO_ROOT
    /
    "pyproject.toml"
)


EXPECTED_CHECKPOINT_SHA256 = (
    "15c0865a34ee48502df7fb5e7f7b26039ef38950a17be8d5d382cf9592ef7459"
)


EXPECTED_TRAINER_SHA256 = (
    "d35ad3bdd5d8149ceea7f1842f1585e5a747b758c376836b5c33af92a26efee8"
)


FORMAL_VARIANT = (
    "hgt_full_profile_clean__profile_profile__rt_full__sel_performance__h128_l2"
)


# ==================================================================================================
# FILE-SELECTION POLICY
# ==================================================================================================
#
# We intentionally exclude:
#
#   .git/
#   Python cache files
#   pytest cache
#   packaging cache
#   local environments
#   release metadata files themselves
#
# The release metadata files themselves cannot safely hash themselves.
#
# ==================================================================================================


EXCLUDED_TOP_LEVEL_NAMES = {

    ".git",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".idea",
    ".vscode",
    ".venv",
    "venv",
    "env",
    "build",
    "dist",

}


EXCLUDED_FILE_NAMES = {

    "RELEASE_MANIFEST.json",
    "RELEASE_AUDIT.json",
    "SHA256SUMS.txt",

    ".DS_Store",

}


EXCLUDED_SUFFIXES = {

    ".pyc",
    ".pyo",

}


def sha256_file(
    path: Path,
) -> str:

    digest = hashlib.sha256()

    with path.open(
        "rb"
    ) as handle:

        while True:

            block = handle.read(
                1024
                *
                1024
            )

            if not block:

                break

            digest.update(
                block
            )

    return digest.hexdigest()


def is_git_lfs_pointer(
    path: Path,
) -> bool:

    try:

        if (
            path.stat().st_size
            >
            4096
        ):

            return False


        head = (
            path
            .read_bytes()[
                :512
            ]
        )


        return (
            b"version https://git-lfs.github.com/spec/v1"
            in
            head
        )

    except Exception:

        return False


def relative_posix(
    path: Path,
) -> str:

    return (
        path
        .relative_to(
            REPO_ROOT
        )
        .as_posix()
    )


def should_include_file(
    path: Path,
) -> bool:

    if not path.is_file():

        return False


    relative = (
        path
        .relative_to(
            REPO_ROOT
        )
    )


    if not relative.parts:

        return False


    if (
        relative.parts[
            0
        ]
        in
        EXCLUDED_TOP_LEVEL_NAMES
    ):

        return False


    if (
        path.name
        in
        EXCLUDED_FILE_NAMES
    ):

        return False


    if (
        path.suffix.lower()
        in
        EXCLUDED_SUFFIXES
    ):

        return False


    # Python cache folders anywhere in the tree.

    if (
        "__pycache__"
        in
        relative.parts
    ):

        return False


    # Editable-install metadata generated locally.

    if any(

        part.endswith(
            ".egg-info"
        )

        for part in (
            relative.parts
        )

    ):

        return False


    # Do not include accidental local ZIP exports.

    if (
        path.suffix.lower()
        ==
        ".zip"
    ):

        return False


    return True


def collect_release_files() -> List[Path]:

    files = [

        path

        for path in (
            REPO_ROOT.rglob(
                "*"
            )
        )

        if should_include_file(
            path
        )

    ]


    files.sort(
        key=
            lambda path:
                relative_posix(
                    path
                )
    )


    return files


def load_existing_manifest() -> Dict[str, Any]:

    if not MANIFEST_PATH.exists():

        return {}


    try:

        return json.loads(

            MANIFEST_PATH.read_text(
                encoding="utf-8"
            )

        )

    except Exception:

        return {}


def build_manifest_record(
    path: Path,
    old_record: Dict[str, Any] | None = None,
) -> Dict[str, Any]:

    relative = (
        relative_posix(
            path
        )
    )


    record: Dict[str, Any] = {}


    # Preserve any previous non-integrity metadata if present.

    if old_record:

        record.update(
            old_record
        )


    record[
        "path"
    ] = relative


    record[
        "size_bytes"
    ] = (
        path
        .stat()
        .st_size
    )


    record[
        "sha256"
    ] = (
        sha256_file(
            path
        )
    )


    return record


def read_json_if_exists(
    path: Path,
) -> Dict[str, Any] | None:

    if not path.exists():

        return None


    try:

        obj = json.loads(

            path.read_text(
                encoding="utf-8"
            )

        )


        if isinstance(
            obj,
            dict,
        ):

            return obj


    except Exception:

        pass


    return None


def write_json(
    path: Path,
    value: Dict[str, Any],
) -> None:

    text = json.dumps(

        value,

        indent=2,

        ensure_ascii=False,

        sort_keys=True,

    )


    path.write_text(

        text
        +
        "\n",

        encoding="utf-8",

        newline="\n",

    )


# ==================================================================================================
# PREFLIGHT
# ==================================================================================================


print(
    "="
    *
    120
)

print(
    "ARCHIGUARD ROOT RELEASE INTEGRITY REFRESH"
)

print(
    "="
    *
    120
)


print(
    "REPOSITORY:"
)

print(
    REPO_ROOT
)


if not CHECKPOINT_PATH.exists():

    raise FileNotFoundError(
        CHECKPOINT_PATH
    )


if not TRAINER_PATH.exists():

    raise FileNotFoundError(
        TRAINER_PATH
    )


checkpoint_sha = (
    sha256_file(
        CHECKPOINT_PATH
    )
)


trainer_sha = (
    sha256_file(
        TRAINER_PATH
    )
)


print(
    "\nCHECKPOINT SHA256:"
)

print(
    checkpoint_sha
)


print(
    "\nTRAINER SHA256:"
)

print(
    trainer_sha
)


if (
    checkpoint_sha
    !=
    EXPECTED_CHECKPOINT_SHA256
):

    raise RuntimeError(

        "V76 checkpoint SHA256 mismatch. "
        "Release metadata will NOT be regenerated."

    )


if (
    trainer_sha
    !=
    EXPECTED_TRAINER_SHA256
):

    raise RuntimeError(

        "Historical V76 trainer SHA256 mismatch. "
        "Release metadata will NOT be regenerated."

    )


if is_git_lfs_pointer(
    CHECKPOINT_PATH
):

    raise RuntimeError(

        "The V76 checkpoint is a Git LFS pointer "
        "instead of the real checkpoint."

    )


print(
    "\nFROZEN V76 IDENTITY: PASS"
)


# ==================================================================================================
# READ STAGE SUMMARIES
# ==================================================================================================


stage1_summary = (
    read_json_if_exists(
        STAGE1_SUMMARY_PATH
    )
)


stage2_summary = (
    read_json_if_exists(
        STAGE2_SUMMARY_PATH
    )
)


if (
    stage1_summary
    is
    None
):

    raise RuntimeError(

        "Stage-1 summary is missing or invalid: "
        f"{STAGE1_SUMMARY_PATH}"

    )


if (
    stage2_summary
    is
    None
):

    raise RuntimeError(

        "Stage-2 summary is missing or invalid: "
        f"{STAGE2_SUMMARY_PATH}"

    )


stage1_pass = (

    str(
        stage1_summary.get(
            "status",
            ""
        )
    ).upper()
    ==
    "PASS"

)


stage2_pass = (

    str(
        stage2_summary.get(
            "status",
            ""
        )
    ).upper()
    ==
    "PASS"

    and

    bool(
        stage2_summary.get(
            "all_passed",
            False
        )
    )

)


print(
    "\nSTAGE 1 PASS:",
    stage1_pass
)


print(
    "STAGE 2 PASS:",
    stage2_pass
)


if not stage1_pass:

    raise RuntimeError(
        "Stage 1 is not certified PASS."
    )


if not stage2_pass:

    raise RuntimeError(
        "Stage 2 is not certified PASS."
    )


# ==================================================================================================
# BUILD ROOT RELEASE MANIFEST
# ==================================================================================================


print(
    "\n"
    +
    "="
    *
    120
)

print(
    "BUILD ROOT RELEASE MANIFEST"
)

print(
    "="
    *
    120
)


release_files = (
    collect_release_files()
)


print(
    "release files:",
    len(
        release_files
    )
)


existing_manifest = (
    load_existing_manifest()
)


old_records_by_path: Dict[str, Dict[str, Any]] = {}


for old_record in (
    existing_manifest.get(
        "files",
        []
    )
):

    if not isinstance(
        old_record,
        dict,
    ):

        continue


    old_path = (
        old_record.get(
            "path"
        )
    )


    if isinstance(
        old_path,
        str,
    ):

        old_records_by_path[
            old_path.replace(
                "\\",
                "/"
            )
        ] = (
            old_record
        )


records = []


for path in (
    release_files
):

    relative = (
        relative_posix(
            path
        )
    )


    records.append(

        build_manifest_record(

            path,

            old_records_by_path.get(
                relative
            ),

        )

    )


manifest: Dict[str, Any] = {}


# Preserve existing high-level descriptive metadata.

for key, value in (
    existing_manifest.items()
):

    if key in {

        "files",
        "file_count",
        "generated_at",

    }:

        continue


    manifest[
        key
    ] = value


manifest[
    "release_name"
] = (
    manifest.get(
        "release_name"
    )
    or
    "ArchiGuard V76 Certified HGT Release"
)


manifest[
    "formal_variant"
] = FORMAL_VARIANT


manifest[
    "generated_at"
] = (
    datetime.now(
        timezone.utc
    )
    .isoformat()
)


manifest[
    "file_count"
] = len(
    records
)


manifest[
    "files"
] = records


write_json(
    MANIFEST_PATH,
    manifest,
)


print(
    "WROTE:"
)

print(
    MANIFEST_PATH
)


# ==================================================================================================
# BUILD ROOT SHA256SUMS
# ==================================================================================================


print(
    "\n"
    +
    "="
    *
    120
)

print(
    "BUILD ROOT SHA256SUMS"
)

print(
    "="
    *
    120
)


sha_lines = [


    (
        f"{record['sha256']}  "
        f"{record['path']}"
    )

    for record in (
        records
    )

]


SHA256SUMS_PATH.write_text(

    "\n".join(
        sha_lines
    )
    +
    "\n",

    encoding="utf-8",

    newline="\n",

)


print(
    "WROTE:"
)

print(
    SHA256SUMS_PATH
)


# ==================================================================================================
# SELF-VERIFY MANIFEST + SHA256SUMS
# ==================================================================================================


print(
    "\n"
    +
    "="
    *
    120
)

print(
    "SELF-VERIFY ROOT RELEASE RECORDS"
)

print(
    "="
    *
    120
)


verification_failures = []


for record in (
    records
):

    path = (
        REPO_ROOT
        /
        record[
            "path"
        ]
    )


    if not path.exists():

        verification_failures.append(

            {

                "path":
                    record[
                        "path"
                    ],

                "reason":
                    "missing",

            }

        )

        continue


    current_size = (
        path
        .stat()
        .st_size
    )


    if (
        current_size
        !=
        record[
            "size_bytes"
        ]
    ):

        verification_failures.append(

            {

                "path":
                    record[
                        "path"
                    ],

                "reason":
                    "size",

                "expected":
                    record[
                        "size_bytes"
                    ],

                "actual":
                    current_size,

            }

        )


    current_sha = (
        sha256_file(
            path
        )
    )


    if (
        current_sha
        !=
        record[
            "sha256"
        ]
    ):

        verification_failures.append(

            {

                "path":
                    record[
                        "path"
                    ],

                "reason":
                    "sha256",

                "expected":
                    record[
                        "sha256"
                    ],

                "actual":
                    current_sha,

            }

        )


print(
    "verification failures:",
    len(
        verification_failures
    )
)


if verification_failures:

    print(

        json.dumps(

            verification_failures[
                :20
            ],

            indent=2,

        )

    )


    raise RuntimeError(

        "Root release manifest self-verification failed."

    )


print(
    "ROOT MANIFEST SELF-VERIFICATION: PASS"
)


# ==================================================================================================
# BUILD RELEASE AUDIT
# ==================================================================================================


print(
    "\n"
    +
    "="
    *
    120
)

print(
    "BUILD RELEASE AUDIT"
)

print(
    "="
    *
    120
)


checks = {

    "release_root_exists":
        REPO_ROOT.exists(),

    "release_checkpoint_exists":
        CHECKPOINT_PATH.exists(),

    "checkpoint_not_lfs_pointer":
        not is_git_lfs_pointer(
            CHECKPOINT_PATH
        ),

    "checkpoint_sha256_exact":
        (
            checkpoint_sha
            ==
            EXPECTED_CHECKPOINT_SHA256
        ),

    "trainer_exists":
        TRAINER_PATH.exists(),

    "trainer_sha256_exact":
        (
            trainer_sha
            ==
            EXPECTED_TRAINER_SHA256
        ),

    "graph_spec_present":
        GRAPH_SPEC_PATH.exists(),

    "variant_plan_present":
        VARIANT_PLAN_PATH.exists(),

    "metrics_present":
        METRICS_PATH.exists(),

    "training_log_present":
        TRAINING_LOG_PATH.exists(),

    "stage1_certified":
        stage1_pass,

    "stage2_certified":
        stage2_pass,

    "stage2_all_passed":
        stage2_pass,

    "manifest_present":
        MANIFEST_PATH.exists(),

    "model_manifest_present":
        MODEL_MANIFEST_PATH.exists(),

    "readme_present":
        README_PATH.exists(),

    "pyproject_present":
        PYPROJECT_PATH.exists(),

    "sha256sums_present":
        SHA256SUMS_PATH.exists(),

    "manifest_self_verification":
        (
            len(
                verification_failures
            )
            ==
            0
        ),

}


release_status = (

    "PASS"

    if all(
        checks.values()
    )

    else
    "FAIL"

)


audit = {

    "status":
        release_status,

    "formal_variant":
        FORMAL_VARIANT,

    "generated_at":
        datetime.now(
            timezone.utc
        )
        .isoformat(),

    "checks":
        checks,

    "checkpoint_sha256":
        checkpoint_sha,

    "trainer_sha256":
        trainer_sha,

    "v76_checkpoint": {

        "path":
            relative_posix(
                CHECKPOINT_PATH
            ),

        "exists":
            CHECKPOINT_PATH.exists(),

        "size_bytes":
            CHECKPOINT_PATH
            .stat()
            .st_size,

        "sha256":
            checkpoint_sha,

        "git_lfs_pointer":
            is_git_lfs_pointer(
                CHECKPOINT_PATH
            ),

    },

    "v76_trainer": {

        "path":
            relative_posix(
                TRAINER_PATH
            ),

        "exists":
            TRAINER_PATH.exists(),

        "size_bytes":
            TRAINER_PATH
            .stat()
            .st_size,

        "sha256":
            trainer_sha,

    },

    "stage1": {

        "summary_path":
            relative_posix(
                STAGE1_SUMMARY_PATH
            ),

        "status":
            stage1_summary.get(
                "status"
            ),

    },

    "stage2": {

        "summary_path":
            relative_posix(
                STAGE2_SUMMARY_PATH
            ),

        "status":
            stage2_summary.get(
                "status"
            ),

        "all_passed":
            stage2_summary.get(
                "all_passed"
            ),

    },

    "root_manifest": {

        "file_count":
            len(
                records
            ),

        "verification_failures":
            len(
                verification_failures
            ),

    },

}


write_json(
    AUDIT_PATH,
    audit,
)


print(
    "WROTE:"
)

print(
    AUDIT_PATH
)


print(
    "\nRELEASE STATUS:",
    release_status
)


if (
    release_status
    !=
    "PASS"
):

    failed_checks = [

        key

        for key, value in (
            checks.items()
        )

        if not value

    ]


    print(
        "FAILED CHECKS:"
    )

    print(
        failed_checks
    )


    raise RuntimeError(

        "Release integrity refresh completed "
        "with failed audit checks."

    )


# ==================================================================================================
# FINAL SUMMARY
# ==================================================================================================


print(
    "\n"
    +
    "="
    *
    120
)

print(
    "ROOT RELEASE INTEGRITY REFRESH COMPLETE"
)

print(
    "="
    *
    120
)


print(
    "STATUS: PASS"
)


print(
    "FILES IN ROOT MANIFEST:",
    len(
        records
    )
)


print(
    "CHECKPOINT SHA256:"
)

print(
    checkpoint_sha
)


print(
    "TRAINER SHA256:"
)

print(
    trainer_sha
)


print(
    "STAGE 1:"
)

print(
    "PASS"
)


print(
    "STAGE 2:"
)

print(
    "PASS"
)


print(
    "\nUPDATED:"
)

print(
    relative_posix(
        MANIFEST_PATH
    )
)

print(
    relative_posix(
        SHA256SUMS_PATH
    )
)

print(
    relative_posix(
        AUDIT_PATH
    )
)


print(
    "\nNo model files were modified."
)

print(
    "No training was performed."
)

print(
    "No server data were accessed."
)

print(
    "="
    *
    120
)