from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


# ==================================================================================================
# ARCHIGUARD ROOT RELEASE ARTIFACT BUILDER
# ==================================================================================================
#
# PURPOSE
# --------------------------------------------------------------------------------------------------
# Rebuild the repository-level:
#
#   RELEASE_MANIFEST.json
#   RELEASE_AUDIT.json
#   SHA256SUMS.txt
#
# from the CURRENT repository contents.
#
# This script does NOT:
#
#   - modify the V76 checkpoint
#   - modify Stage 1 artifacts
#   - modify Stage 2 artifacts
#   - train a model
#   - access validation/test datasets
#
# It only recalculates repository file sizes and SHA256 hashes.
#
# ==================================================================================================


SCRIPT_PATH = Path(__file__).resolve()

REPO_ROOT = (
    SCRIPT_PATH
    .parent
    .parent
    .resolve()
)


# ==================================================================================================
# 1. FROZEN V76 IDENTITIES
# ==================================================================================================

FORMAL_VARIANT = (
    "hgt_full_profile_clean__profile_profile__rt_full__sel_performance__h128_l2"
)

FORMAL_SEED = 42

EXPECTED_CHECKPOINT_SHA256 = (
    "15c0865a34ee48502df7fb5e7f7b26039ef38950a17be8d5d382cf9592ef7459"
)

EXPECTED_TRAINER_SHA256 = (
    "d35ad3bdd5d8149ceea7f1842f1585e5a747b758c376836b5c33af92a26efee8"
)


CHECKPOINT_PATH = (
    REPO_ROOT
    /
    "checkpoints"
    /
    "wrsg_hgt_v76_seed42.pt"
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


# ==================================================================================================
# 2. FIND HISTORICAL V76 TRAINER
# ==================================================================================================

TRAINER_FILENAME = (
    "step5s_c_clean_masked_runtime_hgt_trainer.py"
)


trainer_candidates = sorted(

    REPO_ROOT.glob(
        f"artifacts/v76/**/{TRAINER_FILENAME}"
    )

)


if not trainer_candidates:

    raise RuntimeError(
        f"Unable to find {TRAINER_FILENAME}"
    )


if len(trainer_candidates) > 1:

    print(
        "WARNING: multiple trainer copies found:"
    )

    for item in trainer_candidates:

        print(
            "  ",
            item.relative_to(
                REPO_ROOT
            )
        )


TRAINER_PATH = (
    trainer_candidates[
        0
    ]
)


# ==================================================================================================
# 3. GENERATED ROOT FILES
#
# These MUST NOT be included in their own manifest.
#
# Otherwise RELEASE_MANIFEST.json would need to contain its own hash,
# which is recursively impossible.
# ==================================================================================================

GENERATED_ROOT_FILES = {

    "RELEASE_MANIFEST.json",
    "RELEASE_AUDIT.json",
    "SHA256SUMS.txt",

}


# ==================================================================================================
# 4. FILES / DIRECTORIES THAT MUST NEVER ENTER RELEASE MANIFEST
# ==================================================================================================

EXCLUDED_DIR_NAMES = {

    ".git",
    ".pytest_cache",
    "__pycache__",
    ".mypy_cache",
    ".ruff_cache",
    ".idea",
    ".vscode",
    ".venv",
    "venv",
    "env",
    "runs",
    "server_runs",
    "model_weights",
    "private_data",
    "score_shards",
    "shards",
    "state",
    "output",

}


EXCLUDED_FILE_SUFFIXES = {

    ".pyc",
    ".pyo",
    ".zip",
    ".safetensors",
    ".bin",

}


EXCLUDED_FILE_NAMES = {

    ".DS_Store",
    "Thumbs.db",

}


# ==================================================================================================
# 5. HELPERS
# ==================================================================================================

def sha256_file(
    path: Path,
) -> str:

    hasher = hashlib.sha256()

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

            hasher.update(
                block
            )

    return hasher.hexdigest()


def write_text_lf(
    path: Path,
    text: str,
) -> None:

    """
    Write generated release metadata using LF line endings on all platforms.
    """

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )


    temporary_path = Path(
        str(path)
        +
        ".tmp"
    )


    with temporary_path.open(

        "w",

        encoding=
            "utf-8",

        newline=
            "\n",

    ) as handle:

        handle.write(
            text
        )

        handle.flush()

        os.fsync(
            handle.fileno()
        )


    os.replace(
        temporary_path,
        path,
    )


def write_json_lf(
    path: Path,
    obj: Any,
) -> None:

    text = json.dumps(

        obj,

        indent=
            2,

        ensure_ascii=
            False,

        sort_keys=
            True,

    )


    write_text_lf(

        path,

        text
        +
        "\n",

    )


def should_include_file(
    path: Path,
) -> bool:

    relative = (
        path.relative_to(
            REPO_ROOT
        )
    )


    # ----------------------------------------------------------------------------------------------
    # Exclude generated root release metadata.
    # ----------------------------------------------------------------------------------------------

    if (

        len(
            relative.parts
        )
        ==
        1

        and

        relative.name
        in
        GENERATED_ROOT_FILES

    ):

        return False


    # ----------------------------------------------------------------------------------------------
    # Exclude Git / caches / environments.
    # ----------------------------------------------------------------------------------------------

    if any(

        part
        in
        EXCLUDED_DIR_NAMES

        for part in (
            relative.parts
        )

    ):

        return False


    # ----------------------------------------------------------------------------------------------
    # Exclude Python bytecode and OS metadata.
    # ----------------------------------------------------------------------------------------------

    if (
        path.suffix.lower()
        in
        EXCLUDED_FILE_SUFFIXES
    ):

        return False


    if (
        path.name
        in
        EXCLUDED_FILE_NAMES
    ):

        return False


    # ----------------------------------------------------------------------------------------------
    # Exclude editable-install metadata generated locally by pip.
    # ----------------------------------------------------------------------------------------------

    if any(

        part.endswith(
            ".egg-info"
        )

        for part in (
            relative.parts
        )

    ):

        return False


    return True


def collect_release_files() -> list[Path]:

    files = []


    for path in (
        REPO_ROOT.rglob(
            "*"
        )
    ):

        if not path.is_file():

            continue


        if not should_include_file(
            path
        ):

            continue


        files.append(
            path
        )


    files.sort(

        key=lambda item:

            item
            .relative_to(
                REPO_ROOT
            )
            .as_posix()

    )


    return files


def file_record(
    path: Path,
) -> dict[str, Any]:

    relative = (

        path
        .relative_to(
            REPO_ROOT
        )
        .as_posix()

    )


    return {

        "path":
            relative,

        "size_bytes":
            path.stat().st_size,

        "sha256":
            sha256_file(
                path
            ),

    }


def is_probably_git_lfs_pointer(
    path: Path,
) -> bool:

    try:

        if (
            path.stat().st_size
            >
            1024
        ):

            return False


        raw = path.read_bytes()


        return raw.startswith(

            b"version https://git-lfs.github.com/spec/v1"

        )

    except Exception:

        return False


# ==================================================================================================
# 6. PREFLIGHT
# ==================================================================================================

print(
    "=" * 120
)

print(
    "ARCHIGUARD ROOT RELEASE ARTIFACT BUILDER"
)

print(
    "=" * 120
)


print(
    "Repository:"
)

print(
    REPO_ROOT
)


print(
    "\nCheckpoint:"
)

print(
    CHECKPOINT_PATH
)


print(
    "\nHistorical trainer:"
)

print(
    TRAINER_PATH
)


if not CHECKPOINT_PATH.exists():

    raise FileNotFoundError(
        CHECKPOINT_PATH
    )


if not TRAINER_PATH.exists():

    raise FileNotFoundError(
        TRAINER_PATH
    )


# ==================================================================================================
# 7. VERIFY FROZEN CHECKPOINT
# ==================================================================================================

checkpoint_sha256 = (
    sha256_file(
        CHECKPOINT_PATH
    )
)


checkpoint_size = (
    CHECKPOINT_PATH
    .stat()
    .st_size
)


checkpoint_is_lfs_pointer = (
    is_probably_git_lfs_pointer(
        CHECKPOINT_PATH
    )
)


print(
    "\nCheckpoint SHA256:"
)

print(
    checkpoint_sha256
)


print(
    "Checkpoint size:"
)

print(
    checkpoint_size
)


print(
    "Checkpoint is LFS pointer:"
)

print(
    checkpoint_is_lfs_pointer
)


if (
    checkpoint_sha256
    !=
    EXPECTED_CHECKPOINT_SHA256
):

    raise RuntimeError(

        "Frozen V76 checkpoint SHA256 changed.\n"
        f"Expected: {EXPECTED_CHECKPOINT_SHA256}\n"
        f"Actual:   {checkpoint_sha256}"

    )


if checkpoint_is_lfs_pointer:

    raise RuntimeError(

        "Checkpoint is a Git LFS pointer, "
        "not the real checkpoint."

    )


# ==================================================================================================
# 8. VERIFY HISTORICAL TRAINER
# ==================================================================================================

trainer_sha256 = (
    sha256_file(
        TRAINER_PATH
    )
)


trainer_size = (
    TRAINER_PATH
    .stat()
    .st_size
)


print(
    "\nTrainer SHA256:"
)

print(
    trainer_sha256
)


print(
    "Trainer size:"
)

print(
    trainer_size
)


if (
    trainer_sha256
    !=
    EXPECTED_TRAINER_SHA256
):

    raise RuntimeError(

        "Historical V76 trainer SHA256 changed.\n"
        f"Expected: {EXPECTED_TRAINER_SHA256}\n"
        f"Actual:   {trainer_sha256}"

    )


# ==================================================================================================
# 9. VERIFY STAGE 2 CERTIFICATION
# ==================================================================================================

stage2_present = (
    STAGE2_SUMMARY_PATH.exists()
)


stage2_status = None
stage2_all_passed = None


if stage2_present:

    stage2_summary = json.loads(

        STAGE2_SUMMARY_PATH.read_text(
            encoding=
                "utf-8"
        )

    )


    stage2_status = (
        stage2_summary.get(
            "status"
        )
    )


    stage2_all_passed = (
        stage2_summary.get(
            "all_passed"
        )
    )


print(
    "\nStage 2 summary present:"
)

print(
    stage2_present
)


print(
    "Stage 2 status:"
)

print(
    stage2_status
)


print(
    "Stage 2 all_passed:"
)

print(
    stage2_all_passed
)


if not stage2_present:

    raise RuntimeError(
        "Stage 2 certification is missing."
    )


if (
    stage2_status
    !=
    "PASS"
):

    raise RuntimeError(

        "Stage 2 certification does not have "
        "status=PASS."

    )


if (
    stage2_all_passed
    is not True
):

    raise RuntimeError(

        "Stage 2 certification does not have "
        "all_passed=true."

    )


# ==================================================================================================
# 10. COLLECT CURRENT RELEASE FILES
# ==================================================================================================

print(
    "\n"
    +
    "=" * 120
)

print(
    "COLLECT CURRENT REPOSITORY FILES"
)

print(
    "=" * 120
)


release_files = (
    collect_release_files()
)


records = [

    file_record(
        path
    )

    for path in (
        release_files
    )

]


print(
    "Release file count:"
)

print(
    len(
        records
    )
)


# ==================================================================================================
# 11. BUILD RELEASE MANIFEST
# ==================================================================================================

generated_at = (
    datetime.now(
        timezone.utc
    )
    .isoformat()
)


manifest = {

    "release_name":
        "useArchiGuard",

    "release_version":
        "0.1.0",

    "purpose":
        (
            "Certified public ArchiGuard V76 HGT implementation "
            "and frozen validation-replay artifacts."
        ),

    "generated_at":
        generated_at,

    "formal_variant":
        FORMAL_VARIANT,

    "formal_seed":
        FORMAL_SEED,

    "exact_v76_checkpoint_sha256":
        EXPECTED_CHECKPOINT_SHA256,

    "exact_v76_trainer_sha256":
        EXPECTED_TRAINER_SHA256,

    "policy": {

        "checkpoint_reserialized":
            False,

        "formal_checkpoint_byte_exact":
            True,

        "stage2_validation_replay_certified":
            True,

        "exact_historical_training_replay_certified":
            False,

        "random_initialization_may_be_called_exact_replay":
            False,

        "test_split_accessed_by_stage2":
            False,

    },

    "file_count":
        len(
            records
        ),

    "files":
        records,

}


manifest_path = (
    REPO_ROOT
    /
    "RELEASE_MANIFEST.json"
)


write_json_lf(

    manifest_path,

    manifest,

)


print(
    "\nWrote:"
)

print(
    manifest_path
)


# ==================================================================================================
# 12. BUILD SHA256SUMS
# ==================================================================================================

sha_lines = [

    (
        f"{record['sha256']}  "
        f"{record['path']}"
    )

    for record in (
        records
    )

]


sha256sums_path = (
    REPO_ROOT
    /
    "SHA256SUMS.txt"
)


write_text_lf(

    sha256sums_path,

    "\n".join(
        sha_lines
    )
    +
    "\n",

)


print(
    "Wrote:"
)

print(
    sha256sums_path
)


# ==================================================================================================
# 13. BUILD RELEASE AUDIT
# ==================================================================================================

stage1_root = (
    REPO_ROOT
    /
    "artifacts"
    /
    "v76"
    /
    "stage1"
)


stage2_root = (
    REPO_ROOT
    /
    "artifacts"
    /
    "v76"
    /
    "stage2"
)


checks = {

    "release_root_exists":
        REPO_ROOT.exists(),

    "checkpoint_exists":
        CHECKPOINT_PATH.exists(),

    "checkpoint_not_lfs_pointer":
        not checkpoint_is_lfs_pointer,

    "checkpoint_sha256_exact":
        (
            checkpoint_sha256
            ==
            EXPECTED_CHECKPOINT_SHA256
        ),

    "trainer_exists":
        TRAINER_PATH.exists(),

    "trainer_sha256_exact":
        (
            trainer_sha256
            ==
            EXPECTED_TRAINER_SHA256
        ),

    "stage1_present":
        stage1_root.exists(),

    "stage2_present":
        stage2_root.exists(),

    "stage2_status_pass":
        (
            stage2_status
            ==
            "PASS"
        ),

    "stage2_all_passed":
        (
            stage2_all_passed
            is True
        ),

    "manifest_generated":
        manifest_path.exists(),

    "sha256sums_generated":
        sha256sums_path.exists(),

}


audit_status = (

    "PASS"

    if all(
        checks.values()
    )

    else
    "FAIL"

)


audit = {

    "status":
        audit_status,

    "generated_at":
        generated_at,

    "release_name":
        "useArchiGuard",

    "formal_variant":
        FORMAL_VARIANT,

    "formal_seed":
        FORMAL_SEED,

    "file_count":
        len(
            records
        ),

    "checkpoint_sha256":
        checkpoint_sha256,

    "trainer_sha256":
        trainer_sha256,

    "stage2_validation_count":
        stage2_summary.get(
            "validation",
            {}
        ).get(
            "count"
        ),

    "stage2_threshold":
        stage2_summary.get(
            "checkpoint",
            {}
        ).get(
            "threshold"
        ),

    "stage2_val_score":
        stage2_summary.get(
            "checkpoint",
            {}
        ).get(
            "val_score"
        ),

    "checks":
        checks,

    "v76_checkpoint": {

        "path":
            CHECKPOINT_PATH
            .relative_to(
                REPO_ROOT
            )
            .as_posix(),

        "exists":
            CHECKPOINT_PATH.exists(),

        "sha256":
            checkpoint_sha256,

        "size_bytes":
            checkpoint_size,

        "git_lfs_pointer":
            checkpoint_is_lfs_pointer,

    },

    "v76_trainer": {

        "path":
            TRAINER_PATH
            .relative_to(
                REPO_ROOT
            )
            .as_posix(),

        "exists":
            TRAINER_PATH.exists(),

        "sha256":
            trainer_sha256,

        "size_bytes":
            trainer_size,

    },

    "stage2": {

        "summary_path":
            STAGE2_SUMMARY_PATH
            .relative_to(
                REPO_ROOT
            )
            .as_posix(),

        "status":
            stage2_status,

        "all_passed":
            stage2_all_passed,

    },

}


audit_path = (
    REPO_ROOT
    /
    "RELEASE_AUDIT.json"
)


write_json_lf(

    audit_path,

    audit,

)


print(
    "Wrote:"
)

print(
    audit_path
)


if (
    audit_status
    !=
    "PASS"
):

    raise RuntimeError(

        "Release audit failed:\n"
        +
        json.dumps(
            checks,
            indent=2,
        )

    )


# ==================================================================================================
# 14. SELF-VERIFY GENERATED MANIFEST
# ==================================================================================================

print(
    "\n"
    +
    "=" * 120
)

print(
    "SELF-VERIFY GENERATED RELEASE METADATA"
)

print(
    "=" * 120
)


loaded_manifest = json.loads(

    manifest_path.read_text(
        encoding=
            "utf-8"
    )

)


loaded_sums = {}


for raw_line in (

    sha256sums_path
    .read_text(
        encoding=
            "utf-8"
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


    loaded_sums[
        relative_path
    ] = (
        expected_sha
    )


loaded_records = (
    loaded_manifest[
        "files"
    ]
)


if (
    loaded_manifest[
        "file_count"
    ]
    !=
    len(
        loaded_records
    )
):

    raise RuntimeError(
        "Manifest file_count is inconsistent."
    )


manifest_paths = {

    record[
        "path"
    ]

    for record in (
        loaded_records
    )

}


if (
    set(
        loaded_sums
    )
    !=
    manifest_paths
):

    raise RuntimeError(

        "SHA256SUMS paths differ "
        "from RELEASE_MANIFEST paths."

    )


size_mismatches = []
hash_mismatches = []
missing_paths = []


for record in (
    loaded_records
):

    path = (
        REPO_ROOT
        /
        record[
            "path"
        ]
    )


    if not path.exists():

        missing_paths.append(
            record[
                "path"
            ]
        )

        continue


    actual_size = (
        path
        .stat()
        .st_size
    )


    if (
        actual_size
        !=
        record[
            "size_bytes"
        ]
    ):

        size_mismatches.append(

            {

                "path":
                    record[
                        "path"
                    ],

                "manifest":
                    record[
                        "size_bytes"
                    ],

                "actual":
                    actual_size,

            }

        )


    actual_sha = (
        sha256_file(
            path
        )
    )


    if (
        actual_sha
        !=
        record[
            "sha256"
        ]
    ):

        hash_mismatches.append(

            {

                "path":
                    record[
                        "path"
                    ],

                "manifest":
                    record[
                        "sha256"
                    ],

                "actual":
                    actual_sha,

            }

        )


    if (
        loaded_sums[
            record[
                "path"
            ]
        ]
        !=
        actual_sha
    ):

        hash_mismatches.append(

            {

                "path":
                    record[
                        "path"
                    ],

                "reason":
                    "SHA256SUMS mismatch",

            }

        )


print(
    "Missing files:"
)

print(
    len(
        missing_paths
    )
)


print(
    "Size mismatches:"
)

print(
    len(
        size_mismatches
    )
)


print(
    "Hash mismatches:"
)

print(
    len(
        hash_mismatches
    )
)


if missing_paths:

    print(
        json.dumps(
            missing_paths[
                :20
            ],
            indent=2,
        )
    )


if size_mismatches:

    print(
        json.dumps(
            size_mismatches[
                :20
            ],
            indent=2,
        )
    )


if hash_mismatches:

    print(
        json.dumps(
            hash_mismatches[
                :20
            ],
            indent=2,
        )
    )


if (

    missing_paths

    or

    size_mismatches

    or

    hash_mismatches

):

    raise RuntimeError(
        "Generated release metadata failed self-verification."
    )


print(
    "\n"
    +
    "=" * 120
)

print(
    "ROOT RELEASE ARTIFACT GENERATION: PASS"
)

print(
    "=" * 120
)


print(
    "\nGenerated:"
)

print(
    "  RELEASE_MANIFEST.json"
)

print(
    "  RELEASE_AUDIT.json"
)

print(
    "  SHA256SUMS.txt"
)


print(
    "\nRelease files recorded:"
)

print(
    len(
        records
    )
)
