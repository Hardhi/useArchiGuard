#!/usr/bin/env python3

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path


# ==================================================================================================
# PATHS
# ==================================================================================================

REPO_ROOT = (
    Path(__file__)
    .resolve()
    .parents[1]
)


VERIFY_CHECKPOINT = (
    REPO_ROOT
    /
    "scripts"
    /
    "verify_v76_checkpoint.py"
)


INSPECT_MODEL = (
    REPO_ROOT
    /
    "scripts"
    /
    "inspect_v76_model.py"
)


BUILD_RELEASE = (
    REPO_ROOT
    /
    "scripts"
    /
    "build_release_artifacts.py"
)


RELEASE_MANIFEST = (
    REPO_ROOT
    /
    "RELEASE_MANIFEST.json"
)


RELEASE_AUDIT = (
    REPO_ROOT
    /
    "RELEASE_AUDIT.json"
)


SHA256SUMS = (
    REPO_ROOT
    /
    "SHA256SUMS.txt"
)


CHECKPOINT = (
    REPO_ROOT
    /
    "checkpoints"
    /
    "wrsg_hgt_v76_seed42.pt"
)


STAGE2_SUMMARY = (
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


EXPECTED_CHECKPOINT_SHA256 = (
    "15c0865a34ee48502df7fb5e7f7b26039ef38950a17be8d5d382cf9592ef7459"
)


EXPECTED_VALIDATION_COUNT = 1812

EXPECTED_THRESHOLD = 0.57

EXPECTED_VAL_SCORE = (
    0.8537332684758019
)


# ==================================================================================================
# HELPERS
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


def run_command(
    title: str,
    command: list[str],
) -> None:

    print()
    print(
        "=" * 120
    )

    print(
        title
    )

    print(
        "=" * 120
    )

    print(
        "COMMAND:"
    )

    print(
        " ".join(
            command
        )
    )

    print()


    completed = subprocess.run(

        command,

        cwd=
            REPO_ROOT,

        check=
            False,

    )


    if (
        completed.returncode
        !=
        0
    ):

        raise RuntimeError(

            f"{title} failed with return code "
            f"{completed.returncode}"

        )


# ==================================================================================================
# PREFLIGHT
# ==================================================================================================

def main() -> None:

    print(
        "=" * 120
    )

    print(
        "ARCHIGUARD V76 LOCAL RELEASE CERTIFICATION"
    )

    print(
        "=" * 120
    )


    required = {

        "checkpoint":
            CHECKPOINT,

        "verify_checkpoint":
            VERIFY_CHECKPOINT,

        "inspect_model":
            INSPECT_MODEL,

        "build_release":
            BUILD_RELEASE,

        "stage2_summary":
            STAGE2_SUMMARY,

    }


    print()
    print(
        "PREFLIGHT"
    )

    print(
        "-" * 120
    )


    for name, path in (
        required.items()
    ):

        exists = (
            path.exists()
        )


        print(
            f"{name:30s}",
            exists,
            path,
        )


        if not exists:

            raise RuntimeError(

                f"Required file missing: "
                f"{path}"

            )


    # ==============================================================================================
    # 1. CHECKPOINT VERIFICATION
    # ==============================================================================================

    run_command(

        "1. VERIFY FROZEN V76 CHECKPOINT",

        [

            sys.executable,

            str(
                VERIFY_CHECKPOINT
            ),

        ],

    )


    # ==============================================================================================
    # 2. MODEL INSPECTION
    # ==============================================================================================

    run_command(

        "2. INSPECT V76 MODEL",

        [

            sys.executable,

            str(
                INSPECT_MODEL
            ),

        ],

    )


    # ==============================================================================================
    # 3. BUILD ROOT RELEASE ARTIFACTS
    # ==============================================================================================

    run_command(

        "3. BUILD ROOT RELEASE ARTIFACTS",

        [

            sys.executable,

            str(
                BUILD_RELEASE
            ),

        ],

    )


    # ==============================================================================================
    # 4. RUN COMPLETE LOCAL TEST SUITE
    # ==============================================================================================

    run_command(

        "4. RUN PYTEST",

        [

            sys.executable,

            "-m",

            "pytest",

            "-q",

        ],

    )


    # ==============================================================================================
    # 5. VERIFY GENERATED ROOT RELEASE ARTIFACTS
    # ==============================================================================================

    print()
    print(
        "=" * 120
    )

    print(
        "5. VERIFY GENERATED RELEASE METADATA"
    )

    print(
        "=" * 120
    )


    for path in [

        RELEASE_MANIFEST,
        RELEASE_AUDIT,
        SHA256SUMS,

    ]:

        print(
            path.name,
            ":",
            path.exists(),
        )


        if not path.exists():

            raise RuntimeError(

                f"Generated release artifact missing: "
                f"{path}"

            )


    audit = json.loads(

        RELEASE_AUDIT
        .read_text(
            encoding=
                "utf-8"
        )

    )


    manifest = json.loads(

        RELEASE_MANIFEST
        .read_text(
            encoding=
                "utf-8"
        )

    )


    stage2 = json.loads(

        STAGE2_SUMMARY
        .read_text(
            encoding=
                "utf-8"
        )

    )


    checkpoint_sha = (
        sha256_file(
            CHECKPOINT
        )
    )


    checks = {

        "release_audit_status_pass":
            (
                audit.get(
                    "status"
                )
                ==
                "PASS"
            ),

        "checkpoint_sha_exact":
            (
                checkpoint_sha
                ==
                EXPECTED_CHECKPOINT_SHA256
            ),

        "audit_checkpoint_sha_exact":
            (
                audit.get(
                    "checkpoint_sha256"
                )
                ==
                EXPECTED_CHECKPOINT_SHA256
            ),

        "manifest_checkpoint_sha_exact":
            (
                manifest.get(
                    "exact_v76_checkpoint_sha256"
                )
                ==
                EXPECTED_CHECKPOINT_SHA256
            ),

        "stage2_status_pass":
            (
                stage2.get(
                    "status"
                )
                ==
                "PASS"
            ),

        "stage2_all_passed":
            (
                stage2.get(
                    "all_passed"
                )
                is True
            ),

        "stage2_validation_count":
            (
                stage2.get(
                    "validation",
                    {},
                ).get(
                    "count"
                )
                ==
                EXPECTED_VALIDATION_COUNT
            ),

        "stage2_threshold":
            (
                float(

                    stage2.get(
                        "checkpoint",
                        {},
                    ).get(
                        "threshold"
                    )

                )
                ==
                EXPECTED_THRESHOLD
            ),

        "stage2_val_score":
            (
                float(

                    stage2.get(
                        "checkpoint",
                        {},
                    ).get(
                        "val_score"
                    )

                )
                ==
                EXPECTED_VAL_SCORE
            ),

    }


    print()


    for name, value in (
        checks.items()
    ):

        print(

            f"{name:45s}",

            value,

        )


    if not all(
        checks.values()
    ):

        failed = [

            name

            for name, value in (
                checks.items()
            )

            if not value

        ]


        raise RuntimeError(

            "Local release certification failed: "
            f"{failed}"

        )


    print()
    print(
        "=" * 120
    )

    print(
        "LOCAL RELEASE CERTIFICATION: PASS"
    )

    print(
        "=" * 120
    )

    print()
    print(
        "IMPORTANT:"
    )

    print(
        "This certifies the local Git repository and archived Stage-2 evidence."
    )

    print(
        "The public validate_v76.py CLI still needs one final run against the"
    )

    print(
        "real train/validation .pt files on the experiment server."
    )


if __name__ == "__main__":

    main()