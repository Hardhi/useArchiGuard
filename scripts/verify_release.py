from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple


# ==================================================================================================
# PATHS
# ==================================================================================================

REPO_ROOT = Path(__file__).resolve().parents[1]

SHA256SUMS_PATH = REPO_ROOT / "SHA256SUMS.txt"
MANIFEST_PATH = REPO_ROOT / "RELEASE_MANIFEST.json"
AUDIT_PATH = REPO_ROOT / "RELEASE_AUDIT.json"

CHECKPOINT_PATH = (
    REPO_ROOT
    /
    "checkpoints"
    /
    "wrsg_hgt_v76_seed42.pt"
)

STAGE1_ROOT = (
    REPO_ROOT
    /
    "artifacts"
    /
    "v76"
    /
    "stage1"
)

STAGE2_ROOT = (
    REPO_ROOT
    /
    "artifacts"
    /
    "v76"
    /
    "stage2"
)

STAGE2_SUMMARY = (
    STAGE2_ROOT
    /
    "audit"
    /
    "stage2_summary.json"
)


# ==================================================================================================
# EXPECTED FROZEN VALUES
# ==================================================================================================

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

def sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()

    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)

            if not chunk:
                break

            hasher.update(chunk)

    return hasher.hexdigest()


def write_json_lf(
    path: Path,
    obj,
) -> None:
    text = (
        json.dumps(
            obj,
            indent=2,
            ensure_ascii=False,
            sort_keys=False,
            default=str,
        )
        +
        "\n"
    )

    with path.open(
        "w",
        encoding="utf-8",
        newline="\n",
    ) as f:
        f.write(text)


def parse_sha256s(
    path: Path,
) -> List[Tuple[str, str]]:
    records: List[Tuple[str, str]] = []

    with path.open(
        "r",
        encoding="utf-8",
    ) as f:
        for raw_line in f:
            line = raw_line.rstrip(
                "\r\n"
            )

            if not line:
                continue

            if "  " not in line:
                raise RuntimeError(
                    f"Invalid SHA256SUMS line: {line}"
                )

            digest, relative_path = line.split(
                "  ",
                1,
            )

            records.append(
                (
                    digest.strip(),
                    relative_path.strip(),
                )
            )

    return records


def numeric_close(
    a,
    b,
    *,
    atol=1e-12,
    rtol=1e-10,
) -> bool:
    import math

    return math.isclose(
        float(a),
        float(b),
        abs_tol=atol,
        rel_tol=rtol,
    )


# ==================================================================================================
# MAIN
# ==================================================================================================

def main() -> None:
    print("=" * 120)
    print("ARCHIGUARD RELEASE VERIFICATION")
    print("=" * 120)

    checks: Dict[str, bool] = {}

    # ----------------------------------------------------------------------------------------------
    # Required files.
    # ----------------------------------------------------------------------------------------------

    required_paths = {
        "sha256s_exists":
            SHA256SUMS_PATH,

        "manifest_exists":
            MANIFEST_PATH,

        "checkpoint_exists":
            CHECKPOINT_PATH,

        "stage1_exists":
            STAGE1_ROOT,

        "stage2_exists":
            STAGE2_ROOT,

        "stage2_summary_exists":
            STAGE2_SUMMARY,

        "pyproject_exists":
            REPO_ROOT / "pyproject.toml",

        "verify_checkpoint_script_exists":
            REPO_ROOT
            / "scripts"
            / "verify_v76_checkpoint.py",

        "build_manifest_script_exists":
            REPO_ROOT
            / "scripts"
            / "build_release_manifest.py",
    }

    print()
    print("REQUIRED PATHS")
    print("-" * 120)

    for name, path in required_paths.items():
        exists = path.exists()

        checks[name] = exists

        print(
            f"{name:45s} "
            f"{str(exists):5s} "
            f"{path}"
        )

    if not all(
        checks[
            name
        ]
        for name in required_paths
    ):
        raise RuntimeError(
            "Required release path is missing."
        )

    # ----------------------------------------------------------------------------------------------
    # Frozen checkpoint.
    # ----------------------------------------------------------------------------------------------

    print()
    print("CHECKPOINT IDENTITY")
    print("-" * 120)

    checkpoint_sha = sha256_file(
        CHECKPOINT_PATH
    )

    print(
        "expected:",
        EXPECTED_CHECKPOINT_SHA256,
    )

    print(
        "actual  :",
        checkpoint_sha,
    )

    checks[
        "checkpoint_sha256_exact"
    ] = (
        checkpoint_sha
        ==
        EXPECTED_CHECKPOINT_SHA256
    )

    if not checks[
        "checkpoint_sha256_exact"
    ]:
        raise RuntimeError(
            "Frozen V76 checkpoint SHA mismatch."
        )

    # ----------------------------------------------------------------------------------------------
    # Stage 2 certification.
    # ----------------------------------------------------------------------------------------------

    print()
    print("STAGE 2 CERTIFICATION")
    print("-" * 120)

    stage2 = json.loads(
        STAGE2_SUMMARY.read_text(
            encoding="utf-8"
        )
    )

    stage2_status = stage2.get(
        "status"
    )

    stage2_all_passed = stage2.get(
        "all_passed"
    )

    validation = stage2.get(
        "validation",
        {},
    )

    validation_count = validation.get(
        "count"
    )

    checkpoint_section = stage2.get(
        "checkpoint",
        {},
    )

    stage2_threshold = checkpoint_section.get(
        "threshold"
    )

    stage2_val_score = checkpoint_section.get(
        "val_score"
    )

    print(
        "status:",
        stage2_status,
    )

    print(
        "all_passed:",
        stage2_all_passed,
    )

    print(
        "validation count:",
        validation_count,
    )

    print(
        "threshold:",
        stage2_threshold,
    )

    print(
        "val_score:",
        stage2_val_score,
    )

    checks[
        "stage2_status_pass"
    ] = (
        stage2_status
        ==
        "PASS"
    )

    checks[
        "stage2_all_passed"
    ] = (
        stage2_all_passed
        is True
    )

    checks[
        "stage2_validation_count_exact"
    ] = (
        int(
            validation_count
        )
        ==
        EXPECTED_VALIDATION_COUNT
    )

    checks[
        "stage2_threshold_exact"
    ] = numeric_close(
        stage2_threshold,
        EXPECTED_THRESHOLD,
        atol=1e-12,
        rtol=0.0,
    )

    checks[
        "stage2_val_score_exact"
    ] = numeric_close(
        stage2_val_score,
        EXPECTED_VAL_SCORE,
        atol=1e-12,
        rtol=1e-10,
    )

    # ----------------------------------------------------------------------------------------------
    # Verify every file in root SHA256SUMS.txt.
    # ----------------------------------------------------------------------------------------------

    print()
    print("SHA256SUMS VERIFICATION")
    print("-" * 120)

    sha_records = parse_sha256s(
        SHA256SUMS_PATH
    )

    print(
        "manifested files:",
        len(
            sha_records
        ),
    )

    missing_files: List[str] = []
    hash_mismatches: List[dict] = []

    for expected_sha, relative_path in sha_records:
        path = (
            REPO_ROOT
            /
            Path(
                relative_path
            )
        )

        if not path.exists():
            missing_files.append(
                relative_path
            )
            continue

        actual_sha = sha256_file(
            path
        )

        if actual_sha != expected_sha:
            hash_mismatches.append(
                {
                    "path":
                        relative_path,

                    "expected":
                        expected_sha,

                    "actual":
                        actual_sha,
                }
            )

    checks[
        "sha256sum_missing_files_zero"
    ] = (
        len(
            missing_files
        )
        ==
        0
    )

    checks[
        "sha256sum_hash_mismatches_zero"
    ] = (
        len(
            hash_mismatches
        )
        ==
        0
    )

    print(
        "missing files:",
        len(
            missing_files
        ),
    )

    print(
        "hash mismatches:",
        len(
            hash_mismatches
        ),
    )

    if missing_files:
        print()
        print("MISSING FILES:")

        for path in missing_files[:20]:
            print(
                "  ",
                path,
            )

    if hash_mismatches:
        print()
        print("HASH MISMATCHES:")

        for item in hash_mismatches[:20]:
            print(
                json.dumps(
                    item,
                    indent=2,
                )
            )

    # ----------------------------------------------------------------------------------------------
    # RELEASE_MANIFEST consistency.
    # ----------------------------------------------------------------------------------------------

    print()
    print("RELEASE_MANIFEST CONSISTENCY")
    print("-" * 120)

    manifest = json.loads(
        MANIFEST_PATH.read_text(
            encoding="utf-8"
        )
    )

    manifest_entries = manifest.get(
        "files",
        [],
    )

    manifest_paths = {
        str(
            item[
                "path"
            ]
        ):
        str(
            item[
                "sha256"
            ]
        )
        for item in manifest_entries
    }

    sha_paths = {
        path:
        digest
        for digest, path in sha_records
    }

    checks[
        "manifest_file_count_exact"
    ] = (
        manifest.get(
            "file_count"
        )
        ==
        len(
            manifest_entries
        )
    )

    checks[
        "manifest_paths_match_sha256s"
    ] = (
        set(
            manifest_paths.keys()
        )
        ==
        set(
            sha_paths.keys()
        )
    )

    manifest_hash_mismatch = []

    for relative_path in (
        set(
            manifest_paths.keys()
        )
        &
        set(
            sha_paths.keys()
        )
    ):
        if (
            manifest_paths[
                relative_path
            ]
            !=
            sha_paths[
                relative_path
            ]
        ):
            manifest_hash_mismatch.append(
                relative_path
            )

    checks[
        "manifest_hashes_match_sha256s"
    ] = (
        len(
            manifest_hash_mismatch
        )
        ==
        0
    )

    print(
        "manifest file_count:",
        manifest.get(
            "file_count"
        ),
    )

    print(
        "manifest entries:",
        len(
            manifest_entries
        ),
    )

    print(
        "manifest/SHA path sets equal:",
        checks[
            "manifest_paths_match_sha256s"
        ],
    )

    print(
        "manifest/SHA hash mismatches:",
        len(
            manifest_hash_mismatch
        ),
    )

    # ----------------------------------------------------------------------------------------------
    # Final decision.
    # ----------------------------------------------------------------------------------------------

    print()
    print("FINAL CHECKS")
    print("-" * 120)

    for key, value in checks.items():
        print(
            f"{key:55s}",
            value,
        )

    passed = all(
        checks.values()
    )

    audit = {
        "status":
            (
                "PASS"
                if passed
                else
                "FAIL"
            ),

        "generated_at_utc":
            datetime.now(
                timezone.utc
            ).isoformat(),

        "checks":
            checks,

        "checkpoint_sha256":
            checkpoint_sha,

        "checkpoint": {
            "path":
                CHECKPOINT_PATH
                .relative_to(
                    REPO_ROOT
                )
                .as_posix(),

            "sha256":
                checkpoint_sha,
        },

        "stage2": {
            "status":
                stage2_status,

            "all_passed":
                stage2_all_passed,

            "validation_count":
                validation_count,

            "threshold":
                stage2_threshold,

            "val_score":
                stage2_val_score,
        },

        "sha256s": {
            "file_count":
                len(
                    sha_records
                ),

            "missing_files":
                missing_files,

            "hash_mismatches":
                hash_mismatches,
        },

        "manifest": {
            "file_count":
                len(
                    manifest_entries
                ),

            "hash_mismatches":
                manifest_hash_mismatch,
        },
    }

    write_json_lf(
        AUDIT_PATH,
        audit,
    )

    print()
    print("RELEASE_AUDIT:")
    print(AUDIT_PATH)

    print()
    print("=" * 120)

    if passed:
        print(
            "ARCHIGUARD RELEASE VERIFICATION: PASS"
        )

    else:
        print(
            "ARCHIGUARD RELEASE VERIFICATION: FAIL"
        )

    print("=" * 120)

    if not passed:
        sys.exit(1)


if __name__ == "__main__":
    main()