#!/usr/bin/env python3

from __future__ import annotations

import hashlib
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path


# ==================================================================================================
# PATHS
# ==================================================================================================

REPO_ROOT = (
    Path(__file__)
    .resolve()
    .parents[1]
)


DIST_DIR = (
    REPO_ROOT
    /
    "dist"
)


OUTPUT_ZIP = (
    DIST_DIR
    /
    "archiguard_v76_server_bundle.zip"
)


EXPECTED_CHECKPOINT_SHA256 = (
    "15c0865a34ee48502df7fb5e7f7b26039ef38950a17be8d5d382cf9592ef7459"
)


# ==================================================================================================
# ONLY FILES NEEDED ON THE SERVER
# ==================================================================================================

INCLUDE_PATHS = [

    "README.md",

    "pyproject.toml",

    "configs/hgt_v76.yaml",

    "checkpoints/wrsg_hgt_v76_seed42.pt",

    "checkpoints/wrsg_hgt_v76_seed42.manifest.json",

    "data/README.md",

    "data/manifests/v76_data_inventory.json",

    "src/archiguard",

    "scripts/verify_v76_checkpoint.py",

    "scripts/inspect_v76_model.py",

    "scripts/verify_v76_data.py",

    "scripts/validate_v76.py",

    "scripts/train_v76.py",

]


EXCLUDED_DIR_NAMES = {

    ".git",
    ".pytest_cache",
    "__pycache__",
    ".venv",
    "venv",
    "dist",
    "build",

}


EXCLUDED_SUFFIXES = {

    ".pyc",
    ".pyo",

}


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


def should_include(
    path: Path,
) -> bool:

    relative = (
        path.relative_to(
            REPO_ROOT
        )
    )


    if any(

        part
        in
        EXCLUDED_DIR_NAMES

        for part in (
            relative.parts
        )

    ):

        return False


    if any(

        part.endswith(
            ".egg-info"
        )

        for part in (
            relative.parts
        )

    ):

        return False


    if (
        path.suffix.lower()
        in
        EXCLUDED_SUFFIXES
    ):

        return False


    return path.is_file()


def collect_files() -> list[Path]:

    files: list[Path] = []


    for relative_name in (
        INCLUDE_PATHS
    ):

        path = (
            REPO_ROOT
            /
            relative_name
        )


        if not path.exists():

            raise RuntimeError(

                "Required server-bundle path is missing: "
                f"{path}"

            )


        if path.is_file():

            if should_include(
                path
            ):

                files.append(
                    path
                )


            continue


        for child in (
            path.rglob(
                "*"
            )
        ):

            if should_include(
                child
            ):

                files.append(
                    child
                )


    unique = {

        path.resolve():
            path

        for path in (
            files
        )

    }


    return sorted(

        unique.values(),

        key=lambda path:

            path
            .relative_to(
                REPO_ROOT
            )
            .as_posix(),

    )


# ==================================================================================================
# MAIN
# ==================================================================================================

def main() -> None:

    print(
        "=" * 120
    )

    print(
        "ARCHIGUARD V76 SERVER BUNDLE BUILDER"
    )

    print(
        "=" * 120
    )


    checkpoint = (

        REPO_ROOT
        /
        "checkpoints"
        /
        "wrsg_hgt_v76_seed42.pt"

    )


    actual_checkpoint_sha = (
        sha256_file(
            checkpoint
        )
    )


    print(
        "checkpoint SHA256:"
    )

    print(
        actual_checkpoint_sha
    )


    if (
        actual_checkpoint_sha
        !=
        EXPECTED_CHECKPOINT_SHA256
    ):

        raise RuntimeError(

            "Refusing to build server bundle because "
            "the frozen checkpoint SHA256 is wrong."

        )


    DIST_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )


    if OUTPUT_ZIP.exists():

        OUTPUT_ZIP.unlink()


    files = (
        collect_files()
    )


    records = []


    for path in (
        files
    ):

        relative = (

            path.relative_to(
                REPO_ROOT
            )
            .as_posix()

        )


        records.append(

            {

                "path":
                    relative,

                "size_bytes":
                    path.stat().st_size,

                "sha256":
                    sha256_file(
                        path
                    ),

            }

        )


    bundle_manifest = {

        "bundle":
            "archiguard-v76-server-runtime",

        "generated_at":
            datetime.now(
                timezone.utc
            ).isoformat(),

        "checkpoint_sha256":
            actual_checkpoint_sha,

        "file_count":
            len(
                records
            ),

        "files":
            records,

    }


    with zipfile.ZipFile(

        OUTPUT_ZIP,

        mode=
            "w",

        compression=
            zipfile.ZIP_DEFLATED,

        compresslevel=
            9,

    ) as archive:


        for path in (
            files
        ):

            relative = (

                path.relative_to(
                    REPO_ROOT
                )
                .as_posix()

            )


            archive.write(

                path,

                arcname=
                    relative,

            )


        archive.writestr(

            "SERVER_BUNDLE_MANIFEST.json",

            json.dumps(

                bundle_manifest,

                indent=2,

                ensure_ascii=False,

            )
            +
            "\n",

        )


    print()
    print(
        "files:"
    )

    print(
        len(
            records
        )
    )


    print()
    print(
        "bundle:"
    )

    print(
        OUTPUT_ZIP
    )


    print()
    print(
        "bundle SHA256:"
    )

    print(
        sha256_file(
            OUTPUT_ZIP
        )
    )


    print()
    print(
        "SERVER BUNDLE: PASS"
    )


if __name__ == "__main__":

    main()