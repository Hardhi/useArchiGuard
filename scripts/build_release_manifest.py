#!/usr/bin/env python3

from __future__ import annotations

import runpy
from pathlib import Path


REPO_ROOT = (
    Path(__file__)
    .resolve()
    .parents[1]
)

CANONICAL_BUILDER = (
    REPO_ROOT
    /
    "scripts"
    /
    "build_release_artifacts.py"
)


def main() -> None:

    if not CANONICAL_BUILDER.exists():

        raise RuntimeError(
            "Canonical release-artifact builder is missing: "
            f"{CANONICAL_BUILDER}"
        )


    print(
        "build_release_manifest.py is a compatibility wrapper."
    )

    print(
        "Delegating to:"
    )

    print(
        CANONICAL_BUILDER
    )


    runpy.run_path(
        str(
            CANONICAL_BUILDER
        ),
        run_name="__main__",
    )


if __name__ == "__main__":

    main()