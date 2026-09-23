#!/usr/bin/env python3
"""Verify local Meta-Llama-3-8B-Instruct files without loading the model."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "configs" / "protocols" / "llama3_model_manifest.json"
MODEL_ENV = "ARCHIGUARD_LLAMA_MODEL_PATH"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-path",
        default=os.environ.get(MODEL_ENV, ""),
        help=f"local model directory; defaults to {MODEL_ENV}",
    )
    args = parser.parse_args()
    if not args.model_path:
        parser.error(f"provide --model-path or set {MODEL_ENV}")

    model_root = Path(args.model_path).expanduser().resolve()
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    failures = []
    for entry in manifest["entries"]:
        path = model_root / entry["relative_path"]
        if not path.is_file():
            failures.append({"path": entry["relative_path"], "reason": "missing"})
            continue
        if path.stat().st_size != entry["size"]:
            failures.append({"path": entry["relative_path"], "reason": "size"})
            continue
        if sha256_file(path) != entry["sha256"]:
            failures.append({"path": entry["relative_path"], "reason": "sha256"})

    if failures:
        raise RuntimeError(json.dumps({"status": "FAIL", "failures": failures}))
    print(
        json.dumps(
            {
                "status": "PASS",
                "model_id": manifest["model_id"],
                "verified_file_n": len(manifest["entries"]),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
