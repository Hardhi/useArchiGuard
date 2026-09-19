#!/usr/bin/env python3
"""Generate repository-level release hashes after all files are finalized."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

EXCLUDE_DIRS = {".git", "__pycache__", ".pytest_cache", "*.egg-info"}
EXCLUDE_FILES = {"SHA256SUMS.txt", "RELEASE_MANIFEST.json", "RELEASE_AUDIT.json"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            block = f.read(1024 * 1024)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def should_include(path: Path) -> bool:
    rel = path.relative_to(REPO_ROOT)
    if path.name in EXCLUDE_FILES:
        return False
    if any(part in {".git", "__pycache__", ".pytest_cache"} or part.endswith(".egg-info") for part in rel.parts):
        return False
    return path.is_file()


def main() -> int:
    paths = sorted(
        [p for p in REPO_ROOT.rglob("*") if should_include(p)],
        key=lambda p: p.relative_to(REPO_ROOT).as_posix(),
    )

    records = []
    lines = []
    for path in paths:
        rel = path.relative_to(REPO_ROOT).as_posix()
        sha = sha256_file(path)
        records.append({"path": rel, "size_bytes": path.stat().st_size, "sha256": sha})
        lines.append(f"{sha}  {rel}")

    (REPO_ROOT / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")

    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "file_count": len(records),
        "files": records,
    }
    (REPO_ROOT / "RELEASE_MANIFEST.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )

    checkpoint = REPO_ROOT / "checkpoints" / "wrsg_hgt_v76_seed42.pt"
    stage2 = REPO_ROOT / "artifacts" / "v76" / "stage2" / "audit" / "stage2_summary.json"
    stage2_data = json.loads(stage2.read_text(encoding="utf-8"))

    audit = {
        "status": "PASS" if stage2_data.get("all_passed") is True and checkpoint.exists() else "FAIL",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "checks": {
            "checkpoint_exists": checkpoint.exists(),
            "stage2_summary_exists": stage2.exists(),
            "stage2_all_passed": stage2_data.get("all_passed") is True,
            "checkpoint_sha256": sha256_file(checkpoint) if checkpoint.exists() else None,
        },
    }
    (REPO_ROOT / "RELEASE_AUDIT.json").write_text(
        json.dumps(audit, indent=2, sort_keys=True), encoding="utf-8"
    )

    print("release files:", len(records))
    print("SHA256SUMS.txt        :", REPO_ROOT / "SHA256SUMS.txt")
    print("RELEASE_MANIFEST.json:", REPO_ROOT / "RELEASE_MANIFEST.json")
    print("RELEASE_AUDIT.json   :", REPO_ROOT / "RELEASE_AUDIT.json")
    print("STATUS               :", audit["status"])
    return 0 if audit["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
