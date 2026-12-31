"""Offline only: project historical non-score metadata into a scorer-safe allowlist."""
import argparse
import json
from pathlib import Path

from table3_scorer import need, read_json, sha

INPUT_SHA = "dec8ebeb4da70aee752fb95514b740500869039082f49fe5a568c9c866f334b0"
ARCHIVE_SHA = "296e72bedb9d6e4c7c0fbbcedd7c32c7063911e2639e0c77bde469c05d78a9b0"
METADATA_SCHEMA = "table3-source-difficulty-and-family-only-v1"


def pinned(path, pin):
    data = path.read_bytes()
    need(sha(data) == pin, "input hash mismatch: " + path.name)
    return data


def project(v4_inputs, history):
    cohort = {}
    for line in v4_inputs.splitlines():
        row = read_json(line)
        key = row["source_id"]
        need(key not in cohort, "repeated source identity")
        cohort[key] = row
    expected = {(sid, item["item_index"], item["dimension"])
                for sid, row in cohort.items() for item in row["items"]}
    need(len(cohort) == 3058 and len({r["case_id"] for r in cohort.values()}) == 3058
         and len(expected) == sum(len(r["items"]) for r in cohort.values()) == 5943, "frozen cohort")
    found, projected = set(), {}
    for line in history.splitlines():
        old = read_json(line)
        sid = old["base_sample_id"]
        if old["variant"] != "VR" or sid not in cohort:
            continue
        row = cohort[sid]
        key = sid, old["item_index"], old["dimension"]
        need(key in expected and key not in found and
             old["artifact_sha256"] == row["historical_artifact_sha256"] and
             old["source"] == row["source"] and old["subset"] == row["subset"] and
             old["ground_truth_read"] is False and old["private_tests_read"] is False,
             "historical item or artifact mismatch")
        found.add(key)
        obj = dict(difficulty=old["difficulty"], task_family=old["task_family"],
                   historical_artifact_sha256=old["artifact_sha256"])
        need(obj["task_family"] in ("CODE_GENERATION", "CODE_QA") and
             isinstance(obj["difficulty"], str) and obj["difficulty"], "historical metadata shape")
        cid = row["case_id"]
        need(projected.setdefault(cid, obj) == obj, "inconsistent archival metadata")
    need(found == expected and len(projected) == len(cohort), "incomplete metadata inventory")
    return dict(schema=METADATA_SCHEMA, v4_inputs_sha256=INPUT_SHA, historical_archive_sha256=ARCHIVE_SHA,
                cases=projected, item_count=len(found))


def bind_row(row, metadata):
    item = metadata["cases"][row["case_id"]]
    need(set(item) == {"difficulty", "task_family", "historical_artifact_sha256"} and
         item["historical_artifact_sha256"] == row["historical_artifact_sha256"] and
         item["task_family"] == row["task_family"], "scorer metadata does not match frozen row")
    return {**row, "difficulty": item["difficulty"]}


def load_projection(raw, expected_sha):
    need(sha(raw) == expected_sha, "scorer metadata projection hash drift")
    p = read_json(raw)
    need(set(p) == {"schema", "v4_inputs_sha256", "historical_archive_sha256", "cases", "item_count"}
         and p["schema"] == METADATA_SCHEMA and p["v4_inputs_sha256"] == INPUT_SHA
         and p["historical_archive_sha256"] == ARCHIVE_SHA and p["item_count"] == 5943
         and isinstance(p["cases"], dict) and len(p["cases"]) == 3058, "scorer metadata projection shape")
    need(all(set(v) == {"difficulty", "task_family", "historical_artifact_sha256"}
             for v in p["cases"].values()), "non-metadata field in scorer projection")
    return p


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for opt in ("v4-inputs", "historical-archive", "output"):
        parser.add_argument("--" + opt, required=True, type=Path)
    args = parser.parse_args()
    result = project(pinned(args.v4_inputs, INPUT_SHA), pinned(args.historical_archive, ARCHIVE_SHA))
    out = (json.dumps(result, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False) + "\n").encode("utf-8")
    load_projection(out, sha(out))
    with args.output.open("xb") as stream:
        stream.write(out)
    print(json.dumps(dict(sha256=sha(out), cases=len(result["cases"]), items=result["item_count"],
                          human_targets_read=False, model_calls=0)))


if __name__ == "__main__":
    main()
