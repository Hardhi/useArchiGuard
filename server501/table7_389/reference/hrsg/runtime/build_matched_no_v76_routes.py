"""Build a target-free, weight-matched V76-routing ablation artifact.

This script never reads CodeCriticBench labels. It derives a new route method
from the frozen HRSG candidate regions and must write only to a new directory.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
from collections import Counter
from pathlib import Path


METHOD_NAME = "HRSG-No-V76-Matched-Weights-K5"
TOP_K = 5
FORBIDDEN_KEYS = {
    "gold", "gold_label", "gold_score", "gold_scores", "ground_truth",
    "ground_truth_score", "ground_truth_scores", "label", "labels",
    "target", "target_score", "target_scores", "checklist_scores",
    "private_test", "private_tests",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha256(value) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_jsonl(path: Path):
    rows = []
    with Path(path).open("r", encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError("JSONL rows must be objects at line %d" % line_number)
            rows.append(value)
    return rows


def write_jsonl(path: Path, rows) -> None:
    with Path(path).open("x", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True,
                                    allow_nan=False) + "\n")


def write_json_new(path: Path, value) -> None:
    with Path(path).open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True,
                  indent=2, allow_nan=False)
        stream.write("\n")


def load_router_module(path: Path):
    path = Path(path).resolve()
    spec = importlib.util.spec_from_file_location("matched_no_v76_router", str(path))
    if spec is None or spec.loader is None:
        raise ImportError("Cannot load the frozen routing implementation")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not isinstance(getattr(module, "OBLIGATIONS", None), dict):
        raise ValueError("Frozen routing source has no OBLIGATIONS mapping")
    if not callable(getattr(module, "overlap", None)):
        raise ValueError("Frozen routing source has no overlap function")
    return module


def _check_target_free(value, where="root") -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            key_lower = str(key).lower()
            if key_lower in FORBIDDEN_KEYS:
                raise ValueError("Target-bearing field found at %s.%s" % (where, key))
            if key_lower in {"targets_read", "target_labels_read"} and child is not False:
                raise ValueError("Target-read marker is not explicitly false at %s.%s" % (where, key))
            _check_target_free(child, "%s.%s" % (where, key))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _check_target_free(child, "%s[%d]" % (where, index))


def _identity_map(rows, field, label):
    result = {}
    for row in rows:
        value = row.get(field)
        if not isinstance(value, str) or not value:
            raise ValueError("Missing %s in %s" % (field, label))
        if value in result:
            raise ValueError("Duplicate %s in %s" % (field, label))
        result[value] = row
    return result


def _non_v76_rankings(input_row, route_record, router_module):
    case_id = input_row["case_id"]
    question = input_row.get("question")
    if not isinstance(question, str):
        raise ValueError("Question missing for case %s" % case_id)
    rankings = route_record.get("rankings")
    no_encoder_rankings = route_record.get("no_encoder_rankings")
    if not isinstance(rankings, dict) or not isinstance(no_encoder_rankings, dict):
        raise ValueError("Full ranking maps missing for case %s" % case_id)
    methods = route_record.get("methods") or {}
    if "HRSG-K5" in methods:
        raise ValueError("Reference uses a precomputed HRSG-K5 payload for %s; parity not verified" % case_id)
    base_method = methods.get("HRSG")
    if not isinstance(base_method, dict):
        raise ValueError("HRSG method template missing for case %s" % case_id)
    encoder_supported = route_record.get("encoder_supported")
    if type(encoder_supported) is not bool:
        raise ValueError("encoder_supported must be an explicit boolean for case %s" % case_id)

    output_rankings = {}
    output_routes = {}
    for obligation, config in router_module.OBLIGATIONS.items():
        base = rankings.get(obligation)
        no_encoder = no_encoder_rankings.get(obligation)
        template = base_method.get(obligation)
        if not isinstance(base, dict) or not isinstance(no_encoder, dict):
            raise ValueError("Ranking missing for %s/%s" % (case_id, obligation))
        if not isinstance(template, dict):
            raise ValueError("HRSG route template missing for %s/%s" % (case_id, obligation))
        candidates = base.get("ranked_regions")
        no_encoder_candidates = no_encoder.get("ranked_regions")
        if not isinstance(candidates, list) or not candidates:
            raise ValueError("Empty HRSG candidates for %s/%s" % (case_id, obligation))
        if not isinstance(no_encoder_candidates, list):
            raise ValueError("Malformed no-encoder candidates for %s/%s" % (case_id, obligation))
        base_ids = [str(region.get("region_id")) for region in candidates]
        no_encoder_ids = [str(region.get("region_id")) for region in no_encoder_candidates]
        if (len(base_ids) != len(set(base_ids))
                or len(no_encoder_ids) != len(set(no_encoder_ids))
                or set(base_ids) != set(no_encoder_ids)):
            raise ValueError("HRSG/no-encoder candidate identity mismatch for %s/%s" % (case_id, obligation))

        scored = []
        if not encoder_supported:
            # The frozen HRSG ranking already uses the structural fallback when
            # V76 is unsupported. Preserve it exactly so the ablation changes
            # nothing where the encoder was not in play.
            scored = copy.deepcopy(candidates)
            ranking_record = copy.deepcopy(base)
            ranking_record["route_backend"] = "PRESERVED_ENCODER_UNSUPPORTED_FALLBACK"
        else:
            query = question + " " + str(config.get("query", ""))
            kinds = set(config.get("kinds", set()))
            for original in candidates:
                region = copy.deepcopy(original)
                fragment = region.get("fragment", "")
                if not isinstance(fragment, str):
                    raise ValueError("Region fragment malformed for %s/%s" % (case_id, obligation))
                lexical = float(router_module.overlap(query, fragment))
                prior = 1.0 if region.get("kind") in kinds else 0.25
                try:
                    line_count = float(region.get("line_n", 1))
                except (TypeError, ValueError):
                    raise ValueError("Region line count malformed for %s/%s" % (case_id, obligation))
                if not math.isfinite(line_count) or line_count < 0:
                    raise ValueError("Region line count invalid for %s/%s" % (case_id, obligation))
                span = min(1.0, math.log1p(line_count) / math.log1p(20.0))
                # This is exactly the non-V76 portion of the encoder-supported
                # HRSG score. Only the V76 term is omitted; rank scale and tie
                # breaking are otherwise unchanged.
                score = 0.30 * lexical + 0.10 * prior + 0.05 * span
                region.update({
                    "obligation_id": obligation,
                    "dimension": config.get("dimension"),
                    "route_score": float(score),
                    "route_backend": "TARGET_FREE_NO_V76_MATCHED_WEIGHTS",
                    "route_score_is_program_evidence": False,
                })
                scored.append(region)
            scored.sort(key=lambda region: (-float(region["route_score"]),
                                            str(region.get("region_id"))))
            ranking_record = {
                "obligation_id": obligation,
                "dimension": config.get("dimension"),
                "route_backend": "TARGET_FREE_NO_V76_MATCHED_WEIGHTS",
                "ranked_regions": scored,
                "top_region_ids": [str(region["region_id"]) for region in scored[:TOP_K]],
                "routing_only_not_program_evidence": True,
            }
        ranking_record["ranked_regions"] = scored
        ranking_record["top_region_ids"] = [str(region["region_id"]) for region in scored[:TOP_K]]
        output_rankings[obligation] = ranking_record

        selected = []
        # Match the frozen run_main.select_routes HRSG-K5 payload exactly for
        # a given permutation. The ablated absolute score is only a ranking
        # intermediate; it must never replace downstream 1/rank metadata.
        originals_by_id = {str(region["region_id"]): region for region in candidates}
        for rank, ranked in enumerate(scored[:TOP_K], 1):
            region = copy.deepcopy(originals_by_id[str(ranked["region_id"])])
            required = ("region_id", "start_line", "end_line", "kind", "node_type", "fragment")
            if any(key not in region for key in required):
                raise ValueError("Selected region schema incomplete for %s/%s" % (case_id, obligation))
            fragment_hash = hashlib.sha256(region["fragment"].encode("utf-8")).hexdigest()
            region.update({
                "fragment_sha256": fragment_hash,
                "fragment_hash_verified": True,
                "routing_rank": rank,
                "routing_score": 1 / rank,
            })
            selected.append(region)
        route = copy.deepcopy(template)
        route["route_backend"] = "HRSG-K5"
        route["regions"] = selected
        output_routes[obligation] = route
    return output_rankings, output_routes


def augment_route_rows(input_rows, source_route_rows, router_module):
    _check_target_free(input_rows, "inputs")
    _check_target_free(source_route_rows, "route_rows")
    input_by_id = _identity_map(input_rows, "case_id", "inputs")
    routes_by_id = _identity_map(source_route_rows, "case_id", "source routes")
    if set(input_by_id) != set(routes_by_id):
        raise ValueError("Input and route case-ID cohorts differ")

    output = []
    for source in source_route_rows:
        case_id = source["case_id"]
        augmented = copy.deepcopy(source)
        new_rankings, new_method = _non_v76_rankings(
            input_by_id[case_id], source, router_module)
        augmented.setdefault("methods", {})[METHOD_NAME] = new_method
        augmented["no_v76_matched_weight_rankings"] = new_rankings
        augmented["no_v76_matched_weight_spec"] = {
            "method": METHOD_NAME,
            "top_k": TOP_K,
            "encoder_supported": bool(source.get("encoder_supported")),
            "encoder_term_removed": "0.55 * minmax(v76_combined)",
            "retained_score_terms": "0.30 * lexical + 0.10 * kind_prior + 0.05 * span",
            "target_labels_read": False,
        }
        output.append(augmented)
    return output


def route_displacement(route_rows, split_by_case):
    by_split = {}
    for row in route_rows:
        split = split_by_case[row["case_id"]]
        tally = by_split.setdefault(split, Counter({key: 0 for key in (
            "programs", "programs_order_changed", "programs_membership_changed", "obligations",
            "obligations_top1_changed", "obligations_order_changed", "obligations_membership_changed",
            "selected_regions", "selected_regions_in_common")}))
        tally["programs"] += 1
        order_changed, membership_changed = False, False
        for obligation, ranked in row["no_v76_matched_weight_rankings"].items():
            before = [str(r["region_id"]) for r in row["rankings"][obligation]["ranked_regions"][:TOP_K]]
            after = ranked["top_region_ids"]
            tally["obligations"] += 1
            tally["obligations_top1_changed"] += before[:1] != after[:1]
            tally["obligations_order_changed"] += before != after
            tally["obligations_membership_changed"] += set(before) != set(after)
            tally["selected_regions"] += len(before)
            tally["selected_regions_in_common"] += len(set(before) & set(after))
            order_changed |= before != after
            membership_changed |= set(before) != set(after)
        tally["programs_order_changed"] += order_changed
        tally["programs_membership_changed"] += membership_changed
    return {split: dict(tally) for split, tally in sorted(by_split.items())}


def build_manifest(source_manifest, source_manifest_path, input_path,
                   source_route_path, output_route_path, router_source_path,
                   script_path, route_rows, split_by_case):
    manifest = copy.deepcopy(source_manifest)
    manifest["routes_path"] = str(Path(output_route_path).resolve())
    manifest["routes_sha256"] = sha256_file(output_route_path)
    manifest["route_builder_sha256"] = sha256_file(script_path)
    manifest["source_route_manifest_sha256"] = sha256_file(source_manifest_path)
    manifest["source_routes_sha256"] = sha256_file(source_route_path)
    manifest["matched_weight_ablation"] = {
        "status": "TARGET_FREE_NO_V76_K5_ROUTES_FROZEN",
        "method": METHOD_NAME,
        "top_k": TOP_K,
        "encoder_supported_programs": sum(
            1 for row in route_rows if row.get("encoder_supported") is True),
        "input_sha256": sha256_file(input_path),
        "router_implementation_sha256": sha256_file(router_source_path),
        "route_builder_sha256": sha256_file(script_path),
        "removed_term": "0.55 * minmax(v76_combined)",
        "retained_terms": "0.30 * lexical + 0.10 * kind_prior + 0.05 * span",
        "tie_break": "ascending str(region_id), matching frozen router",
        "controller_route_payload": "HRSG-K5 per-rank normalization; original region metadata held fixed",
        "route_displacement_by_split": route_displacement(route_rows, split_by_case),
        "target_labels_read": False,
        "programs": len(route_rows),
    }
    return manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--source-routes", type=Path, required=True)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--router-source", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    if args.out_dir.exists():
        raise FileExistsError("Output directory exists; choose a new independent directory")
    input_rows = read_jsonl(args.inputs)
    source_rows = read_jsonl(args.source_routes)
    source_manifest = read_json(args.source_manifest)
    router_module = load_router_module(args.router_source)

    if source_manifest.get("status") != "CLEAN_HRSG_ROUTES_FROZEN":
        raise ValueError("Source route manifest is not a frozen clean-HRSG release")
    if source_manifest.get("routes_sha256") != sha256_file(args.source_routes):
        raise ValueError("Source route manifest hash mismatch")
    if source_manifest.get("inputs_sha256") != sha256_file(args.inputs):
        raise ValueError("Frozen input hash mismatch")
    if source_manifest.get("codehacks_included") is not False:
        raise ValueError("Source manifest must explicitly exclude CodeHacks")
    if source_manifest.get("route_programs") != len(input_rows):
        raise ValueError("Input row count does not match frozen route manifest")
    split_counts = Counter(row.get("split") for row in input_rows)
    if dict(sorted(split_counts.items())) != source_manifest.get("input_split_counts"):
        raise ValueError("Input split counts do not match frozen route manifest")
    selected_ids = source_manifest.get("selected_case_ids")
    if not isinstance(selected_ids, list) or len(selected_ids) != len(set(selected_ids)):
        raise ValueError("Frozen route case-ID ledger is invalid")
    if set(selected_ids) != {row.get("case_id") for row in input_rows}:
        raise ValueError("Frozen route case-ID ledger does not match inputs")

    augmented_rows = augment_route_rows(input_rows, source_rows, router_module)
    args.out_dir.mkdir(parents=True, exist_ok=False)
    output_route_path = args.out_dir / "routes_pcr.jsonl"
    write_jsonl(output_route_path, augmented_rows)
    derived_manifest = build_manifest(
        source_manifest, args.source_manifest, args.inputs, args.source_routes, output_route_path,
        args.router_source, Path(__file__).resolve(), augmented_rows,
        {row["case_id"]: row["split"] for row in input_rows})
    write_json_new(args.out_dir / "route_manifest.json", derived_manifest)
    summary = {
        "status": "TARGET_FREE_NO_V76_K5_ROUTES_FROZEN",
        "programs": len(augmented_rows),
        "method": METHOD_NAME,
        "top_k": TOP_K,
        "input_sha256": sha256_file(args.inputs),
        "source_routes_sha256": sha256_file(args.source_routes),
        "routes_sha256": sha256_file(output_route_path),
        "route_manifest_sha256": sha256_file(args.out_dir / "route_manifest.json"),
        "target_labels_read": False,
    }
    write_json_new(args.out_dir / "route_build_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
