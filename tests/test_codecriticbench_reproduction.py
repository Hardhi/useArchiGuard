from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from archiguard.benchmark import (
    analyze_ground_truth,
    authorize_ground_truth,
    merge_score_shards,
    merge_system_shards,
    prepare_variants,
    run_score_shard,
    run_system_shard,
    selective_top_level_json,
)
from archiguard.benchmark.io import read_jsonl, write_jsonl
from examples.codecriticbench_demo.backends import (
    create_pipeline,
    create_scoring_backend,
)


ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "examples" / "codecriticbench_demo"


class CodeCriticBenchReproductionTests(unittest.TestCase):
    def test_selective_parser_skips_target_values(self):
        row, counts = selective_top_level_json(
            '{"source":"mbpp","private_tests":{"nested":[1,2,3]},'
            '"checklist_scores":[10],"answer":"return 1"}',
            ("source", "answer"),
        )

        self.assertEqual(row, {"source": "mbpp", "answer": "return 1"})
        self.assertEqual(counts, {"source": 1, "answer": 1})

    def test_complete_synthetic_workflow_and_freeze_boundary(self):
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary)
            prepared = prepare_variants(DEMO / "dataset.jsonl", workspace)
            self.assertEqual(prepared["base_row_n"], 2)
            self.assertEqual(prepared["variant_row_n"], 4)
            self.assertTrue(prepared["checks"]["target_fields_not_decoded"])
            self.assertNotIn("checklist_scores", prepared["decoded_fields"])
            self.assertNotIn("private_tests", prepared["decoded_fields"])

            variants = list(
                read_jsonl(
                    workspace
                    / "preparation"
                    / "paired_variant_rows_no_target.jsonl"
                )
            )
            routes = []
            coverage = []
            for row in variants:
                routes.append(
                    {
                        "sample_id": row["sample_id"],
                        "artifact_sha256": row["artifact_sha256"],
                        "mode": "FULL_AGENT",
                        "mock": True,
                        "routes": [
                            {
                                "route_id": "route-1",
                                "path_ref": "artifact:first-line",
                                "path_quote": row["code"].splitlines()[0],
                                "absolute_lines": [1],
                            }
                        ],
                    }
                )
                for item in row["target_items"]:
                    if item["dimension"] == "Correctness Verification":
                        coverage.append(
                            {
                                "row_index": row["row_index"],
                                "variant": row["variant"],
                                "item_index": item["item_index"],
                                "requested_n": 1,
                                "coverage_status": "NONE",
                                "coverage_ratio": 0.0,
                            }
                        )
            routes_path = workspace / "preparation" / "routes.jsonl"
            coverage_path = workspace / "preparation" / "coverage.jsonl"
            write_jsonl(routes_path, routes)
            write_jsonl(coverage_path, coverage)

            with self.assertRaisesRegex(RuntimeError, "mock agent backend"):
                run_system_shard(
                    workspace,
                    routes_path,
                    create_pipeline(),
                    formal=True,
                )

            run_system_shard(workspace, routes_path, create_pipeline())
            system_freeze = merge_system_shards(workspace)
            self.assertEqual(system_freeze["record_n"], 4)
            self.assertEqual(system_freeze["claim_state_counts"]["REFUTED"], 1)

            with self.assertRaisesRegex(RuntimeError, "mock scorer"):
                run_score_shard(
                    workspace,
                    create_scoring_backend(),
                    coverage_path=coverage_path,
                    formal=True,
                )

            run_score_shard(
                workspace,
                create_scoring_backend(),
                coverage_path=coverage_path,
            )
            score_freeze = merge_score_shards(workspace)
            self.assertEqual(score_freeze["record_n"], 12)
            self.assertEqual(score_freeze["item_prediction_n"], 24)
            self.assertEqual(score_freeze["new_model_item_call_n"], 18)
            self.assertEqual(score_freeze["non_cv_mismatch_n"], 0)

            class FailIfCalled:
                mock_backend = True

                def score_labels(self, prompts):
                    raise AssertionError("resume rescored a completed record")

            resumed = run_score_shard(workspace, FailIfCalled(), resume=True)
            self.assertEqual(resumed["record_n"], 12)

            scores = list(
                read_jsonl(
                    workspace
                    / "output"
                    / "four_dimension_three_arm_scores_no_target.jsonl"
                )
            )
            by_key = {
                (row["row_index"], row["variant"], row["arm"]): row
                for row in scores
            }
            vr_standard = by_key[(0, "VR", "FULL_ARCHIGUARD_STANDARD")]
            vr_aware = by_key[(0, "VR", "FULL_ARCHIGUARD_DIMENSION_AWARE")]
            vb_aware = by_key[(0, "VB", "FULL_ARCHIGUARD_DIMENSION_AWARE")]
            self.assertEqual(vr_standard["item_scores"][0]["predicted_score"], 3)
            self.assertEqual(vr_aware["item_scores"][0]["predicted_score"], 3)
            self.assertEqual(vb_aware["item_scores"][0]["predicted_score"], 7)
            self.assertEqual(
                vr_aware["item_scores"][1]["predicted_score"],
                vr_standard["item_scores"][1]["predicted_score"],
            )

            with self.assertRaises(FileNotFoundError):
                analyze_ground_truth(
                    workspace,
                    DEMO / "ground_truth.jsonl",
                    bootstrap_iterations=5,
                )

            authorization = authorize_ground_truth(workspace)
            self.assertEqual(authorization["status"], "AUTHORIZED")
            scores_path = (
                workspace
                / "output"
                / "four_dimension_three_arm_scores_no_target.jsonl"
            )
            frozen_scores = scores_path.read_bytes()
            mutated_scores = list(read_jsonl(scores_path))
            mutated_scores[0]["item_scores"][0]["predicted_score"] = 1
            write_jsonl(scores_path, mutated_scores)
            with self.assertRaisesRegex(RuntimeError, "predictions changed"):
                analyze_ground_truth(
                    workspace,
                    DEMO / "ground_truth.jsonl",
                    bootstrap_iterations=5,
                )
            self.assertFalse(
                (workspace / "state" / "ground_truth_opened.lock").exists()
            )
            scores_path.write_bytes(frozen_scores)
            report = analyze_ground_truth(
                workspace,
                DEMO / "ground_truth.jsonl",
                bootstrap_iterations=10,
            )
            self.assertEqual(report["ground_truth_item_n"], 4)
            self.assertEqual(report["paired_record_n"], 12)
            self.assertTrue((workspace / "state" / "ground_truth_opened.lock").is_file())

            with self.assertRaisesRegex(RuntimeError, "ground truth"):
                prepare_variants(DEMO / "dataset.jsonl", workspace)


if __name__ == "__main__":
    unittest.main()
