from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any, Dict

import torch


PUBLIC = Path(__file__).resolve().parents[1]

HIST_PATH = (
    PUBLIC
    / "historical_reference"
    / "step5a_build_pair_contrast_eval_wrsg_recovered.py"
)

OUT = (
    PUBLIC
    / "audit/base_builder_equivalence_report.json"
)

sys.path.insert(
    0,
    str(PUBLIC / "src"),
)

from archiguard.wrsg import base_builder as public


def import_module(name, path):

    spec = importlib.util.spec_from_file_location(
        name,
        path,
    )

    if spec is None or spec.loader is None:
        raise RuntimeError(path)

    module = importlib.util.module_from_spec(spec)

    spec.loader.exec_module(module)

    return module


historical = import_module(
    "historical_step5a",
    HIST_PATH,
)


def row(
    sample_id,
    code,
    correctness,
    failure_type,
    dataset,
    verdict,
):

    tests = [
        {
            "input": "1\n",
            "expected_output": "1\n",
        },
        {
            "input": "2\n",
            "expected_output": "2\n",
        },
    ]

    return {
        "sample_id": sample_id,
        "id": sample_id,
        "problem_id": "public-cert-problem",
        "split": "train",

        "dataset": dataset,
        "source_dataset": dataset,

        "question":
            "Read an integer and print the same integer.",

        "problem_text":
            "Read an integer and print the same integer.",

        "spec":
            "Read an integer and print the same integer.",

        "code": code,
        "candidate_code": code,

        "language": "python",

        "tests": tests,
        "public_tests": tests,

        "correctness_band": correctness,
        "robustness_band": correctness,

        "failure_type": failure_type,
        "verdict": verdict,
    }


def make_pair(
    pair_source,
    cand_code,
    ref_code,
    cand_dataset,
    ref_dataset,
):

    cand = row(
        "candidate",
        cand_code,
        "low",
        "wrong_answer",
        cand_dataset,
        "WRONG_ANSWER",
    )

    ref = row(
        "reference",
        ref_code,
        "high",
        "",
        ref_dataset,
        "ACCEPTED",
    )

    return {
        "pair_id":
            f"cert::{pair_source}",

        "pair_graph_id":
            f"cert_graph::{pair_source}",
            
        "problem_id":
            "public-cert-problem",

        "pair_source":
            pair_source,

        "split":
            "train",

        "candidate_row":
            cand,

        "reference_row":
            ref,
    }


TEST_CASES = [
    make_pair(
        "apps_mutant_vs_reference",
        "x=int(input())\nprint(x+1)\n",
        "x=int(input())\nprint(x)\n",
        "apps_mutant",
        "apps",
    ),

    make_pair(
        "fixeval_buggy_fixed",
        "x=int(input())\nprint(x-1)\n",
        "x=int(input())\nprint(x)\n",
        "fixeval",
        "fixeval",
    ),

    make_pair(
        "code_contests_incorrect_correct",
        "x=int(input())\nprint(0)\n",
        "x=int(input())\nprint(x)\n",
        "code_contests",
        "code_contests",
    ),
]


# Add a no-test case to exercise the zero-row test node path.
no_test = make_pair(
    "apps_mutant_vs_reference",
    "print('wrong')\n",
    "print('right')\n",
    "apps_mutant",
    "apps",
)

no_test["candidate_row"]["tests"] = []
no_test["candidate_row"]["public_tests"] = []
no_test["reference_row"]["tests"] = []
no_test["reference_row"]["public_tests"] = []

TEST_CASES.append(no_test)


def graph_from_historical_result(result):

    if (
        isinstance(result, dict)
        and
        "node_features" in result
        and
        "edge_index" in result
    ):
        return result

    if isinstance(result, (tuple, list)):

        for item in result:

            if (
                isinstance(item, dict)
                and
                "node_features" in item
                and
                "edge_index" in item
            ):
                return item

    raise RuntimeError(
        "Could not identify graph returned by "
        "historical build_pair_graph()."
    )


def compare_tensor_dict(a, b):

    if set(a) != set(b):

        return False, {
            "historical_only":
                sorted(map(str, set(a) - set(b))),

            "public_only":
                sorted(map(str, set(b) - set(a))),
        }

    for k in a:

        x = a[k]
        y = b[k]

        if tuple(x.shape) != tuple(y.shape):

            return False, {
                "key": str(k),
                "reason": "shape",
                "historical": list(x.shape),
                "public": list(y.shape),
            }

        if x.dtype != y.dtype:

            return False, {
                "key": str(k),
                "reason": "dtype",
                "historical": str(x.dtype),
                "public": str(y.dtype),
            }

        if not torch.equal(x, y):

            diff = (
                x.float()
                .sub(y.float())
                .abs()
            )

            return False, {
                "key": str(k),
                "reason": "value",
                "max_abs_diff":
                    float(diff.max().item())
                    if diff.numel()
                    else 0.0,
            }

    return True, {}


rows = []

for i, pair in enumerate(TEST_CASES):

    hist_result = historical.build_pair_graph(
        pair,
        i,
    )

    hist_graph = graph_from_historical_result(
        hist_result
    )

    pub_graph = public.build_base_graph(
        pair
    )

    node_ok, node_detail = (
        compare_tensor_dict(
            hist_graph["node_features"],
            pub_graph["node_features"],
        )
    )

    edge_ok, edge_detail = (
        compare_tensor_dict(
            hist_graph["edge_index"],
            pub_graph["edge_index"],
        )
    )

    passed = (
        node_ok
        and
        edge_ok
    )

    record = {
        "case_index": i,
        "pair_source":
            pair["pair_source"],

        "node_equivalent":
            node_ok,

        "edge_equivalent":
            edge_ok,

        "node_detail":
            node_detail,

        "edge_detail":
            edge_detail,

        "passed":
            passed,
    }

    rows.append(record)

    print()
    print("=" * 100)
    print("CASE:", i)
    print(
        "pair_source:",
        pair["pair_source"],
    )
    print(
        "node equivalent:",
        node_ok,
    )
    print(
        "edge equivalent:",
        edge_ok,
    )
    print(
        "PASS:",
        passed,
    )


all_passed = all(
    x["passed"]
    for x in rows
)

report = {
    "version":
        "archiguard_public_base_builder_equivalence_v1",

    "historical_source":
        HIST_PATH.relative_to(PUBLIC).as_posix(),

    "public_builder":
        (
            PUBLIC
            / "src/archiguard/wrsg/base_builder.py"
        ).relative_to(PUBLIC).as_posix(),

    "case_n":
        len(rows),

    "cases":
        rows,

    "all_passed":
        all_passed,

    "status":
        "PASS"
        if all_passed
        else "FAIL",
}

report_text = (
    json.dumps(
        report,
        indent=2,
        ensure_ascii=False,
    )
    + "\n"
)

with OUT.open(
    "w",
    encoding="utf-8",
    newline="\n",
) as stream:
    stream.write(report_text)

print()
print("=" * 100)
print("FINAL")
print("=" * 100)
print("cases:", len(rows))
print("all passed:", all_passed)
print("STATUS:", report["status"])
print("REPORT:", OUT)

if not all_passed:
    raise RuntimeError(
        "Base builder equivalence failed."
    )
