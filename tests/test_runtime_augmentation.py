
import torch

from archiguard.wrsg.preprocessing import align_node_tensor
from archiguard.wrsg.runtime import (
    apply_runtime_patch,
    build_runtime_patch,
    runtime_feature_vector,
)


def test_python_success():
    patch = build_runtime_patch(
        candidate_code="print(input())",
        language="python",
        tests=[
            {
                "input": "hello\n",
                "output": "hello\n",
            }
        ],
    )

    assert patch["compile_status"] == "ok"
    assert patch["runtime_error"] == 0
    assert patch["output_mismatch"] == 0
    assert patch["candidate_pass_rate"] == 1.0


def test_python_output_mismatch():
    patch = build_runtime_patch(
        candidate_code="print(input())",
        language="python",
        tests=[
            {
                "input": "hello\n",
                "output": "wrong\n",
            }
        ],
    )

    assert patch["compile_status"] == "ok"
    assert patch["output_mismatch"] == 1
    assert patch["candidate_pass_rate"] == 0.0


def test_cpp_success():
    code = r"""
#include <iostream>
using namespace std;

int main() {
    int a, b, c;
    if (!(cin >> a >> b >> c)) return 1;
    cout << (a + b + c) << "\n";
    return 0;
}
"""

    patch = build_runtime_patch(
        candidate_code=code,
        language="cpp",
        tests=[
            {
                "input": "1 2 3\n",
                "output": "6\n",
            }
        ],
    )

    assert patch["compile_status"] == "ok"
    assert patch["runtime_error"] == 0
    assert patch["output_mismatch"] == 0
    assert patch["candidate_pass_rate"] == 1.0


def test_java_success():
    code = r"""
import java.util.Scanner;

public class Main {
    public static void main(String[] args) {
        Scanner scanner = new Scanner(System.in);
        int a = scanner.nextInt();
        int b = scanner.nextInt();
        int c = scanner.nextInt();
        System.out.println(a + b + c);
    }
}
"""

    patch = build_runtime_patch(
        candidate_code=code,
        language="java",
        tests=[
            {
                "input": "1 2 3\n",
                "output": "6\n",
            }
        ],
    )

    assert patch["compile_status"] == "ok"
    assert patch["runtime_error"] == 0
    assert patch["output_mismatch"] == 0
    assert patch["candidate_pass_rate"] == 1.0


def test_python2_is_unsupported():
    patch = build_runtime_patch(
        candidate_code="print raw_input()\n",
        language="python",
        tests=[
            {
                "input": "hello\n",
                "output": "hello\n",
            }
        ],
    )

    assert patch["present"] == 0
    assert patch["compile_status"] == "python2_unsupported"


def test_runtime_dimensions():
    patch = {
        "present": 1,
        "evidence_weight": 0.25,
        "evidence_class": "trusted_weak_public_pass",
        "compile_ok": 1,
        "compile_error": 0,
        "runtime_error": 0,
        "timeout": 0,
        "output_mismatch": 0,
        "candidate_pass_rate": 1.0,
        "num_tests_run": 1,
        "num_tests_available": 1,
        "backend": "python",
        "compile_status": "ok",
        "differential_fail": 0,
    }

    runtime = runtime_feature_vector(patch)
    aligned = align_node_tensor(runtime, 25)

    assert tuple(runtime.shape) == (1, 20)
    assert tuple(aligned.shape) == (1, 25)


def test_runtime_edges():
    graph = {
        "node_features": {
            "candidate_code": torch.zeros((1, 64)),
            "test": torch.zeros((2, 24)),
        },
        "edge_index": {},
        "metadata": {},
    }

    patch = {
        "present": 1,
        "source": "test",
        "version": 4.4,
        "backend": "python",
        "evidence_class": "trusted_weak_public_pass",
        "evidence_weight": 0.25,
        "compile_status": "ok",
        "compile_ok": 1,
        "compile_error": 0,
        "runtime_error": 0,
        "timeout": 0,
        "output_mismatch": 0,
        "candidate_pass_rate": 1.0,
        "num_tests_run": 1,
        "num_tests_available": 1,
        "num_tests_pass": 1,
        "num_tests_fail": 0,
        "first_failed_test_type": "",
        "first_failed_test_idx": -1,
        "public_pass_is_weak_only": True,
        "reference_code_available": 0,
        "differential_fail": 0,
        "case_result_hash": "test",
    }

    result = apply_runtime_patch(graph, patch)

    required_edges = {
        ("runtime_patch", "observes", "candidate_code"),
        ("candidate_code", "has_runtime", "runtime_patch"),
        ("runtime_patch", "runs_on", "test"),
        ("test", "has_runtime_result", "runtime_patch"),
    }

    assert required_edges.issubset(set(result["edge_index"]))


def test_runtime_is_deterministic():
    kwargs = {
        "candidate_code": "print(input())",
        "language": "python",
        "tests": [
            {
                "input": "hello\n",
                "output": "hello\n",
            }
        ],
    }

    first = build_runtime_patch(**kwargs)
    second = build_runtime_patch(**kwargs)

    assert first == second
