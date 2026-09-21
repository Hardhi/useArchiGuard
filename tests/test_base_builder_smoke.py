from archiguard.wrsg.base_builder import build_base_graph


def test_base_builder_smoke():

    pair = {
        "pair_source": "public_smoke",

        "candidate_row": {
            "problem_id": "smoke_1",
            "question": "Return the sum of two integers.",
            "candidate_code": "def solve(a, b):\n    return a + b\n",
            "code": "def solve(a, b):\n    return a + b\n",
            "tests": [
                {
                    "input": "1 2",
                    "expected_output": "3",
                }
            ],
        },

        "reference_row": {
            "problem_id": "smoke_1",
            "question": "Return the sum of two integers.",
            "candidate_code": "def solve(a, b):\n    return a + b\n",
            "code": "def solve(a, b):\n    return a + b\n",
            "tests": [
                {
                    "input": "1 2",
                    "expected_output": "3",
                }
            ],
        },
    }

    g = build_base_graph(pair)

    expected = {
        "spec",
        "candidate_code",
        "reference_code",
        "diff_hunk",
        "semantic_delta",
        "test",
        "evidence",
        "dimension",
    }

    assert set(g["node_features"]) == expected

    dims = {
        "spec": 32,
        "candidate_code": 64,
        "reference_code": 64,
        "diff_hunk": 48,
        "semantic_delta": 48,
        "test": 24,
        "evidence": 24,
        "dimension": 16,
    }

    for name, dim in dims.items():

        x = g["node_features"][name]

        assert x.ndim == 2
        assert x.shape[-1] == dim

    assert len(g["edge_index"]) == 20


if __name__ == "__main__":
    test_base_builder_smoke()
    print("BASE_BUILDER_SMOKE=PASS")
