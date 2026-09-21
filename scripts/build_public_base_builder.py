from __future__ import annotations

import ast
import hashlib
from pathlib import Path
from typing import Dict, List, Set


PUBLIC = (
    Path(__file__)
    .resolve()
    .parents[1]
)

HISTORICAL = (
    PUBLIC
    / "historical_reference"
    / "step5a_build_pair_contrast_eval_wrsg_recovered.py"
)

OUT = (
    PUBLIC
    / "src"
    / "archiguard"
    / "wrsg"
    / "base_builder.py"
)


EXPECTED_HISTORICAL_SHA256 = (
    "47de0d0ae5c4e12e060d66e0082a90c"
    "386db8cf921d2588fa55ccc0208f6369c"
)


# These are the historical Step-5A functions needed to construct
# model-bearing base WRSG tensors.
ROOT_NAMES = {
    "spec_features",
    "code_features",
    "diff_features",
    "semantic_delta_features",
    "test_features",
    "evidence_features",
    "dimension_features",
    "canonical_code_for_diff",
    "safe_tests",
    "edge_index",

    # Required constants used directly by the public wrapper.
    "MAX_TEST_NODES",
    "TEST_FEAT_DIM",

}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(block)

    return h.hexdigest()


def assignment_names(node: ast.AST) -> Set[str]:

    names: Set[str] = set()

    def visit_target(x: ast.AST) -> None:

        if isinstance(x, ast.Name):
            names.add(x.id)

        elif isinstance(
            x,
            (ast.Tuple, ast.List),
        ):
            for item in x.elts:
                visit_target(item)

    if isinstance(node, ast.Assign):

        for target in node.targets:
            visit_target(target)

    elif isinstance(node, ast.AnnAssign):
        visit_target(node.target)

    return names


def defined_names(
    node: ast.AST,
) -> Set[str]:

    if isinstance(
        node,
        (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef),
    ):
        return {node.name}

    if isinstance(
        node,
        (ast.Assign, ast.AnnAssign),
    ):
        return assignment_names(node)

    if isinstance(node, ast.Import):

        result = set()

        for alias in node.names:
            result.add(
                alias.asname
                or
                alias.name.split(".")[0]
            )

        return result

    if isinstance(node, ast.ImportFrom):

        result = set()

        for alias in node.names:

            if alias.name == "*":
                continue

            result.add(
                alias.asname
                or
                alias.name
            )

        return result

    return set()


def loaded_names(
    node: ast.AST,
) -> Set[str]:

    result = set()

    for sub in ast.walk(node):

        if (
            isinstance(sub, ast.Name)
            and
            isinstance(sub.ctx, ast.Load)
        ):
            result.add(sub.id)

    return result


if not HISTORICAL.exists():
    raise RuntimeError(
        f"Missing historical Step-5A source: {HISTORICAL}"
    )


actual_sha = sha256_file(HISTORICAL)

print("HISTORICAL:", HISTORICAL)
print("SHA256    :", actual_sha)


if actual_sha != EXPECTED_HISTORICAL_SHA256:
    raise RuntimeError(
        "Historical Step-5A source hash changed.\n"
        f"expected={EXPECTED_HISTORICAL_SHA256}\n"
        f"actual  ={actual_sha}"
    )


source = HISTORICAL.read_text(
    encoding="utf-8"
)

tree = ast.parse(
    source,
    filename=str(HISTORICAL),
)


# Map every top-level defined symbol to the AST node that defines it.
symbol_to_node: Dict[str, ast.AST] = {}

body_index: Dict[int, int] = {}

for i, node in enumerate(tree.body):

    body_index[id(node)] = i

    for name in defined_names(node):
        symbol_to_node[name] = node


missing_roots = sorted(
    x
    for x in ROOT_NAMES
    if x not in symbol_to_node
)

if missing_roots:
    raise RuntimeError(
        "Historical source is missing required symbols: "
        + ", ".join(missing_roots)
    )


# Recursively recover the exact dependency closure.
wanted_names = set(ROOT_NAMES)

selected_nodes: Dict[int, ast.AST] = {}

changed = True

while changed:

    changed = False

    for name in list(wanted_names):

        node = symbol_to_node.get(name)

        if node is None:
            continue

        idx = body_index[id(node)]

        if idx not in selected_nodes:

            selected_nodes[idx] = node
            changed = True

        for dep in loaded_names(node):

            if (
                dep in symbol_to_node
                and
                dep not in wanted_names
            ):
                wanted_names.add(dep)
                changed = True


ordered_nodes = [
    selected_nodes[i]
    for i in sorted(selected_nodes)
]


segments: List[str] = []

for node in ordered_nodes:

    # We provide our own future import.
    if (
        isinstance(node, ast.ImportFrom)
        and
        node.module == "__future__"
    ):
        continue

    segment = ast.get_source_segment(
        source,
        node,
    )

    if not segment:
        raise RuntimeError(
            f"Unable to recover source for AST node at "
            f"line {getattr(node, 'lineno', '?')}"
        )

    segments.append(segment.rstrip())


header = '''\
from __future__ import annotations

import torch

"""
Public base WRSG construction compatible with the historical ArchiGuard
Step-5A Pair-Contrast Eval-WRSG builder.

The feature functions below are extracted from the hash-certified historical
implementation. The public build_base_graph() API returns model-bearing base
graph tensors only. Training targets, correctness labels, failure annotations,
and dataset reporting metadata are intentionally excluded from this API.
"""
'''


wrapper = r'''

# ======================================================================================
# Public model-bearing base graph API
# ======================================================================================

BASE_NODE_TYPES = (
    "spec",
    "candidate_code",
    "reference_code",
    "diff_hunk",
    "semantic_delta",
    "test",
    "evidence",
    "dimension",
)


BASE_FORWARD_EDGE_TYPES = (
    ("spec", "specifies", "candidate_code"),
    ("candidate_code", "implements", "spec"),
    ("spec", "specifies_reference", "reference_code"),
    ("reference_code", "reference_for", "spec"),

    ("candidate_code", "contrasts_with", "reference_code"),
    ("reference_code", "contrasts_with", "candidate_code"),

    ("candidate_code", "has_diff", "diff_hunk"),
    ("reference_code", "has_diff", "diff_hunk"),
    ("diff_hunk", "induces", "semantic_delta"),
    ("semantic_delta", "summarizes", "diff_hunk"),

    ("spec", "has_test", "test"),
    ("test", "tests_candidate", "candidate_code"),
    ("test", "tests_reference", "reference_code"),
    ("candidate_code", "tested_by", "test"),

    ("candidate_code", "has_evidence", "evidence"),
    ("reference_code", "has_evidence", "evidence"),
    ("diff_hunk", "has_evidence", "evidence"),
    ("semantic_delta", "evidence_for", "dimension"),
    ("evidence", "evidence_for", "dimension"),
    ("dimension", "constrains", "candidate_code"),
)


def build_base_graph(pair):
    """
    Construct the eight-node-type Step-5A base WRSG.

    Required pair fields:
        candidate_row
        reference_row
        pair_source

    candidate_row/reference_row follow the recovered Step-2/Step-5A row
    contract. No training target is inserted into the returned graph.
    """

    if not isinstance(pair, dict):
        raise TypeError("pair must be a dict")

    if "candidate_row" not in pair:
        raise KeyError("pair['candidate_row'] is required")

    if "reference_row" not in pair:
        raise KeyError("pair['reference_row'] is required")

    cand = pair["candidate_row"]
    ref = pair["reference_row"]

    if not isinstance(cand, dict):
        raise TypeError("candidate_row must be a dict")

    if not isinstance(ref, dict):
        raise TypeError("reference_row must be a dict")

    ccode = canonical_code_for_diff(cand)
    rcode = canonical_code_for_diff(ref)

    tests = (
        safe_tests(cand)
        or
        safe_tests(ref)
    )

    spec_x = torch.tensor(
        [spec_features(pair)],
        dtype=torch.float32,
    )

    cand_x = torch.tensor(
        [code_features(cand)],
        dtype=torch.float32,
    )

    ref_x = torch.tensor(
        [code_features(ref)],
        dtype=torch.float32,
    )

    diff_x = torch.tensor(
        [diff_features(ccode, rcode)],
        dtype=torch.float32,
    )

    sem_x = torch.tensor(
        [semantic_delta_features(ccode, rcode)],
        dtype=torch.float32,
    )

    if tests:

        test_x = torch.tensor(
            [
                test_features(t, i)
                for i, t
                in enumerate(
                    tests[:MAX_TEST_NODES]
                )
            ],
            dtype=torch.float32,
        )

    else:

        test_x = torch.empty(
            (0, TEST_FEAT_DIM),
            dtype=torch.float32,
        )

    evidence_x = torch.tensor(
        [evidence_features(pair)],
        dtype=torch.float32,
    )

    dimension_names = [
        "Correctness Verification",
        "Robustness Validation",
    ]

    dimension_x = torch.tensor(
        [
            dimension_features(name)
            for name
            in dimension_names
        ],
        dtype=torch.float32,
    )


    edges = {}

    # Specification / program relations.
    edges[
        ("spec", "specifies", "candidate_code")
    ] = edge_index([0], [0])

    edges[
        ("candidate_code", "implements", "spec")
    ] = edge_index([0], [0])

    edges[
        ("spec", "specifies_reference", "reference_code")
    ] = edge_index([0], [0])

    edges[
        ("reference_code", "reference_for", "spec")
    ] = edge_index([0], [0])


    # Candidate/reference contrast.
    edges[
        ("candidate_code", "contrasts_with", "reference_code")
    ] = edge_index([0], [0])

    edges[
        ("reference_code", "contrasts_with", "candidate_code")
    ] = edge_index([0], [0])


    # Difference / semantic delta.
    edges[
        ("candidate_code", "has_diff", "diff_hunk")
    ] = edge_index([0], [0])

    edges[
        ("reference_code", "has_diff", "diff_hunk")
    ] = edge_index([0], [0])

    edges[
        ("diff_hunk", "induces", "semantic_delta")
    ] = edge_index([0], [0])

    edges[
        ("semantic_delta", "summarizes", "diff_hunk")
    ] = edge_index([0], [0])


    # Tests.
    if tests:

        t_ids = list(
            range(
                len(
                    tests[:MAX_TEST_NODES]
                )
            )
        )

        edges[
            ("spec", "has_test", "test")
        ] = edge_index(
            [0] * len(t_ids),
            t_ids,
        )

        edges[
            ("test", "tests_candidate", "candidate_code")
        ] = edge_index(
            t_ids,
            [0] * len(t_ids),
        )

        edges[
            ("test", "tests_reference", "reference_code")
        ] = edge_index(
            t_ids,
            [0] * len(t_ids),
        )

        edges[
            ("candidate_code", "tested_by", "test")
        ] = edge_index(
            [0] * len(t_ids),
            t_ids,
        )

    else:

        edges[
            ("spec", "has_test", "test")
        ] = edge_index([], [])

        edges[
            ("test", "tests_candidate", "candidate_code")
        ] = edge_index([], [])

        edges[
            ("test", "tests_reference", "reference_code")
        ] = edge_index([], [])

        edges[
            ("candidate_code", "tested_by", "test")
        ] = edge_index([], [])


    # Evidence / evaluation dimensions.
    edges[
        ("candidate_code", "has_evidence", "evidence")
    ] = edge_index([0], [0])

    edges[
        ("reference_code", "has_evidence", "evidence")
    ] = edge_index([0], [0])

    edges[
        ("diff_hunk", "has_evidence", "evidence")
    ] = edge_index([0], [0])

    edges[
        ("semantic_delta", "evidence_for", "dimension")
    ] = edge_index(
        [0, 0],
        [0, 1],
    )

    edges[
        ("evidence", "evidence_for", "dimension")
    ] = edge_index(
        [0, 0],
        [0, 1],
    )

    edges[
        ("dimension", "constrains", "candidate_code")
    ] = edge_index(
        [0, 1],
        [0, 0],
    )


    node_features = {
        "spec": spec_x,
        "candidate_code": cand_x,
        "reference_code": ref_x,
        "diff_hunk": diff_x,
        "semantic_delta": sem_x,
        "test": test_x,
        "evidence": evidence_x,
        "dimension": dimension_x,
    }


    return {
        "node_features": node_features,
        "edge_index": edges,
    }


__all__ = [
    "BASE_NODE_TYPES",
    "BASE_FORWARD_EDGE_TYPES",
    "build_base_graph",
]
'''


OUT.parent.mkdir(
    parents=True,
    exist_ok=True,
)

generated_source = (
    header
    + "\n\n"
    + "\n\n\n".join(segments)
    + wrapper
)

with OUT.open(
    "w",
    encoding="utf-8",
    newline="\n",
) as stream:
    stream.write(generated_source)


print()
print("=" * 100)
print("PUBLIC BASE WRSG BUILDER GENERATED")
print("=" * 100)

print(
    "historical dependency symbols:",
    len(wanted_names),
)

print(
    "historical top-level nodes:",
    len(ordered_nodes),
)

print("output:", OUT)
print("sha256:", sha256_file(OUT))
