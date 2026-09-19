"""
Frozen ArchiGuard V76 checkpoint loading utilities.

The historical GraphSpec constructor expects raw training graphs.
The checkpoint stores the already-built GraphSpec state. Therefore the
serialized schema is restored directly without invoking GraphSpec.__init__.
"""

from __future__ import annotations

import hashlib
import inspect
from pathlib import Path
from typing import Any, Dict

import torch

from . import exact_core
from .model import V76HGTModel
from .schema import GraphSpec


EXPECTED_V76_CHECKPOINT_SHA256 = (
    "15c0865a34ee48502df7fb5e7f7b26039ef38950a17be8d5d382cf9592ef7459"
)


def sha256_file(path: Path) -> str:

    h = hashlib.sha256()

    with Path(path).open("rb") as f:

        while True:

            block = f.read(
                1024 * 1024
            )

            if not block:
                break

            h.update(
                block
            )

    return h.hexdigest()


def build_graph_spec(
    raw: Any,
) -> GraphSpec:

    if isinstance(
        raw,
        GraphSpec,
    ):
        return raw


    if not isinstance(
        raw,
        dict,
    ):
        raise TypeError(
            f"Unsupported graph_spec type: {type(raw)}"
        )


    required = {
        "node_types",
        "node_dims",
        "edge_types",
        "edge_to_name",
        "dropped_suspicious_node_keys",
    }


    missing = (
        required
        -
        set(
            raw.keys()
        )
    )


    if missing:

        raise RuntimeError(
            f"Frozen graph_spec missing fields: {sorted(missing)}"
        )


    # -------------------------------------------------------------------------
    # DO NOT call GraphSpec(...)
    #
    # Historical GraphSpec.__init__ receives raw graphs.
    # checkpoint["graph_spec"] is already the frozen schema.
    # -------------------------------------------------------------------------

    spec = GraphSpec.__new__(
        GraphSpec
    )


    spec.node_types = [

        str(x)

        for x in raw[
            "node_types"
        ]

    ]


    spec.node_dims = {

        str(k):
            int(v)

        for k, v in raw[
            "node_dims"
        ].items()

    }


    restored_edge_types = []


    for raw_edge in raw[
        "edge_types"
    ]:


        if (

            isinstance(
                raw_edge,
                tuple,
            )

            and

            len(
                raw_edge
            )
            ==
            3

        ):

            edge_type = (
                raw_edge
            )


        elif (

            isinstance(
                raw_edge,
                list,
            )

            and

            len(
                raw_edge
            )
            ==
            3

        ):

            edge_type = tuple(

                str(x)

                for x in (
                    raw_edge
                )

            )


        else:

            edge_type = (
                exact_core
                .parse_edge_key(
                    raw_edge
                )
            )


        if (

            not isinstance(
                edge_type,
                tuple,
            )

            or

            len(
                edge_type
            )
            !=
            3

        ):

            raise RuntimeError(
                f"Unable to restore edge type: {raw_edge!r} -> {edge_type!r}"
            )


        restored_edge_types.append(

            tuple(

                str(x)

                for x in (
                    edge_type
                )

            )

        )


    spec.edge_types = (
        restored_edge_types
    )


    spec.edge_to_name = {

        str(k):
            str(v)

        for k, v in raw[
            "edge_to_name"
        ].items()

    }


    spec.dropped_suspicious_node_keys = [

        str(x)

        for x in raw[
            "dropped_suspicious_node_keys"
        ]

    ]


    spec.num_edge_types = int(

        raw.get(

            "num_edge_types",

            len(
                spec.edge_types
            ),

        )

    )


    if (

        spec.num_edge_types
        !=
        len(
            spec.edge_types
        )

    ):

        raise RuntimeError(
            f"Frozen GraphSpec edge-count mismatch: "
            f"num_edge_types={spec.num_edge_types}, "
            f"len(edge_types)={len(spec.edge_types)}"
        )


    return spec


def instantiate_model(
    spec: GraphSpec,
    checkpoint: Dict[str, Any],
):

    cls = (
        V76HGTModel
    )


    if hasattr(
        exact_core,
        "HIDDEN_DIM",
    ):

        exact_core.HIDDEN_DIM = int(
            checkpoint[
                "hidden_dim"
            ]
        )


    if hasattr(
        exact_core,
        "HGT_LAYERS",
    ):

        exact_core.HGT_LAYERS = int(
            checkpoint[
                "hgt_layers"
            ]
        )


    signature = (
        inspect.signature(
            cls.__init__
        )
    )


    kwargs = {}


    for name, parameter in list(

        signature
        .parameters
        .items()

    )[1:]:


        if name == "spec":

            kwargs[
                name
            ] = spec


        elif name in (

            "hidden_dim",
            "hidden_channels",

        ):

            kwargs[
                name
            ] = int(
                checkpoint[
                    "hidden_dim"
                ]
            )


        elif name in (

            "layers",
            "hgt_layers",
            "num_layers",

        ):

            kwargs[
                name
            ] = int(
                checkpoint[
                    "hgt_layers"
                ]
            )


        elif name == "dropout":

            kwargs[
                name
            ] = float(

                getattr(

                    exact_core,

                    "DROPOUT",

                    0.20,

                )

            )


        elif (
            parameter.default
            is
            inspect._empty
        ):

            raise RuntimeError(
                f"Unsupported required model constructor argument: {name}"
            )


    return cls(
        **kwargs
    )


def load_v76_checkpoint(
    checkpoint_path,
    device="cpu",
    strict=True,
):

    checkpoint_path = Path(
        checkpoint_path
    )


    current_sha = (
        sha256_file(
            checkpoint_path
        )
    )


    if (
        current_sha
        !=
        EXPECTED_V76_CHECKPOINT_SHA256
    ):

        raise RuntimeError(
            f"V76 checkpoint SHA256 mismatch: "
            f"observed={current_sha}, "
            f"expected={EXPECTED_V76_CHECKPOINT_SHA256}"
        )


    try:

        checkpoint = torch.load(

            checkpoint_path,

            map_location=
                "cpu",

            weights_only=
                False,

        )


    except TypeError:

        checkpoint = torch.load(

            checkpoint_path,

            map_location=
                "cpu",

        )


    spec = (
        build_graph_spec(
            checkpoint[
                "graph_spec"
            ]
        )
    )


    model = (
        instantiate_model(
            spec,
            checkpoint,
        )
    )


    incompatible = (
        model.load_state_dict(

            checkpoint[
                "model_state"
            ],

            strict=
                strict,

        )
    )


    model.to(
        torch.device(
            device
        )
    )


    model.eval()


    return {

        "checkpoint":
            checkpoint,

        "graph_spec":
            spec,

        "model":
            model,

        "missing_keys":
            list(
                incompatible
                .missing_keys
            ),

        "unexpected_keys":
            list(
                incompatible
                .unexpected_keys
            ),

    }
