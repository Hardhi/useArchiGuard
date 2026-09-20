"""Public V76 graph dataset with the historical evaluator metadata contract."""

from __future__ import annotations

from typing import Any, Dict, List

from torch.utils.data import Dataset

from .features import prepare_v76_graph
from .training_core import (
    get_correctness_label,
    get_labels,
    get_meta,
    get_robustness_label,
    safe_float,
    y_binary_from_label,
)


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except Exception:
        try:
            return int(float(value))
        except Exception:
            return int(default)


def get_sample_id(graph: Dict[str, Any]) -> str:
    return str(graph.get("sample_id", get_meta(graph).get("sample_id", "")))


def get_reference_sample_id(graph: Dict[str, Any]) -> str:
    return str(
        graph.get(
            "reference_sample_id",
            get_meta(graph).get("reference_sample_id", ""),
        )
    )


def sample_key(graph: Dict[str, Any]) -> str:
    sample_id = get_sample_id(graph)
    reference_id = get_reference_sample_id(graph)
    return f"{sample_id}|||{reference_id}" if reference_id else sample_id


class V76GraphDataset(Dataset):
    """Checkpoint-compatible V76 dataset used by public validation/training APIs."""

    def __init__(
        self,
        graphs: List[Dict[str, Any]],
        spec,
        runtime_mode: str = "full",
        profile_mode: str = "profile",
    ):
        self.graphs = graphs
        self.spec = spec
        self.runtime_mode = runtime_mode
        self.profile_mode = profile_mode

    def __len__(self) -> int:
        return len(self.graphs)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        graph = self.graphs[idx]
        metadata = get_meta(graph)
        labels = get_labels(graph)

        runtime_patch = metadata.get("step5d_runtime_patch", {})
        if not isinstance(runtime_patch, dict):
            runtime_patch = {}

        correctness = get_correctness_label(graph)
        robustness = get_robustness_label(graph)

        prepared = prepare_v76_graph(
            graph,
            self.spec,
            runtime_mode=self.runtime_mode,
            profile_mode=self.profile_mode,
        )

        prepared.update(
            {
                "y_binary": y_binary_from_label(correctness),
                "y_correctness": correctness,
                "y_robustness": robustness,
                "meta": {
                    "sample_id": get_sample_id(graph),
                    "reference_sample_id": get_reference_sample_id(graph),
                    "sample_key": sample_key(graph),
                    "split": graph.get("split", metadata.get("split", "")),
                    "candidate_dataset": metadata.get("candidate_dataset", ""),
                    "candidate_role": metadata.get("candidate_role", ""),
                    "pair_source": graph.get(
                        "pair_source",
                        metadata.get("pair_source", ""),
                    ),
                    "failure_type": labels.get("failure_type", ""),
                    "runtime_patch_present": _safe_int(
                        runtime_patch.get("present", 0)
                    ),
                    "runtime_evidence_class": runtime_patch.get(
                        "evidence_class",
                        "no_patch",
                    ),
                    "runtime_probe_signal": runtime_patch.get(
                        "probe_signal",
                        "no_patch",
                    ),
                    "runtime_evidence_weight": safe_float(
                        runtime_patch.get("evidence_weight", 0)
                    ),
                    "runtime_candidate_language": runtime_patch.get(
                        "candidate_detected_language",
                        "",
                    ),
                    "runtime_mode": self.runtime_mode,
                    "profile_mode": self.profile_mode,
                },
            }
        )

        return prepared


def collate_graphs(batch: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return batch


__all__ = [
    "V76GraphDataset",
    "collate_graphs",
    "get_sample_id",
    "get_reference_sample_id",
    "sample_key",
]
