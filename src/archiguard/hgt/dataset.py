"""
Public V76 graph dataset.

The preprocessing functions and label helpers are taken from training_core.py,
which is mechanically extracted from the exact historical trainer.
"""

from torch.utils.data import Dataset

from .features import prepare_v76_graph
from .training_core import (
    get_correctness_label,
    get_robustness_label,
    y_binary_from_label,
)

try:
    from .training_core import get_meta
except ImportError:
    get_meta = None


class V76GraphDataset(Dataset):

    def __init__(
        self,
        graphs,
        spec,
        runtime_mode="full",
        profile_mode="profile",
    ):
        self.graphs = graphs
        self.spec = spec
        self.runtime_mode = runtime_mode
        self.profile_mode = profile_mode

    def __len__(self):
        return len(self.graphs)

    def __getitem__(self, idx):

        graph = self.graphs[idx]

        prepared = prepare_v76_graph(
            graph,
            self.spec,
            runtime_mode=self.runtime_mode,
            profile_mode=self.profile_mode,
        )

        correctness = get_correctness_label(
            graph
        )

        robustness = get_robustness_label(
            graph
        )

        prepared.update(
            {
                "y_binary":
                    y_binary_from_label(
                        correctness
                    ),

                "y_correctness":
                    correctness,

                "y_robustness":
                    robustness,

                "meta":
                    (
                        get_meta(
                            graph
                        )
                        if get_meta
                        is not None
                        else {}
                    ),
            }
        )

        return prepared


__all__ = [
    "V76GraphDataset",
]
