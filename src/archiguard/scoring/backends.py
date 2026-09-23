"""Scoring backends."""

from __future__ import annotations

from typing import Sequence

from archiguard.llama import LocalLlamaRuntime


class LocalLlamaScoringBackend:
    def __init__(self, runtime: LocalLlamaRuntime) -> None:
        self.runtime = runtime

    def score_labels(self, prompts: Sequence[str]) -> Sequence[str]:
        return self.runtime.score_labels(prompts)


__all__ = ["LocalLlamaScoringBackend"]
