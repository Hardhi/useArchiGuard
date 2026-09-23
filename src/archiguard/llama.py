"""Lazy, local-only Meta-Llama-3 runtime used by agents and scoring."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence


MODEL_ENV = "ARCHIGUARD_LLAMA_MODEL_PATH"
MODEL_ID = "Meta-Llama-3-8B-Instruct"
SCORE_LABELS = tuple("ABCDEFGHIJ")
FROZEN_LABEL_TOKEN_IDS = (362, 426, 356, 423, 469, 435, 480, 473, 358, 622)


class LocalLlamaRuntime:
    """Load local weights lazily; no network download is attempted."""

    def __init__(
        self,
        model_path: Optional[str] = None,
        *,
        max_input_tokens: int = 6500,
        item_batch_size: int = 2,
        device_map: str = "auto",
    ) -> None:
        configured = model_path or os.environ.get(MODEL_ENV, "")
        self.model_path = Path(configured).expanduser() if configured else None
        self.max_input_tokens = max(1, int(max_input_tokens))
        self.item_batch_size = max(1, int(item_batch_size))
        self.device_map = device_map
        self._tokenizer = None
        self._model = None

    def _load(self) -> None:
        if self._model is not None:
            return
        if self.model_path is None:
            raise RuntimeError(f"set {MODEL_ENV} to the local {MODEL_ID} directory")
        if not self.model_path.is_dir():
            raise FileNotFoundError(self.model_path)
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as error:
            raise RuntimeError(
                "local Llama execution requires the optional 'llama' dependencies"
            ) from error

        tokenizer = AutoTokenizer.from_pretrained(
            str(self.model_path),
            local_files_only=True,
            use_fast=True,
        )
        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
        model = AutoModelForCausalLM.from_pretrained(
            str(self.model_path),
            local_files_only=True,
            device_map=self.device_map,
        )
        model.eval()
        self._tokenizer = tokenizer
        self._model = model

    @property
    def tokenizer(self):
        self._load()
        return self._tokenizer

    @property
    def model(self):
        self._load()
        return self._model

    def _render(self, prompt: str) -> str:
        tokenizer = self.tokenizer
        if hasattr(tokenizer, "apply_chat_template"):
            return tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
        return prompt

    def generate_json(self, prompt: str, *, max_new_tokens: int = 768) -> Dict[str, Any]:
        import torch

        rendered = self._render(prompt)
        encoded = self.tokenizer(
            rendered,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_input_tokens,
        )
        device = next(self.model.parameters()).device
        encoded = {key: value.to(device) for key, value in encoded.items()}
        with torch.no_grad():
            output = self.model.generate(
                **encoded,
                do_sample=False,
                max_new_tokens=max_new_tokens,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        generated = output[0, encoded["input_ids"].shape[1] :]
        text = self.tokenizer.decode(generated, skip_special_tokens=True).strip()
        start = text.find("{")
        if start < 0:
            raise ValueError("agent output does not contain a JSON object")
        value, _ = json.JSONDecoder().raw_decode(text[start:])
        if not isinstance(value, dict):
            raise ValueError("agent output must be a JSON object")
        return value

    def score_labels(self, prompts: Sequence[str]) -> List[str]:
        """Select exactly one A-J next-token label for each prompt."""

        import torch

        tokenizer = self.tokenizer
        candidate_ids = []
        for label, expected_id in zip(SCORE_LABELS, FROZEN_LABEL_TOKEN_IDS):
            ids = tokenizer.encode(" " + label, add_special_tokens=False)
            if ids != [expected_id]:
                raise RuntimeError(
                    "local tokenizer does not match the frozen Llama-3 label contract"
                )
            candidate_ids.append(expected_id)

        labels = []
        for start in range(0, len(prompts), self.item_batch_size):
            batch = [self._render(item) for item in prompts[start : start + self.item_batch_size]]
            encoded = tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=self.max_input_tokens,
            )
            device = next(self.model.parameters()).device
            encoded = {key: value.to(device) for key, value in encoded.items()}
            with torch.no_grad():
                logits = self.model(**encoded).logits[:, -1, candidate_ids]
            for index in logits.argmax(dim=-1).tolist():
                labels.append(SCORE_LABELS[index])
        return labels


__all__ = [
    "FROZEN_LABEL_TOKEN_IDS",
    "LocalLlamaRuntime",
    "MODEL_ENV",
    "MODEL_ID",
    "SCORE_LABELS",
]
