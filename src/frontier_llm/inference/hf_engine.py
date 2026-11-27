"""Hugging Face Transformers backend. TODO: migrate legacy Phase 1 logic here."""

from __future__ import annotations

from frontier_llm.common.config import BenchConfig


class HFEngine:
    name = "hf"

    def __init__(self, cfg: BenchConfig) -> None:
        self.cfg = cfg
        # TODO(day-1): move legacy model/tokenizer loading here, using cfg.model_id and cfg.dtype.

    def generate(self, prompts: list[str], max_new_tokens: int) -> list[str]:
        # TODO(day-1): move legacy generation logic here.
        raise NotImplementedError("migrate legacy generation logic")

    def close(self) -> None:
        pass