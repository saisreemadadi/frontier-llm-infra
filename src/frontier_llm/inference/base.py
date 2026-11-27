"""Engine interface shared by the HF and vLLM backends."""

from __future__ import annotations

from typing import Protocol


class InferenceEngine(Protocol):
    name: str

    def generate(self, prompts: list[str], max_new_tokens: int) -> list[str]: ...

    def close(self) -> None: ...