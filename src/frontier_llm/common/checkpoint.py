"""Checkpoint manifest: the contract between training, export, and inference."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Protocol

from pydantic import Field, field_validator

from frontier_llm.common.config import MiniGPTConfig, StrictModel

FORMAT_VERSION = 1


class TokenizerRef(StrictModel):
    type: Literal["sentencepiece"]
    path: str
    sha256: str = Field(min_length=64, max_length=64)


class CheckpointManifest(StrictModel):
    format_version: int
    arch: Literal["frontier_mini_gpt"] = "frontier_mini_gpt"
    config: MiniGPTConfig
    tokenizer: TokenizerRef
    git_sha: str
    parity_fixture: str | None = None

    @field_validator("format_version")
    @classmethod
    def _check_version(cls, v: int) -> int:
        if v != FORMAT_VERSION:
            raise ValueError(f"unsupported format_version {v}; this code reads version {FORMAT_VERSION}")
        return v

    def write(self, path: str | Path) -> None:
        Path(path).write_text(self.model_dump_json(indent=2) + "\n")

    @classmethod
    def read(cls, path: str | Path) -> CheckpointManifest:
        return cls.model_validate_json(Path(path).read_text())


class CheckpointWriter(Protocol):
    """Implemented by the training loop (Day 2 onward) and by export code."""

    def save(self, step: int, manifest: CheckpointManifest, weights_path: Path) -> Path: ...