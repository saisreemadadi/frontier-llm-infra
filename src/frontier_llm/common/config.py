"""Typed configuration. This module is the single source of truth for all config shapes."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal, TypeVar

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictModel(BaseModel):
    """Base for all configs. Unknown keys are errors, and instances are immutable."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class MiniGPTConfig(StrictModel):
    vocab_size: int = Field(gt=0)
    dim: int = Field(gt=0)
    n_layers: int = Field(gt=0)
    n_heads: int = Field(gt=0)
    n_kv_heads: int = Field(gt=0)
    head_dim: int = Field(gt=0)
    ffn_hidden: int = Field(gt=0)
    max_seq_len: int = Field(gt=0)
    rope_theta: float = Field(default=10000.0, gt=0)
    norm_eps: float = Field(default=1e-5, gt=0)
    tie_embeddings: bool = True
    dtype: Literal["float32", "float16", "bfloat16"] = "bfloat16"

    # Number of experts per feed-forward layer. 0 means a normal dense feed-forward layer.
    n_experts: int = Field(default=0, ge=0)
    # How many experts each token is routed to.
    top_k: int = Field(default=2, gt=0)
    # Capacity multiplier. Each expert accepts at most factor × k × tokens / experts tokens.
    capacity_factor: float = Field(default=1.25, gt=0)

    @model_validator(mode="after")
    def _check_gqa(self) -> MiniGPTConfig:
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(
                f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads}) for GQA"
            )
        return self

    @model_validator(mode="after")
    def _check_moe(self) -> MiniGPTConfig:
        # A token cannot be routed to more experts than exist.
        if self.n_experts > 0 and self.top_k > self.n_experts:
            raise ValueError(f"top_k ({self.top_k}) cannot exceed n_experts ({self.n_experts})")
        return self


class TrainConfig(StrictModel):
    run_name: str
    seed: int = 1337
    data_dir: str
    out_dir: str
    seq_len: int = Field(gt=0)
    batch_size: int = Field(gt=0)
    max_steps: int = Field(gt=0)
    warmup_steps: int = Field(ge=0)
    lr: float = Field(gt=0)
    min_lr_ratio: float = Field(default=0.1, ge=0, le=1)
    weight_decay: float = Field(default=0.1, ge=0)
    grad_clip: float = Field(default=1.0, gt=0)
    eval_every: int = Field(default=500, gt=0)

    @model_validator(mode="after")
    def _check_schedule(self) -> TrainConfig:
        if self.warmup_steps >= self.max_steps:
            raise ValueError("warmup_steps must be smaller than max_steps")
        return self


class BenchConfig(StrictModel):
    engine: Literal["hf", "vllm"] = "hf"
    model_id: str
    dtype: Literal["float16", "bfloat16"] = "bfloat16"
    batch_sizes: list[int] = Field(default_factory=lambda: [1, 8, 32, 64])
    prompt_lens: list[int] = Field(default_factory=lambda: [128])
    output_lens: list[int] = Field(default_factory=lambda: [128])
    warmup_iters: int = Field(default=3, ge=0)
    repeats: int = Field(default=5, gt=0)
    out_dir: str = "results/raw"


ConfigT = TypeVar("ConfigT", bound=BaseModel)


def load_config(path: str | Path, model_cls: type[ConfigT], env_prefix: str = "FLINT_") -> ConfigT:
    """Load YAML into a typed config.

    Top-level scalar fields can be overridden by environment variables, for example
    FLINT_LR=1e-3. List and nested fields cannot be overridden this way.
    """
    raw = yaml.safe_load(Path(path).read_text()) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: top level must be a mapping, got {type(raw).__name__}")

    for field_name in model_cls.model_fields:
        env_value = os.environ.get(f"{env_prefix}{field_name.upper()}")
        if env_value is not None:
            raw[field_name] = env_value

    return model_cls.model_validate(raw)