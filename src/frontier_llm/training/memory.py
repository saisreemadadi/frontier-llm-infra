"""Analytic GPU memory model for dense transformer training (bf16 autocast + AdamW).

Approximate by design. scripts/memory_probe.py measures the real numbers to check it.
"""

from __future__ import annotations

from dataclasses import dataclass

from frontier_llm.common.config import MiniGPTConfig

FP32 = 4
BF16 = 2
GB = 1e9


def count_params(cfg: MiniGPTConfig) -> int:
    d, h, kv, hd = cfg.dim, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
    attn = d * (h * hd) + 2 * d * (kv * hd) + (h * hd) * d  # Wq, Wk+Wv (GQA), Wo
    mlp = 3 * d * cfg.ffn_hidden                            # SwiGLU: gate, up, down
    norms = 2 * d                                           # two RMSNorms per block
    per_layer = attn + mlp + norms
    embed = cfg.vocab_size * d
    lm_head = 0 if cfg.tie_embeddings else cfg.vocab_size * d
    return cfg.n_layers * per_layer + embed + lm_head + d   # + final norm


@dataclass(frozen=True)
class MemoryEstimate:
    n_params: int
    weights_gb: float
    grads_gb: float
    optim_gb: float
    activations_gb: float
    logits_gb: float

    @property
    def static_gb(self) -> float:
        return self.weights_gb + self.grads_gb + self.optim_gb

    @property
    def total_gb(self) -> float:
        return self.static_gb + self.activations_gb + self.logits_gb


def estimate(cfg: MiniGPTConfig, batch: int, seq: int, grad_ckpt: bool = False) -> MemoryEstimate:
    n = count_params(cfg)
    per_layer_act = (2 if grad_ckpt else 34) * seq * batch * cfg.dim  # bytes, bf16
    return MemoryEstimate(
        n_params=n,
        weights_gb=n * FP32 / GB,
        grads_gb=n * FP32 / GB,
        optim_gb=n * 2 * FP32 / GB,                       # exp_avg + exp_avg_sq
        activations_gb=cfg.n_layers * per_layer_act / GB,
        logits_gb=batch * seq * cfg.vocab_size * (BF16 + FP32) / GB,  # bf16 logits + fp32 for CE
    )
