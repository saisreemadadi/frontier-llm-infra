# The worker that runs on each process: builds the parallel and reference blocks, then records the differences.
"""Tensor-parallel parity worker. Runs on CPU with gloo, or on GPUs with nccl."""

# Lets type hints be written without quotes.
from __future__ import annotations

# The tensor library.
import torch

# Process setup and cleanup, from the DDP helpers.
from frontier_llm.distributed.ddp import cleanup, setup
# The parallel layers and the shard helpers.
from frontier_llm.distributed.tensor_parallel import TPAttention, TPMLP, shard_cols, shard_rows
# The config class.
from frontier_llm.common.config import MiniGPTConfig
# The reference modules and the RoPE table builder.
from frontier_llm.model.transformer import MLP, Attention, precompute_rope


# Runs one process of the parity check.
def tp_worker(
    rank: int,
    world_size: int,
    port: int,
    backend: str,
    cfg_dict: dict,
    x_full: torch.Tensor,
    out_path: str,
) -> None:
    # Join the process group.
    setup(rank, world_size, port, backend)
    # Rebuild the config inside this process.
    cfg = MiniGPTConfig(**cfg_dict)
    # RoPE tables for every position, used by the attention blocks.
    cos, sin = precompute_rope(cfg.head_dim, cfg.max_seq_len, cfg.rope_theta)
    # The differences this rank records, grouped by block name.
    results: dict[str, dict[str, float]] = {}

    # --- MLP check ---
    # Fix the seed, so every rank builds the same reference weights.
    torch.manual_seed(0)
    # The full reference MLP.
    ref_mlp = MLP(cfg)
    # This rank's parallel MLP, holding its shard of the reference weights.
    tp_mlp = TPMLP.from_reference(ref_mlp, rank, world_size)
    # The parallel input, tracking gradients so we can compare its gradient.
    x = x_full.clone().requires_grad_(True)
    # Forward pass through the parallel MLP.
    out = tp_mlp(x)
    # A simple loss: mean of squared outputs. Its gradient is easy to check.
    out.square().mean().backward()
    # The reference input, computed the same way through the full MLP.
    x_ref = x_full.clone().requires_grad_(True)
    ref_out = ref_mlp(x_ref)
    ref_out.square().mean().backward()
    # Record the largest differences: outputs, input gradients, and this rank's weight-gradient shards.
    results["mlp"] = {
        "out": (out - ref_out).abs().max().item(),
        "x_grad": (x.grad - x_ref.grad).abs().max().item(),
        "gate_grad": (
            tp_mlp.gate.weight.grad - shard_rows(ref_mlp.gate.weight.grad, rank, world_size)
        ).abs().max().item(),
        "down_grad": (
            tp_mlp.down.weight.grad - shard_cols(ref_mlp.down.weight.grad, rank, world_size)
        ).abs().max().item(),
    }

    # --- Attention check ---
    # A different seed for the attention reference weights.
    torch.manual_seed(1)
    # The full reference attention block.
    ref_attn = Attention(cfg)
    # This rank's parallel attention block.
    tp_attn = TPAttention.from_reference(ref_attn, cfg, rank, world_size)
    # Parallel input with gradient tracking.
    x = x_full.clone().requires_grad_(True)
    # Forward and backward through the parallel block.
    out = tp_attn(x, cos, sin)
    out.square().mean().backward()
    # Reference input and forward and backward through the full block.
    x_ref = x_full.clone().requires_grad_(True)
    ref_out = ref_attn(x_ref, cos, sin)
    ref_out.square().mean().backward()
    # Record the same kinds of differences for attention.
    results["attn"] = {
        "out": (out - ref_out).abs().max().item(),
        "x_grad": (x.grad - x_ref.grad).abs().max().item(),
        "wq_grad": (
            tp_attn.wq.weight.grad - shard_rows(ref_attn.wq.weight.grad, rank, world_size)
        ).abs().max().item(),
        "wo_grad": (
            tp_attn.wo.weight.grad - shard_cols(ref_attn.wo.weight.grad, rank, world_size)
        ).abs().max().item(),
    }

    # Each rank saves its own results, so the test can check every rank.
    torch.save(results, f"{out_path}.{rank}")
    # Leave the process group.
    cleanup()
    