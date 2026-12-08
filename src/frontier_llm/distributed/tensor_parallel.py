# 1D tensor parallelism in the Megatron style: column-parallel and row-parallel linear layers, and parallel MLP and attention.
"""Tensor parallelism: each rank holds a slice of every weight matrix in a block."""

# Lets type hints be written without quotes.
from __future__ import annotations

# The core tensor library.
import torch
# Distributed collectives, used for all-reduce.
import torch.distributed as dist
# Layer classes such as Module and Parameter.
import torch.nn as nn
# Functional helpers: linear, silu, and scaled_dot_product_attention.
import torch.nn.functional as F

# The config class, used to read head counts and sizes.
from frontier_llm.common.config import MiniGPTConfig
# The reference modules we copy weights from, and the RoPE helper.
from frontier_llm.model.transformer import MLP, Attention, apply_rope


# Checks that a size divides evenly across ranks, and returns the size each rank gets.
def _check_divisible(size: int, world: int) -> int:
    # Every rank must get the same amount, so the size must divide evenly.
    if size % world != 0:
        raise ValueError(f"size {size} is not divisible by world size {world}")
    # Return the number of rows or columns each rank owns.
    return size // world


# Returns this rank's block of rows from a weight matrix. Used for column-parallel layers.
def shard_rows(w: torch.Tensor, rank: int, world: int) -> torch.Tensor:
    # Number of rows each rank owns.
    k = _check_divisible(w.shape[0], world)
    # Copy the block of rows for this rank, so the result is its own tensor and not a view.
    return w[rank * k : (rank + 1) * k].clone()


# Returns this rank's block of columns from a weight matrix. Used for row-parallel layers.
def shard_cols(w: torch.Tensor, rank: int, world: int) -> torch.Tensor:
    # Number of columns each rank owns.
    k = _check_divisible(w.shape[1], world)
    # Copy the block of columns for this rank.
    return w[:, rank * k : (rank + 1) * k].clone()


# Operator f: identity in forward, all-reduce of the input gradient in backward.
class _CopyToTP(torch.autograd.Function):
    # Forward gets the input x and the group to use later for the all-reduce.
    @staticmethod
    def forward(ctx, x: torch.Tensor, group) -> torch.Tensor:
        # Save the group, so backward can use the same one.
        ctx.group = group
        # Return x unchanged, as an alias of the same data.
        return x.view_as(x)

    # Backward: each rank computed only part of the input gradient, so sum the parts within the tp group.
    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        # Copy first, so the all-reduce does not change a tensor that autograd may still need.
        grad = grad.clone()
        # Sum across the tp group only.
        dist.all_reduce(grad, group=ctx.group)
        # One return value per forward input: the gradient for x, and None for the group argument.
        return grad, None

# Operator g: all-reduce of partial outputs in forward, identity in backward.
class _ReduceFromTP(torch.autograd.Function):
    # Forward gets the partial output and the group.
    @staticmethod
    def forward(ctx, x: torch.Tensor, group) -> torch.Tensor:
        # Copy the partial output, so the all-reduce does not modify the caller's tensor.
        y = x.clone()
        # Sum the partial outputs across the tp group.
        dist.all_reduce(y, group=group)
        # Every rank in the group now holds the full output.
        return y

    # Backward: every rank already holds the full output gradient, so pass it through.
    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        # One return value per forward input: the gradient for x, and None for the group argument.
        return grad, None

# A linear layer whose output features are split across ranks. Each rank holds out_local rows of the weight.
class ColumnParallelLinear(nn.Module):
    # The process group used for tensor-parallel collectives. None means the default group.
    tp_group = None
    # Builds one local slice of the weight.
    def __init__(self, in_features: int, out_local: int, copy_input: bool = True) -> None:
        # Sets up nn.Module bookkeeping.
        super().__init__()
        # Weight shape is (out_local, in_features): this rank's rows of the full (out, in) weight.
        self.weight = nn.Parameter(torch.empty(out_local, in_features))
        # Start with small random values. from_reference overwrites them with the real shard.
        nn.init.normal_(self.weight, std=0.02)
        # If True, this layer applies operator f to its input. Set False when a caller already did.
        self.copy_input = copy_input

    # Computes this rank's slice of the output.
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Apply operator f if this layer owns the input copy.
        if self.copy_input:
            x = _CopyToTP.apply(x, self.tp_group)
        # Multiply by the local rows. The result holds out_local output features for every token.
        return F.linear(x, self.weight)


# A linear layer whose input features are split across ranks. Each rank holds in_local columns of the weight.
class RowParallelLinear(nn.Module):
    # The process group used for tensor-parallel collectives. None means the default group.
    tp_group = None
    # Builds one local slice of the weight.
    def __init__(self, in_local: int, out_features: int) -> None:
        # Sets up nn.Module bookkeeping.
        super().__init__()
        # Weight shape is (out_features, in_local): this rank's columns of the full (out, in) weight.
        self.weight = nn.Parameter(torch.empty(out_features, in_local))
        # Start with small random values. from_reference overwrites them with the real shard.
        nn.init.normal_(self.weight, std=0.02)

    # Computes a partial output from the local input slice, then sums partials across ranks.
    def forward(self, x_local: torch.Tensor) -> torch.Tensor:
        # Each rank multiplies its input slice by its columns. The result is a partial sum of the true output.
        partial = F.linear(x_local, self.weight)
        # Sum partials across ranks, so every rank gets the full output.
        return _ReduceFromTP.apply(partial, self.tp_group)


# A tensor-parallel SwiGLU MLP: gate and up are column-parallel, and down is row-parallel.
class TPMLP(nn.Module):
    # The process group used for tensor-parallel collectives. None means the default group.
    tp_group = None
    # Builds the three local weight slices.
    def __init__(self, dim: int, ffn_local: int) -> None:
        # Sets up nn.Module bookkeeping.
        super().__init__()
        # Gate projection: column-parallel, with no separate copy of the input, since forward applies f once.
        self.gate = ColumnParallelLinear(dim, ffn_local, copy_input=False)
        # Up projection: column-parallel, sharing the same input copy.
        self.up = ColumnParallelLinear(dim, ffn_local, copy_input=False)
        # Down projection: row-parallel, which sums partial outputs with one all-reduce.
        self.down = RowParallelLinear(ffn_local, dim)

    # Computes the MLP output on every rank.
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Apply operator f once, so the backward all-reduce happens once for the shared input.
        x = _CopyToTP.apply(x, self.tp_group)
        # SiLU of the gate, times the up projection, then the row-parallel down projection.
        # The elementwise product needs no communication, since gate and up hold the same feature slice.
        return self.down(F.silu(self.gate(x)) * self.up(x))

    # Builds a tensor-parallel MLP that holds this rank's shard of a full reference MLP.
    @classmethod
    def from_reference(cls, ref: MLP, rank: int, world: int) -> TPMLP:
        # The full FFN width comes from the reference gate matrix's row count.
        ffn_total = ref.gate.weight.shape[0]
        # Build an empty local MLP with this rank's share of the FFN width.
        m = cls(ref.gate.weight.shape[1], _check_divisible(ffn_total, world))
        # Copy the shards without tracking gradients, since this is setup and not training.
        with torch.no_grad():
            # Gate and up are column-parallel, so they take blocks of rows.
            m.gate.weight.copy_(shard_rows(ref.gate.weight, rank, world))
            m.up.weight.copy_(shard_rows(ref.up.weight, rank, world))
            # Down is row-parallel, so it takes blocks of columns.
            m.down.weight.copy_(shard_cols(ref.down.weight, rank, world))
        # Return the ready-to-use shard.
        return m


# Tensor-parallel multi-head attention: query, key, and value are column-parallel by head, and the output is row-parallel.
class TPAttention(nn.Module):
    # The process group used for tensor-parallel collectives. None means the default group.
    tp_group = None
    # Builds local projections for this rank's share of the heads.
    def __init__(self, cfg: MiniGPTConfig, world: int) -> None:
        # Sets up nn.Module bookkeeping.
        super().__init__()
        # Both head counts must divide by the world size, so each rank gets whole heads.
        _check_divisible(cfg.n_heads, world)
        _check_divisible(cfg.n_kv_heads, world)
        # Query heads on this rank.
        self.h_local = cfg.n_heads // world
        # Key and value heads on this rank.
        self.kv_local = cfg.n_kv_heads // world
        # Width of each head.
        self.hd = cfg.head_dim
        # How many query heads share one key/value head (the GQA group size).
        self.rep = cfg.n_heads // cfg.n_kv_heads
        # Query projection: this rank's query heads, column-parallel without its own input copy.
        self.wq = ColumnParallelLinear(cfg.dim, self.h_local * self.hd, copy_input=False)
        # Key projection: this rank's key/value heads.
        self.wk = ColumnParallelLinear(cfg.dim, self.kv_local * self.hd, copy_input=False)
        # Value projection: same shape as keys.
        self.wv = ColumnParallelLinear(cfg.dim, self.kv_local * self.hd, copy_input=False)
        # Output projection: row-parallel, consuming this rank's heads and summing across ranks.
        self.wo = RowParallelLinear(self.h_local * self.hd, cfg.dim)

    # Runs attention on this rank's heads, then sums the output across ranks.
    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        # Apply operator f once to the shared input.
        x = _CopyToTP.apply(x, self.tp_group)
        # Read batch size and sequence length.
        B, T, _ = x.shape
        # Queries for this rank's heads, shaped (batch, heads, seq, head_dim).
        q = self.wq(x).view(B, T, self.h_local, self.hd).transpose(1, 2)
        # Keys for this rank's key/value heads.
        k = self.wk(x).view(B, T, self.kv_local, self.hd).transpose(1, 2)
        # Values for this rank's key/value heads.
        v = self.wv(x).view(B, T, self.kv_local, self.hd).transpose(1, 2)
        # Rotate queries by position, using the first T rows of the RoPE tables.
        q = apply_rope(q, cos[:T], sin[:T])
        # Rotate keys the same way.
        k = apply_rope(k, cos[:T], sin[:T])
        # Repeat each local key and value head to match the local query heads.
        # This is correct because local query head j uses local key head j // rep, the same as the full model.
        k = k.repeat_interleave(self.rep, dim=1)
        v = v.repeat_interleave(self.rep, dim=1)
        # Causal attention for this rank's heads only.
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        # Put the heads back next to the feature dimension, flattening the local heads.
        out = out.transpose(1, 2).contiguous().view(B, T, self.h_local * self.hd)
        # Project to the model width, which sums the partial outputs across ranks.
        return self.wo(out)

    # Builds a tensor-parallel attention block that holds this rank's shard of a full reference attention.
    @classmethod
    def from_reference(cls, ref: Attention, cfg: MiniGPTConfig, rank: int, world: int) -> TPAttention:
        # Build an empty local block.
        m = cls(cfg, world)
        # Copy shards without tracking gradients.
        with torch.no_grad():
            # Query, key, and value weights are column-parallel, so they take blocks of rows (heads).
            m.wq.weight.copy_(shard_rows(ref.wq.weight, rank, world))
            m.wk.weight.copy_(shard_rows(ref.wk.weight, rank, world))
            m.wv.weight.copy_(shard_rows(ref.wv.weight, rank, world))
            # Output weight is row-parallel, so it takes blocks of columns (the same heads).
            m.wo.weight.copy_(shard_cols(ref.wo.weight, rank, world))
        # Return the ready-to-use shard.
        return m
        