# Single-process simulation of ZeRO stage 1: each simulated rank owns optimizer state for one shard only.
"""Sharded AdamW: checks that updating shards and gathering them matches full AdamW."""

# Lets type hints be written without quotes.
from __future__ import annotations

# The tensor library, which provides the optimizer and the vector operations.
import torch

# The function that splits the parameter vector into ranges, one per simulated rank.
from frontier_llm.distributed.zero_math import shard_bounds


# Simulates ZeRO stage 1 over a flat parameter vector.
class Zero1Simulator:
    # Sets up one shard and one optimizer per simulated rank.
    def __init__(self, flat_params: torch.Tensor, n_ranks: int, lr: float, weight_decay: float = 0.0) -> None:
        # Number of simulated ranks.
        self.n = n_ranks
        # The (start, end) range of the parameter vector that each rank owns.
        self.bounds = shard_bounds(flat_params.numel(), n_ranks)
        # One trainable shard per rank. Each is a copy of its slice of the full vector.
        self.shards = [
            torch.nn.Parameter(flat_params[lo:hi].clone()) for lo, hi in self.bounds
        ]
        # One AdamW optimizer per rank, which holds state only for that rank's shard.
        self.opts = [
            torch.optim.AdamW([p], lr=lr, weight_decay=weight_decay) for p in self.shards
        ]

    # Runs one training step. per_rank_grads holds the full gradient computed on each rank.
    def step(self, per_rank_grads: list[torch.Tensor]) -> torch.Tensor:
        # Average the gradients across ranks. This stands in for the all-reduce in real ZeRO.
        avg = torch.stack(per_rank_grads).mean(dim=0)
        # Each rank updates only its own shard, using only its slice of the averaged gradient.
        for (lo, hi), shard, opt in zip(self.bounds, self.shards, self.opts):
            # Give the shard the gradient for its range. Clone it so the shard owns its memory.
            shard.grad = avg[lo:hi].clone()
            # Apply one AdamW update to this shard only.
            opt.step()
        # Gather all shards back into one full vector. This stands in for the all-gather.
        return self.full_params()

    # Concatenates the shards back into one full parameter vector, without tracking gradients.
    def full_params(self) -> torch.Tensor:
        return torch.cat([p.detach() for p in self.shards])

    # Counts the optimizer state elements held by each rank. Each shard should hold two per parameter (m and v).
    def optimizer_elements_per_rank(self) -> list[int]:
        # For each rank, add the sizes of its first and second moment tensors.
        return [
            sum(st["exp_avg"].numel() + st["exp_avg_sq"].numel() for st in opt.state.values())
            for opt in self.opts
        ]
        