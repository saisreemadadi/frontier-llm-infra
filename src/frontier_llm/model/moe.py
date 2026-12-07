# Sparse Mixture-of-Experts feed-forward layer: top-k routing, capacity limits, and a load-balancing loss.
"""MoE feed-forward: each token visits only k of the E experts."""

# Lets type hints be written without quotes.
from __future__ import annotations

# Provides ceil for the capacity formula.
import math

# The core tensor library.
import torch
# Layer classes: Linear, Module, ModuleList.
import torch.nn as nn
# Functional helpers: softmax and silu.
import torch.nn.functional as F

# The config class, which provides the sizes and the MoE settings.
from frontier_llm.common.config import MiniGPTConfig


# One expert. It has the same SwiGLU shape as the dense feed-forward layer.
class _Expert(nn.Module):
    # Builds the three weight matrices.
    def __init__(self, dim: int, hidden: int) -> None:
        # Sets up nn.Module bookkeeping.
        super().__init__()
        # Gate matrix: decides how much of each hidden unit passes through.
        self.gate = nn.Linear(dim, hidden, bias=False)
        # Up matrix: the values that the gate scales.
        self.up = nn.Linear(dim, hidden, bias=False)
        # Down matrix: maps the hidden layer back to the model width.
        self.down = nn.Linear(hidden, dim, bias=False)

    # Computes down(silu(gate(x)) * up(x)) for a batch of token vectors.
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


# The sparse feed-forward layer. It replaces the dense MLP inside each transformer block.
class MoEFeedForward(nn.Module):
    # Builds the router and the experts.
    def __init__(self, cfg: MiniGPTConfig) -> None:
        # Sets up nn.Module bookkeeping.
        super().__init__()
        # Total number of experts.
        self.n_experts = cfg.n_experts
        # Experts per token.
        self.top_k = cfg.top_k
        # Capacity multiplier.
        self.capacity_factor = cfg.capacity_factor
        # The router: maps each token vector to one score per expert.
        self.router = nn.Linear(cfg.dim, cfg.n_experts, bias=False)
        # The experts, each with its own weights.
        self.experts = nn.ModuleList(
            _Expert(cfg.dim, cfg.ffn_hidden) for _ in range(cfg.n_experts)
        )
        # The load-balancing loss from the most recent forward pass. Read it with aux_loss().
        self.last_aux = torch.zeros(())
        # Fraction of routing slots dropped by the capacity limit, from the most recent forward pass.
        self.last_dropped = 0.0
        # Fraction of routing slots sent to each expert, from the most recent forward pass.
        self.last_load = torch.zeros(cfg.n_experts)

    # Routes each token to its top-k experts and combines their outputs.
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Read the batch, sequence length, and model width.
        B, T, D = x.shape
        # Flatten the batch and sequence, so each token is one row: shape (N, D).
        flat = x.reshape(-1, D)
        # Number of tokens in this batch.
        N = flat.shape[0]
        # Shorthands for the number of experts and the top-k.
        E, K = self.n_experts, self.top_k

        # Router scores for every token, then softmax in fp32 for numerical stability. Shape (N, E).
        probs = F.softmax(self.router(flat).float(), dim=-1)
        # Keep the K largest probabilities per token, and which experts they belong to. Shape (N, K).
        top_p, top_i = probs.topk(K, dim=-1)
        # Renormalize the kept probabilities, so each token's K weights sum to 1.
        weights = top_p / top_p.sum(dim=-1, keepdim=True)

        # Count how many routing slots each expert received, before any dropping.
        counts = torch.bincount(top_i.reshape(-1), minlength=E).float()
        # f_e = share of all routing slots sent to expert e. Total N × K slots, so the shares sum to 1.
        f = counts / (N * K)
        # P_e = mean router probability for expert e over all tokens.
        P = probs.mean(dim=0)
        # Load-balancing loss: E × Σ f_e × P_e. Equals 1.0 when routing is uniform.
        self.last_aux = E * torch.sum(f * P)
        # Store the load for logging, without tracking gradients.
        self.last_load = f.detach()

        # Maximum number of slots any single expert may process.
        capacity = math.ceil(self.capacity_factor * K * N / E)
        # Output buffer, one row per token, filled in by the experts.
        out = torch.zeros_like(flat)
        # Count of slots dropped because an expert was full.
        dropped = 0
        # Process one expert at a time, so each expert runs on one batch of its tokens.
        for e in range(E):
            # Find the (token, slot) pairs that chose expert e.
            token_idx, slot = (top_i == e).nonzero(as_tuple=True)
            # If the expert is over capacity, keep the first `capacity` pairs and drop the rest.
            if token_idx.numel() > capacity:
                dropped += token_idx.numel() - capacity
                token_idx, slot = token_idx[:capacity], slot[:capacity]
            # Skip experts that received no tokens.
            if token_idx.numel() == 0:
                continue
            # Run expert e on its tokens only.
            y = self.experts[e](flat[token_idx])
            # The mixing weight for each of those (token, slot) pairs, shaped to broadcast over the width.
            w = weights[token_idx, slot].unsqueeze(-1)
            # Add the weighted expert output into each token's row. Cast to the buffer's dtype first.
            out.index_add_(0, token_idx, (y * w).to(out.dtype))

        # Fraction of all routing slots that were dropped, for logging.
        self.last_dropped = dropped / (N * K)
        # Restore the original (batch, sequence, width) shape.
        return out.view(B, T, D)
        