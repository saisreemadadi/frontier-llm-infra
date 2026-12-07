# Mini-GPT: a small language model with the same building blocks as Llama.
"""Mini-GPT: a small Llama-style transformer. RMSNorm, RoPE, GQA, SwiGLU, tied embeddings."""

# Lets type hints like list[int] be used without quotes in older Python versions.
from __future__ import annotations

# The core tensor library (arrays that can track gradients, and run on a GPU).
import torch
# nn provides layer classes such as Linear, Embedding, and Parameter.
import torch.nn as nn
# F provides stateless functions such as silu and scaled_dot_product_attention.
import torch.nn.functional as F
# Import the checkpoint function, which discards activations and recomputes them during backward.
from torch.utils.checkpoint import checkpoint
# Our typed config class, which holds the model's sizes (dim, n_layers, and so on).
from frontier_llm.common.config import MiniGPTConfig
# The sparse feed-forward layer, used when n_experts is above zero.
from frontier_llm.model.moe import MoEFeedForward


# RMSNorm: scales each token's vector so its size is about 1, then applies a learned gain.
class RMSNorm(nn.Module):
    # Runs once when the layer is created.
    def __init__(self, dim: int, eps: float) -> None:
        # Sets up the nn.Module bookkeeping so PyTorch can find this layer's parameters.
        super().__init__()
        # Stores the tiny constant that prevents division by zero.
        self.eps = eps
        # The learned per-dimension gain, starting at 1 so the layer does nothing extra at first.
        self.weight = nn.Parameter(torch.ones(dim))

    # Runs every time data passes through the layer.
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Convert to fp32 so the sum of squares doesn't lose precision in bf16.
        xf = x.float()
        # Compute 1 / sqrt(mean of squares + eps) for each token, then multiply the token by it.
        out = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        # Convert back to the input's dtype, then multiply by the learned gain.
        return out.type_as(x) * self.weight


# Builds the rotation tables used by RoPE (rotary position embeddings).
def precompute_rope(head_dim: int, max_len: int, theta: float) -> tuple[torch.Tensor, torch.Tensor]:
    # One rotation speed per pair of head dimensions; the speeds slow down as the index grows.
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    # Every (position, speed) pair gives an angle; the result has shape (max_len, head_dim/2).
    freqs = torch.outer(torch.arange(max_len).float(), inv_freq)  # (max_len, head_dim/2)
    # Returns the cosine and sine of every angle, as two lookup tables.
    return freqs.cos(), freqs.sin()


# Rotates queries or keys by an angle that depends on each token's position.
def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x has shape (batch, heads, seq, head_dim); cos and sin have shape (seq, head_dim/2).
    # Split each head vector into its first and second half. Each pair (x1[i], x2[i]) is a 2D point to rotate.
    x1, x2 = x.chunk(2, dim=-1)
    # Add batch and head dimensions so cos broadcasts across x, and match x's dtype.
    cos = cos[None, None].to(x.dtype)
    # Same reshaping and dtype match for sin.
    sin = sin[None, None].to(x.dtype)
    # Apply the 2D rotation to each pair, then join the two halves back into one vector.
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


# Multi-head self-attention with fewer key/value heads than query heads (GQA).
class Attention(nn.Module):
    # Builds the four projection matrices.
    def __init__(self, cfg: MiniGPTConfig) -> None:
        # Sets up nn.Module bookkeeping so PyTorch can find this layer's weights.
        super().__init__()
        # Number of query heads.
        self.n_heads = cfg.n_heads
        # Number of key/value heads. Smaller than n_heads in GQA.
        self.n_kv_heads = cfg.n_kv_heads
        # Width of each head.
        self.head_dim = cfg.head_dim
        # Checkpoint mode for this layer: "none" or "selective". The policy function sets it.
        self.ckpt_mode = "none"
        # Projects the input to queries.
        self.wq = nn.Linear(cfg.dim, cfg.n_heads * cfg.head_dim, bias=False)
        # Projects the input to keys, using the smaller number of KV heads.
        self.wk = nn.Linear(cfg.dim, cfg.n_kv_heads * cfg.head_dim, bias=False)
        # Projects the input to values, same shape as keys.
        self.wv = nn.Linear(cfg.dim, cfg.n_kv_heads * cfg.head_dim, bias=False)
        # Maps the combined head outputs back to the model width.
        self.wo = nn.Linear(cfg.n_heads * cfg.head_dim, cfg.dim, bias=False)

    # Runs only the attention math: softmax(QKᵀ)V. This is the part "selective" checkpointing recomputes.
    def _attn_core(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        # In selective mode during training, discard this output and recompute it during backward.
        if self.ckpt_mode == "selective" and self.training:
            # Run the fused attention kernel under checkpointing. use_reentrant=False avoids the silent gradient bug.
            return checkpoint(
                F.scaled_dot_product_attention, q, k, v, is_causal=True, use_reentrant=False
            )
        # Otherwise run attention normally and keep its intermediates.
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)

    # Runs attention on x, which has shape (batch, seq, dim).
    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        # Read batch size B and sequence length T from the input shape.
        B, T, _ = x.shape
        # Project to queries, split into heads, and move heads before the sequence dimension.
        q = self.wq(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        # Same steps for keys, using the KV head count.
        k = self.wk(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        # Same steps for values.
        v = self.wv(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        # Rotate queries by each token's position. cos[:T] keeps the first T positions.
        q = apply_rope(q, cos[:T], sin[:T])
        # Rotate keys the same way. Values are not rotated.
        k = apply_rope(k, cos[:T], sin[:T])
        # How many query heads share each KV head.
        rep = self.n_heads // self.n_kv_heads
        # Repeat each key head so the count matches the query heads.
        k = k.repeat_interleave(rep, dim=1)
        # Repeat each value head the same way.
        v = v.repeat_interleave(rep, dim=1)
        # Run the attention core, which may be checkpointed.
        out = self._attn_core(q, k, v)
        # Move heads next to the feature dimension and flatten them. contiguous() is needed before view().
        out = out.transpose(1, 2).contiguous().view(B, T, self.n_heads * self.head_dim)
        # Map the combined heads back to the model width.
        return self.wo(out)


# One transformer layer: attention and feed-forward, each with a residual connection.
class Block(nn.Module):
    # Builds the two norms, the attention sublayer, and the MLP sublayer.
    def __init__(self, cfg: MiniGPTConfig) -> None:
        # Sets up nn.Module bookkeeping.
        super().__init__()
        # Normalizes the input before attention (pre-norm).
        self.attn_norm = RMSNorm(cfg.dim, cfg.norm_eps)
        # The attention sublayer.
        self.attn = Attention(cfg)
        # Normalizes the input before the MLP.
        self.mlp_norm = RMSNorm(cfg.dim, cfg.norm_eps)
        # Use the sparse layer when experts are configured, otherwise the dense MLP as before.
        self.mlp = MoEFeedForward(cfg) if cfg.n_experts > 0 else MLP(cfg)
        # Checkpoint mode for the whole block: "none" or "full". The policy function sets it.
        self.ckpt_mode = "none"

    # Runs the block's math with no checkpointing logic. Full checkpointing calls this.
    def _forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        # Add the attention output to the input (residual connection).
        x = x + self.attn(self.attn_norm(x), cos, sin)
        # Add the MLP output to the result, and return it.
        return x + self.mlp(self.mlp_norm(x))

    # Runs the block, optionally under full checkpointing.
    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        # In full mode during training, discard all of this block's activations and recompute them in backward.
        if self.ckpt_mode == "full" and self.training:
            # Only x is saved. _forward runs again during backward. use_reentrant=False is the safe setting.
            return checkpoint(self._forward, x, cos, sin, use_reentrant=False)
        # Otherwise run the block normally.
        return self._forward(x, cos, sin)

# Feed-forward block using SwiGLU, a gated activation.
class MLP(nn.Module):
    # Doc line describing the formula this block computes.
    """SwiGLU: down(silu(gate(x)) * up(x))."""

    # Builds the three weight matrices.
    def __init__(self, cfg: MiniGPTConfig) -> None:
        # Sets up nn.Module bookkeeping.
        super().__init__()
        # The gate matrix: decides how much of each hidden unit to let through.
        self.gate = nn.Linear(cfg.dim, cfg.ffn_hidden, bias=False)
        # The up matrix: the values that get gated.
        self.up = nn.Linear(cfg.dim, cfg.ffn_hidden, bias=False)
        # Maps the hidden width back to the model width.
        self.down = nn.Linear(cfg.ffn_hidden, cfg.dim, bias=False)

    # Runs the block on x.
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # silu(gate(x)) is the gate; multiply it by up(x); then project back down.
        return self.down(F.silu(self.gate(x)) * self.up(x))




# The full language model: token embeddings, a stack of blocks, and an output head.
class MiniGPT(nn.Module):
    # Builds every part of the model.
    def __init__(self, cfg: MiniGPTConfig) -> None:
        # Sets up nn.Module bookkeeping.
        super().__init__()
        # Keeps the config so other code can read the model's sizes.
        self.cfg = cfg
        # Turns each token id into a vector of size dim.
        self.embed = nn.Embedding(cfg.vocab_size, cfg.dim)
        # The stack of transformer layers, stored in a list that PyTorch tracks.
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
        # The final normalization, applied before the output head.
        self.norm = RMSNorm(cfg.dim, cfg.norm_eps)
        # Turns each vector back into one score per vocabulary token (the logits).
        self.lm_head = nn.Linear(cfg.dim, cfg.vocab_size, bias=False)
        # Weight tying: the output head reuses the embedding table, so the two share memory.
        if cfg.tie_embeddings:
            self.lm_head.weight = self.embed.weight

        # Build the RoPE cos and sin tables for every position up to max_seq_len.
        cos, sin = precompute_rope(cfg.head_dim, cfg.max_seq_len, cfg.rope_theta)
        # Store the cos table as part of the model, so it moves to the GPU with it.
        # persistent=False means it is not saved in checkpoints, because it can be recomputed.
        self.register_buffer("rope_cos", cos, persistent=False)
        # Same for the sin table.
        self.register_buffer("rope_sin", sin, persistent=False)

        # Apply the weight initializer to every submodule.
        self.apply(self._init_weights)

    # Sets initial weights to small random values. This is a static method, so it needs no self.
    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        # Only touch linear and embedding layers. Other layers keep their defaults.
        if isinstance(m, (nn.Linear, nn.Embedding)):
            # Draw weights from a normal distribution with standard deviation 0.02.
            nn.init.normal_(m.weight, std=0.02)

    # Computes next-token scores for every position in idx.
    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        # Look up the vector for each token id. Shape: (batch, seq, dim).
        x = self.embed(idx)
        # Pass the vectors through each transformer layer in turn.
        for block in self.blocks:
            x = block(x, self.rope_cos, self.rope_sin)
        # Normalize once more, then compute one score per vocabulary token at each position.
        return self.lm_head(self.norm(x))
    
        # Adds up the load-balancing loss from every MoE layer. Returns zero for a dense model.
    def aux_loss(self) -> torch.Tensor:
        # Start from zero, on the same device as the weights.
        total = self.embed.weight.new_zeros(())
        # Visit every block.
        for block in self.blocks:
            # Add the loss from this block, if its feed-forward layer is a MoE layer.
            if isinstance(block.mlp, MoEFeedForward):
                total = total + block.mlp.last_aux
        # Return the sum across all MoE layers.
        return total
        