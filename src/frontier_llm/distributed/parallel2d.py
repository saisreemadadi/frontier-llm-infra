# 2D parallelism: tensor-parallel blocks (tp group) sharded by FSDP across data-parallel replicas (dp group).
"""Builds a Mini-GPT whose blocks are tensor-parallel and whose parameters are sharded by FSDP."""

# Lets type hints be written without quotes.
from __future__ import annotations

# The core tensor library.
import torch
# Layer classes: Module and ModuleList.
import torch.nn as nn
# The 2D grid object, which names the dp and tp axes.
from torch.distributed.device_mesh import DeviceMesh
# FSDP2 entry point: shards one module's parameters across a mesh.
from torch.distributed.fsdp import fully_shard

# The config class.
from frontier_llm.common.config import MiniGPTConfig
# The tensor-parallel layers from Day 8, and the classes that read the tp_group attribute.
from frontier_llm.distributed.tensor_parallel import (
    ColumnParallelLinear,
    RowParallelLinear,
    TPAttention,
    TPMLP,
)
# The full reference model, the norm layer, and the RoPE table builder.
from frontier_llm.model.transformer import MiniGPT, RMSNorm, precompute_rope

# The layer classes whose tp_group attribute must be set.
_TP_CLASSES = (ColumnParallelLinear, RowParallelLinear, TPMLP, TPAttention)


# One transformer block: tensor-parallel attention and MLP, with replicated norms.
class TPBlock(nn.Module):
    # Builds the local shards for one rank.
    def __init__(self, cfg: MiniGPTConfig, world: int) -> None:
        # Sets up nn.Module bookkeeping.
        super().__init__()
        # Norm before attention. Replicated on every tp rank.
        self.attn_norm = RMSNorm(cfg.dim, cfg.norm_eps)
        # Attention with this rank's heads.
        self.attn = TPAttention(cfg, world)
        # Norm before the MLP. Replicated on every tp rank.
        self.mlp_norm = RMSNorm(cfg.dim, cfg.norm_eps)
        # MLP with this rank's share of the feed-forward width.
        self.mlp = TPMLP(cfg.dim, cfg.ffn_hidden // world)

    # The same residual structure as the full block.
    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        # Attention sublayer, added back to the residual stream.
        x = x + self.attn(self.attn_norm(x), cos, sin)
        # MLP sublayer, added back to the residual stream.
        return x + self.mlp(self.mlp_norm(x))

    # Builds this rank's block from the matching full reference block.
    @classmethod
    def from_reference(cls, ref, cfg: MiniGPTConfig, rank: int, world: int) -> TPBlock:
        # Build an empty local block.
        blk = cls(cfg, world)
        # Replace attention and MLP with copies of this rank's shards.
        blk.attn = TPAttention.from_reference(ref.attn, cfg, rank, world)
        blk.mlp = TPMLP.from_reference(ref.mlp, rank, world)
        # Copy the replicated norm weights exactly.
        with torch.no_grad():
            blk.attn_norm.weight.copy_(ref.attn_norm.weight)
            blk.mlp_norm.weight.copy_(ref.mlp_norm.weight)
        # Return the ready block.
        return blk


# The full model with tensor-parallel blocks. The embedding, final norm, and output head are replicated.
class TPMiniGPT(nn.Module):
    # Builds the replicated pieces and an empty block list, which from_reference fills.
    def __init__(self, cfg: MiniGPTConfig) -> None:
        # Sets up nn.Module bookkeeping.
        super().__init__()
        # Token embedding, replicated on every tp rank.
        self.embed = nn.Embedding(cfg.vocab_size, cfg.dim)
        # Blocks are added by from_reference.
        self.blocks = nn.ModuleList()
        # Final norm, replicated.
        self.norm = RMSNorm(cfg.dim, cfg.norm_eps)
        # Output head, replicated.
        self.lm_head = nn.Linear(cfg.dim, cfg.vocab_size, bias=False)
        # Tie the output head to the embedding, as the full model does.
        if cfg.tie_embeddings:
            self.lm_head.weight = self.embed.weight
        # RoPE tables, computed once and moved with the model.
        cos, sin = precompute_rope(cfg.head_dim, cfg.max_seq_len, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    # Runs the same computation as the full model, with the parallel blocks.
    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        # Look up token vectors.
        x = self.embed(idx)
        # Pass through each parallel block.
        for block in self.blocks:
            x = block(x, self.rope_cos, self.rope_sin)
        # Final norm, then scores over the vocabulary.
        return self.lm_head(self.norm(x))

    # Builds this rank's model from the full reference model.
    @classmethod
    def from_reference(cls, ref: MiniGPT, cfg: MiniGPTConfig, rank: int, world: int) -> TPMiniGPT:
        # Build on the same device as the reference.
        m = cls(cfg).to(ref.embed.weight.device)
        # Build the blocks from their reference counterparts.
        m.blocks = nn.ModuleList(
            TPBlock.from_reference(b, cfg, rank, world) for b in ref.blocks
        )
        # Copy the replicated weights exactly.
        with torch.no_grad():
            m.embed.weight.copy_(ref.embed.weight)
            m.norm.weight.copy_(ref.norm.weight)
            # If the output head is not tied, it has its own copy to copy over.
            if not cfg.tie_embeddings:
                m.lm_head.weight.copy_(ref.lm_head.weight)
        # Return the ready model.
        return m


# Tells every tensor-parallel layer which process group to use for its all-reduces.
def set_tp_group(model: nn.Module, group) -> None:
    # Visit every submodule.
    for m in model.modules():
        # Only the tensor-parallel layers need the group.
        if isinstance(m, _TP_CLASSES):
            m.tp_group = group


# Builds the 2D model: tensor-parallel within each block, then FSDP-sharded across the dp group.
def build_2d_model(ref: MiniGPT, cfg: MiniGPTConfig, mesh: DeviceMesh) -> TPMiniGPT:
    # The tensor-parallel slice of the mesh.
    tp_mesh = mesh["tp"]
    # Build this rank's tensor-parallel shard of the reference model.
    model = TPMiniGPT.from_reference(ref, cfg, tp_mesh.get_local_rank(), tp_mesh.size())
    # Point every tensor-parallel layer at the tp process group.
    set_tp_group(model, tp_mesh.get_group())
    # The data-parallel slice of the mesh.
    dp_mesh = mesh["dp"]
    # Shard each block's parameters across the dp group, one block at a time.
    for block in model.blocks:
        fully_shard(block, mesh=dp_mesh)
    # Shard whatever remains (embedding, norms, output head) across the dp group.
    fully_shard(model, mesh=dp_mesh)
    # Return the 2D model.
    return model
    