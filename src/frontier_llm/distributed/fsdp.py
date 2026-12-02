# FSDP (FULL_SHARD) for Mini-GPT, plus a worker that trains with DDP and FSDP on the same batches.
"""Fully Sharded Data Parallel: shard parameters, gradients, and optimizer state, one transformer block at a time."""

# Lets type hints be written without quotes.
from __future__ import annotations

# Fixes one argument of a function, used to pass the layer class to the wrap policy.
import functools

# The tensor library.
import torch
# Distributed operations, used to average the logged loss across ranks.
import torch.distributed as dist
# Functional helpers, used for the loss.
import torch.nn.functional as F
# The FSDP wrapper, its sharding-strategy enum, and the state-dict settings.
from torch.distributed.fsdp import (
    FullStateDictConfig,
    FullyShardedDataParallel as FSDP,
    ShardingStrategy,
    StateDictType,
)
# Policy that gives each module of a chosen class its own FSDP unit.
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy

# The config class, used to rebuild the config inside each process.
from frontier_llm.common.config import MiniGPTConfig
# The transformer block (one FSDP unit each) and the full model.
from frontier_llm.model.transformer import Block, MiniGPT
# Process setup and DDP wrapping, reused for the comparison.
from frontier_llm.distributed.ddp import build_ddp_model, cleanup, setup


# Wraps a model in FSDP, with FULL_SHARD and one unit per transformer block.
def wrap_fsdp(model: MiniGPT, device: torch.device) -> FSDP:
    # Build a policy that makes each Block its own unit. The unit's full parameters exist only while it runs.
    policy = functools.partial(transformer_auto_wrap_policy, transformer_layer_cls={Block})
    # On GPU, FSDP needs the device index. On CPU, pass None.
    device_id = device.index if device.type == "cuda" else None
    # FULL_SHARD shards parameters, gradients, and optimizer state (ZeRO stage 3).
    # use_orig_params=True keeps the original parameter objects, so the optimizer sees normal tensors.
    return FSDP(
        model,
        auto_wrap_policy=policy,
        sharding_strategy=ShardingStrategy.FULL_SHARD,
        device_id=device_id,
        use_orig_params=True,
    )


# The function each process runs. It trains with DDP, then with FSDP, on the same data and seed.
def fsdp_parity_worker(
    rank: int,
    world_size: int,
    port: int,
    backend: str,
    cfg_dict: dict,
    x_all: torch.Tensor,
    y_all: torch.Tensor,
    steps: int,
    lr: float,
    out_path: str,
) -> None:
    # Join the process group.
    setup(rank, world_size, port, backend)
    # One GPU per process with nccl, CPU with gloo.
    device = torch.device(f"cuda:{rank}") if backend == "nccl" else torch.device("cpu")
    # Rebuild the config inside this process.
    cfg = MiniGPTConfig(**cfg_dict)
    # Number of examples each rank gets from the fixed batch.
    per = x_all.shape[0] // world_size
    # This rank's inputs: its slice of the batch.
    x = x_all[rank * per : (rank + 1) * per].to(device)
    # This rank's targets: the same slice of the targets.
    y = y_all[rank * per : (rank + 1) * per].to(device)

    # Results for each mode, keyed by "ddp" or "fsdp".
    results: dict[str, dict] = {}
    # Run the same training twice: DDP first, then FSDP.
    for mode in ("ddp", "fsdp"):
        # Reset the seed before building, so both modes start from the same random weights.
        torch.manual_seed(0)
        if mode == "ddp":
            # DDP: a full replica on this rank.
            model = build_ddp_model(cfg, device)
        else:
            # FSDP: build the full model, then wrap it. Each rank keeps only its shard.
            model = wrap_fsdp(MiniGPT(cfg).to(device), device)

        # Count the parameter elements this rank stores. DDP stores all of them; FSDP stores about half on 2 ranks.
        local_numel = sum(p.numel() for p in model.parameters())
        # Create the optimizer after wrapping, so it holds the parameters that will be updated.
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)

        # The loss averaged across ranks, recorded at each step.
        losses: list[float] = []
        for _ in range(steps):
            # Forward pass on this rank's share. FSDP gathers each unit's parameters as it runs.
            logits = model(x)
            # Mean cross-entropy over this rank's tokens.
            loss = F.cross_entropy(logits.reshape(-1, cfg.vocab_size), y.reshape(-1))
            # Clear the previous step's gradients.
            opt.zero_grad(set_to_none=True)
            # Backward pass. DDP all-reduces gradients; FSDP reduce-scatters them. Both average across ranks.
            loss.backward()
            # Update this rank's parameters. For FSDP, this is its shard only.
            opt.step()
            # Copy the loss, then sum it across ranks. This is for logging, not training.
            avg = loss.detach().clone()
            dist.all_reduce(avg)
            # Divide by the number of ranks to get the mean.
            losses.append((avg / world_size).item())

        # Collect the final full weights, so the two modes can be compared.
        if mode == "ddp":
            # DDP keeps the full weights on every rank, so read them directly.
            state = model.module.state_dict()
        else:
            # FSDP must gather the shards. FULL_STATE_DICT returns clean key names on every rank.
            cfg_full = FullStateDictConfig(offload_to_cpu=True, rank0_only=False)
            with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, cfg_full):
                state = model.state_dict()
        # Copy each tensor to a plain CPU tensor, so the comparison does not depend on the wrapper.
        weights = {k: v.detach().clone().cpu() for k, v in state.items()}
        # Store this mode's losses, weights, and per-rank parameter count.
        results[mode] = {"losses": losses, "weights": weights, "local_numel": local_numel}

        # Free the model and optimizer before the next mode.
        del model, opt

    # Only rank 0 writes the file, so processes do not overwrite each other.
    if rank == 0:
        torch.save(results, out_path)
    # Leave the process group.
    cleanup()
    