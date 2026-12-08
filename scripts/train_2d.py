# Trains the 2D model (tensor parallel x FSDP) and an unsharded reference on the same batches, then compares losses.
"""2D parallelism check. Launch with torchrun, for example: torchrun --standalone --nproc_per_node=4 scripts/train_2d.py --tp 2"""

# Lets type hints be written without quotes.
from __future__ import annotations

# Reads command-line options.
import argparse
# Makes a deep copy of the reference model, so it can be trained separately.
import copy
# Writes the results file.
import json
# Reads environment variables that torchrun sets, such as LOCAL_RANK.
import os
# Handles file paths.
from pathlib import Path

# The core tensor library.
import torch
# Distributed communication.
import torch.distributed as dist
# Functional helpers, used for the loss.
import torch.nn.functional as F
# Creates the 2D grid of ranks, named by axis.
from torch.distributed.device_mesh import init_device_mesh
# The sharded-parameter type that FSDP uses. Used to count local shard sizes.
from torch.distributed.tensor import DTensor

# The config class and loader.
from frontier_llm.common.config import MiniGPTConfig, load_config
# The builder for the 2D model.
from frontier_llm.distributed.parallel2d import build_2d_model
# The full, unsharded model.
from frontier_llm.model.transformer import MiniGPT


# Parses arguments, runs both trainings, and writes the comparison.
def main() -> int:
    # Create the argument parser.
    parser = argparse.ArgumentParser(description="2D parallel parity check")
    # Tensor-parallel width. The data-parallel width is the world size divided by this.
    parser.add_argument("--tp", type=int, default=2)
    # Training steps.
    parser.add_argument("--steps", type=int, default=5)
    # Total sequences per step, split across data-parallel ranks.
    parser.add_argument("--batch", type=int, default=16)
    # Tokens per sequence.
    parser.add_argument("--seq", type=int, default=16)
    # Learning rate.
    parser.add_argument("--lr", type=float, default=1e-2)
    # Model config file.
    parser.add_argument("--config", default="configs/model/mini_gpt_test.yaml")
    # Where rank 0 writes the results.
    parser.add_argument("--out", default="runs/2d.json")
    # Read the arguments.
    args = parser.parse_args()

    # Join the process group. NCCL uses one GPU per process.
    dist.init_process_group("nccl")
    # Each process knows its GPU index from torchrun.
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    # Total processes, and this process's global rank.
    world = dist.get_world_size()
    rank = dist.get_rank()

    # The grid needs world = dp × tp, so the tp width must divide the world size.
    if world % args.tp != 0:
        raise SystemExit(f"world size {world} is not divisible by tp {args.tp}")
    dp = world // args.tp
    # Build the 2D grid, with axis names dp and tp.
    mesh = init_device_mesh("cuda", (dp, args.tp), mesh_dim_names=("dp", "tp"))
    # This process's position along the data-parallel axis.
    dp_rank = mesh["dp"].get_local_rank()

    # Load the config, using a 50-token vocabulary for the test model.
    cfg = load_config(args.config, MiniGPTConfig).model_copy(update={"vocab_size": 50})
    # The batch must split evenly across data-parallel ranks.
    if args.batch % dp != 0:
        raise SystemExit(f"batch {args.batch} is not divisible by dp {dp}")
    # Heads and the feed-forward width must split evenly across tensor-parallel ranks.
    if cfg.n_heads % args.tp or cfg.n_kv_heads % args.tp or cfg.ffn_hidden % args.tp:
        raise SystemExit("heads and ffn width must be divisible by tp")

    # Same seed on every rank, so every rank builds the identical reference model.
    torch.manual_seed(0)
    ref = MiniGPT(cfg).to(device)
    # A separate copy of the reference, trained on its own as the ground truth.
    ref_train = copy.deepcopy(ref)
    # The sharded 2D model, built from the same reference weights.
    model = build_2d_model(ref, cfg, mesh)
    # Optimizers for both. AdamW is applied elementwise, so sharding does not change its result.
    ref_opt = torch.optim.AdamW(ref_train.parameters(), lr=args.lr, weight_decay=0.0)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)

    # Fixed batch, the same on every rank.
    torch.manual_seed(1)
    x_all = torch.randint(0, cfg.vocab_size, (args.batch, args.seq), device=device)
    y_all = torch.randint(0, cfg.vocab_size, (args.batch, args.seq), device=device)
    # Each data-parallel rank takes its own slice. Ranks in one tp group take the same slice.
    per = args.batch // dp
    x = x_all[dp_rank * per : (dp_rank + 1) * per]
    y = y_all[dp_rank * per : (dp_rank + 1) * per]

    # The process group for averaging logged losses across data-parallel ranks.
    dp_group = mesh["dp"].get_group()
    # Losses recorded at each step.
    losses_ref: list[float] = []
    losses_2d: list[float] = []

    # Repeat for the requested number of steps.
    for _ in range(args.steps):
        # Reference: the full batch through the unsharded model.
        ref_loss = F.cross_entropy(
            ref_train(x_all).reshape(-1, cfg.vocab_size), y_all.reshape(-1)
        )
        ref_opt.zero_grad(set_to_none=True)
        ref_loss.backward()
        ref_opt.step()
        losses_ref.append(ref_loss.item())

        # 2D model: this data-parallel rank's share of the batch.
        loss = F.cross_entropy(model(x).reshape(-1, cfg.vocab_size), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        # Backward: FSDP reduce-scatters gradients across dp, and tp all-reduces run inside the blocks.
        loss.backward()
        opt.step()
        # Average the logged loss across data-parallel ranks only. Tensor-parallel ranks already hold identical losses.
        avg = loss.detach().clone()
        dist.all_reduce(avg, group=dp_group)
        # Each dp rank's loss is a mean over its share, so the mean across dp ranks equals the full-batch mean.
        losses_2d.append((avg / dp).item())

    # Count the elements this rank stores. For a DTensor, count only the local shard.
    local = sum(
        (p.to_local() if isinstance(p, DTensor) else p).numel() for p in model.parameters()
    )
    # The full model's size, from the unsharded reference.
    total = sum(p.numel() for p in ref.parameters())

    # Only rank 0 writes the results, so the file is written once.
    if rank == 0:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({
            "world": world,
            "dp": dp,
            "tp": args.tp,
            "steps": args.steps,
            "losses_ref": losses_ref,
            "losses_2d": losses_2d,
            "local_numel": local,
            "total_numel": total,
            "max_loss_gap": max(abs(a - b) for a, b in zip(losses_2d, losses_ref)),
        }, indent=2))
        print(f"world {world} (dp {dp} x tp {args.tp}), steps {args.steps}")
        print(f"max loss gap: {max(abs(a - b) for a, b in zip(losses_2d, losses_ref)):.2e}")
        print(f"local parameters per rank: {local:,} of {total:,} ({local / total:.1%})")
    # Leave the process group cleanly.
    dist.destroy_process_group()
    return 0


# Run main only when this file is executed directly, as torchrun does.
if __name__ == "__main__":
    # Pass the return value to the operating system as the exit code.
    raise SystemExit(main())
    