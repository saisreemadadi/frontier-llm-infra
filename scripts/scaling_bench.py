# Measures training throughput for data-parallel Mini-GPT training at a given world size.
"""Weak-scaling benchmark: fixed batch per GPU, tokens per second per world size (Day 11)."""

# Lets type hints be written without quotes.
from __future__ import annotations

# Reads command-line options.
import argparse
# Writes the result file.
import json
# Reads LOCAL_RANK, which torchrun sets for each process.
import os
# Measures wall-clock time for the timed steps.
import time
# Handles file paths.
from pathlib import Path

# The core tensor library.
import torch
# Distributed operations: process group, barrier, and reduction.
import torch.distributed as dist
# Functional helpers, used for the loss.
import torch.nn.functional as F

# The config class and loader.
from frontier_llm.common.config import MiniGPTConfig, load_config
# Builds the model wrapped in DDP, with each rank holding a full replica.
from frontier_llm.distributed.ddp import build_ddp_model


# Runs warmup and timed steps, then writes one JSON file with throughput for this world size.
def main() -> int:
    # Create the argument parser.
    parser = argparse.ArgumentParser(description="Data-parallel throughput benchmark")
    # Model config. The base config is about 100M parameters.
    parser.add_argument("--config", default="configs/model/mini_gpt_base.yaml")
    # Sequences per GPU per step. Kept fixed, so the total batch grows with the GPU count.
    parser.add_argument("--batch", type=int, default=4)
    # Tokens per sequence.
    parser.add_argument("--seq", type=int, default=512)
    # Steps that run before timing, to set up memory and communication channels.
    parser.add_argument("--warmup", type=int, default=3)
    # Steps that are timed.
    parser.add_argument("--steps", type=int, default=10)
    # Where rank 0 writes the result.
    parser.add_argument("--out", default="runs/scaling.json")
    # Read the arguments.
    args = parser.parse_args()

    # Join the process group, with NCCL for GPUs.
    dist.init_process_group("nccl")
    # Bind this process to its own GPU.
    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    # Total number of GPUs, and this process's rank.
    world = dist.get_world_size()
    rank = dist.get_rank()

    # Load and validate the config.
    cfg = load_config(args.config, MiniGPTConfig)
    # Same seed everywhere, so every rank starts from identical weights.
    torch.manual_seed(0)
    # Build the DDP model on this GPU.
    model = build_ddp_model(cfg, device)
    # Fused AdamW runs as one GPU kernel, which is closer to production settings.
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.0, fused=True)
    # Loss scaler for fp16 autocast, which the T4 supports.
    scaler = torch.amp.GradScaler("cuda")
    # Random input tokens. Throughput does not depend on the token values.
    x = torch.randint(0, cfg.vocab_size, (args.batch, args.seq), device=device)
    # Random targets with the same shape.
    y = torch.randint(0, cfg.vocab_size, (args.batch, args.seq), device=device)

    # One complete training step: forward, loss, backward with gradient all-reduce, and update.
    def step() -> None:
        # Run the forward pass in fp16.
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(x)
        # Compute the loss in fp32, which cross-entropy needs.
        loss = F.cross_entropy(logits.float().view(-1, cfg.vocab_size), y.view(-1))
        # Clear last step's gradients.
        opt.zero_grad(set_to_none=True)
        # Backward pass. DDP all-reduces gradients here, overlapped with compute.
        scaler.scale(loss).backward()
        # Update the weights, unless the scaler found an overflow.
        scaler.step(opt)
        # Adjust the loss scale for the next step.
        scaler.update()

    # Warmup steps, not timed.
    for _ in range(args.warmup):
        step()
    # Wait for this GPU to finish, and for all ranks to reach the same point.
    torch.cuda.synchronize()
    dist.barrier()
    # Clear the peak-memory counter, so the reading covers only the timed steps.
    torch.cuda.reset_peak_memory_stats()

    # Start the clock after the barrier, so waiting for other ranks is not counted twice.
    t0 = time.perf_counter()
    # Timed steps.
    for _ in range(args.steps):
        step()
    # Wait for the last step's GPU work before stopping the clock.
    torch.cuda.synchronize()
    # Store this rank's elapsed time as a tensor, so it can be reduced across ranks.
    elapsed = torch.tensor(time.perf_counter() - t0, device=device)
    # The slowest rank sets the pace of a synchronous step, so take the maximum.
    dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
    secs = elapsed.item()

    # Tokens processed by all GPUs together during the timed steps.
    tokens = world * args.batch * args.seq * args.steps
    # Throughput in tokens per second.
    tps = tokens / secs
    # Peak memory on this rank, in MiB.
    peak_mb = torch.cuda.max_memory_allocated() / 2**20

    # Only rank 0 writes the file and prints the summary.
    if rank == 0:
        result = {
            "world": world,
            "batch_per_gpu": args.batch,
            "seq": args.seq,
            "steps": args.steps,
            "seconds": round(secs, 4),
            "step_ms": round(secs / args.steps * 1000, 2),
            "tokens_per_s": round(tps, 1),
            "peak_mb_rank0": round(peak_mb, 1),
            "gpu": torch.cuda.get_device_name(local),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
        }
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, indent=2))
        print(json.dumps(result, indent=2))

    # Leave the process group cleanly.
    dist.destroy_process_group()
    return 0


# Run main only when this file is executed directly, as torchrun does.
if __name__ == "__main__":
    # Pass the return value to the operating system as the exit code.
    raise SystemExit(main())
    