# Runs the tensor-parallel check on 2 processes and prints the largest difference for each quantity.
"""Tensor-parallel parity report (Day 8)."""

# Lets type hints be written without quotes.
from __future__ import annotations

# Reads command-line options.
import argparse
# Handles file paths.
from pathlib import Path

# The tensor library.
import torch
# Starts one process per rank.
import torch.multiprocessing as mp

# Config class and loader.
from frontier_llm.common.config import MiniGPTConfig, load_config
# Port finder and the worker that runs the check.
from frontier_llm.distributed.ddp import free_port
from frontier_llm.distributed.tensor_parallel_worker import tp_worker


# Parses arguments, runs the check, and prints the results.
def main() -> int:
    # Create the argument parser.
    parser = argparse.ArgumentParser(description="Tensor-parallel parity report")
    # Number of ranks. Each rank holds 1/N of every block's weights.
    parser.add_argument("--world-size", type=int, default=2)
    # gloo for CPU, nccl for GPUs.
    parser.add_argument("--backend", default="gloo", choices=["gloo", "nccl"])
    # Model config file.
    parser.add_argument("--config", default="configs/model/mini_gpt_test.yaml")
    # Where the per-rank results are saved.
    parser.add_argument("--out", default="runs/tp_check.pt")
    # Read the arguments.
    args = parser.parse_args()

    # Load the config.
    cfg = load_config(args.config, MiniGPTConfig)
    # Fixed input, the same for every run.
    torch.manual_seed(2)
    x_full = torch.randn(2, 8, cfg.dim)
    # Create the output folder.
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    # Start the processes.
    mp.spawn(
        tp_worker,
        args=(args.world_size, free_port(), args.backend, cfg.model_dump(), x_full, str(out)),
        nprocs=args.world_size,
        join=True,
    )

    # Print one line per rank and block.
    for rank in range(args.world_size):
        r = torch.load(f"{out}.{rank}")
        for block, diffs in r.items():
            # Format each quantity as a number in scientific notation.
            fields = "  ".join(f"{k}={v:.2e}" for k, v in diffs.items())
            print(f"rank {rank} {block:<5} {fields}")
    # Return 0 for success.
    return 0


# Run main only when this file is executed directly. Required on Windows for mp.spawn.
if __name__ == "__main__":
    # Pass the return value to the operating system as the exit code.
    raise SystemExit(main())
    