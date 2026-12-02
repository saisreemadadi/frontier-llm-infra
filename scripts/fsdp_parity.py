# Runs DDP and FSDP training on identical batches and reports the gaps and the per-rank parameter counts.
"""FSDP vs DDP parity check (Day 7). Runs on CPU with gloo, or on GPUs with nccl."""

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

# The config class and loader.
from frontier_llm.common.config import MiniGPTConfig, load_config
# The helper that finds a free port.
from frontier_llm.distributed.ddp import free_port
# The worker that runs both modes.
from frontier_llm.distributed.fsdp import fsdp_parity_worker
# The Day 2 parameter-count formula.
from frontier_llm.training.memory import count_params


# Parses arguments, runs the parity worker, and prints the comparison.
def main() -> int:
    # Creates the argument parser.
    parser = argparse.ArgumentParser(description="FSDP vs DDP parity")
    # Number of processes. Use 2 on a laptop; on Colab, 1 is the only option.
    parser.add_argument("--world-size", type=int, default=2)
    # gloo for CPU, nccl for GPUs.
    parser.add_argument("--backend", default="gloo", choices=["gloo", "nccl"])
    # Training steps for each mode.
    parser.add_argument("--steps", type=int, default=10)
    # Learning rate.
    parser.add_argument("--lr", type=float, default=1e-2)
    # Model config file.
    parser.add_argument("--config", default="configs/model/mini_gpt_test.yaml")
    # Where rank 0 saves the results.
    parser.add_argument("--out", default="runs/parity.pt")
    # Reads the arguments.
    args = parser.parse_args()

    # FSDP does not run on CPU, so fail early with a clear message instead of a deep traceback.
    if args.backend == "gloo":
        raise SystemExit("FSDP needs CUDA. Run with --backend nccl on a GPU machine.")

    # Load the config, with a 50-token vocabulary.
    cfg = load_config(args.config, MiniGPTConfig).model_copy(update={"vocab_size": 50})
    # Fixed inputs, the same for every run.
    torch.manual_seed(1)
    x = torch.randint(0, 50, (16, 16))
    y = torch.randint(0, 50, (16, 16))
    # Create the output folder if needed.
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    # Start the processes.
    mp.spawn(
        fsdp_parity_worker,
        args=(
            args.world_size,
            free_port(),
            args.backend,
            cfg.model_dump(),
            x,
            y,
            args.steps,
            args.lr,
            str(out),
        ),
        nprocs=args.world_size,
        join=True,
    )
    # Load the results from rank 0.
    r = torch.load(out)
    ddp, fsdp = r["ddp"], r["fsdp"]

    # The largest loss difference at any step.
    loss_gap = max(abs(a - b) for a, b in zip(ddp["losses"], fsdp["losses"]))
    # The largest weight difference across every tensor.
    weight_gap = max(
        (ddp["weights"][k] - fsdp["weights"][k]).abs().max().item() for k in ddp["weights"]
    )

    # Print the summary.
    print(f"world size: {args.world_size}, backend: {args.backend}, steps: {args.steps}")
    print(f"DDP:  final loss {ddp['losses'][-1]:.4f}, parameters per rank {ddp['local_numel']:,}")
    print(f"FSDP: final loss {fsdp['losses'][-1]:.4f}, parameters per rank {fsdp['local_numel']:,}")
    print(f"max loss gap over steps:      {loss_gap:.2e}")
    print(f"max weight gap after training: {weight_gap:.2e}")
    print(f"formula parameter count (Day 2): {count_params(cfg):,}")
    # Return 0 for success.
    return 0


# Run main only when this file is executed directly. Required on Windows for mp.spawn.
if __name__ == "__main__":
    # Pass main's return value to the operating system as the exit code.
    raise SystemExit(main())
