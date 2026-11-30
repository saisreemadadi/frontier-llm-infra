# Trains Mini-GPT with DDP across several processes, one process per GPU (or per CPU process with gloo).
"""Data-parallel training of Mini-GPT with DistributedDataParallel."""

# Lets type hints be written without quotes.
from __future__ import annotations

# Reads command-line options such as --world-size and --steps.
import argparse
# Handles file paths.
from pathlib import Path

# The core tensor library.
import torch
# Distributed operations, used for averaging the logged loss across processes.
import torch.distributed as dist
# Starts one process per rank.
import torch.multiprocessing as mp
# Functional helpers, used for the loss.
import torch.nn.functional as F
# Batches a dataset of windows.
from torch.utils.data import DataLoader, TensorDataset
# Splits the dataset so each process gets its own, non-overlapping share.
from torch.utils.data.distributed import DistributedSampler

# The config class and loader.
from frontier_llm.common.config import MiniGPTConfig, load_config
# The JSON logger.
from frontier_llm.common.jsonlog import get_logger
# The DDP helpers from the package.
from frontier_llm.distributed.ddp import build_ddp_model, cleanup, free_port, setup
# Turns text into character ids.
from frontier_llm.training.mixed import build_char_data

# Training text: three sentences repeated, the same family as the earlier experiments.
CORPUS = (
    "The GPU does the math. Weights live in memory. "
    "Mixed precision saves memory and time. "
) * 50


# Turns the id sequence into (input, target) windows. Each window starts at a different position.
def make_windows(data: torch.Tensor, seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
    # Number of valid starting positions. The last window needs seq_len + 1 ids.
    n = len(data) - seq_len - 1
    # Input windows: ids from i to i + seq_len.
    x = torch.stack([data[i : i + seq_len] for i in range(n)])
    # Target windows: the same windows shifted one step, so the target is the next character.
    y = torch.stack([data[i + 1 : i + seq_len + 1] for i in range(n)])
    return x, y


# The function each process runs. The first argument, rank, is supplied by mp.spawn.
def train_worker(
    rank: int,
    world_size: int,
    port: int,
    backend: str,
    cfg_dict: dict,
    steps: int,
    batch_size: int,
    seq_len: int,
    lr: float,
    out_path: str,
) -> None:
    # Join the process group.
    setup(rank, world_size, port, backend)
    # With NCCL, each process uses its own GPU. With gloo, all processes use the CPU.
    device = torch.device(f"cuda:{rank}") if backend == "nccl" else torch.device("cpu")
    # Create the logger. Only rank 0 writes log lines, so the output is not repeated.
    log = get_logger(run_id=f"ddp-r{rank}")
    # Build the text's id sequence, and get its vocabulary size.
    data, vocab = build_char_data(CORPUS)
    # Use the vocabulary size from the text in the model config.
    cfg = MiniGPTConfig(**cfg_dict).model_copy(update={"vocab_size": vocab})
    # Make all training windows.
    x_all, y_all = make_windows(data, seq_len)
    # Wrap the windows in a dataset that the loader can index.
    dataset = TensorDataset(x_all, y_all)
    # The sampler gives each process a different subset of indices. Every process sees its own share, and no two overlap.
    sampler = DistributedSampler(
        dataset, num_replicas=world_size, rank=rank, shuffle=True, seed=1337
    )
    # The loader batches this process's indices. drop_last avoids a smaller final batch.
    loader = DataLoader(dataset, batch_size=batch_size, sampler=sampler, drop_last=True)

    # Same seed in every process, so all processes start from the same weights.
    torch.manual_seed(1337)
    # Build the DDP model on this process's device.
    model = build_ddp_model(cfg, device)
    # The optimizer updates the weights. Every process holds the same averaged gradients, so every process makes the same update.
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)

    # Loss recorded on rank 0 at each step.
    losses: list[float] = []
    # Number of optimizer steps taken so far.
    step = 0
    # Number of full passes over the data.
    epoch = 0
    # Keep going until the requested number of steps is done.
    while step < steps:
        # Change the sampler's shuffle for this epoch. Without this, every epoch sees the same order.
        sampler.set_epoch(epoch)
        # One pass over this process's share of the data.
        for x, y in loader:
            # Move this process's batch to its device.
            x, y = x.to(device), y.to(device)
            # Forward pass.
            logits = model(x)
            # Mean cross-entropy over this process's tokens.
            loss = F.cross_entropy(logits.view(-1, vocab), y.view(-1))
            # Clear the previous gradients.
            opt.zero_grad(set_to_none=True)
            # Backward pass. DDP averages gradients across processes here.
            loss.backward()
            # Update the weights with the averaged gradients.
            opt.step()

            # Copy the loss, so averaging for logging does not change the training loss.
            avg = loss.detach().clone()
            # Sum the loss across all processes.
            dist.all_reduce(avg)
            # Divide by the number of processes to get the mean. This is for logging only.
            avg /= world_size
            # Record the averaged loss on rank 0.
            if rank == 0:
                losses.append(avg.item())
            # Log the averaged loss every 50 steps, so the curve can be checked.
            if rank == 0 and step % 50 == 0:
                log.info("step", extra={"fields": {"step": step, "loss": round(avg.item(), 4)}})
            # Count this step.
            step += 1
            # Stop as soon as the requested number of steps is reached.
            if step >= steps:
                break
        # Move on to the next epoch.
        epoch += 1

    # Only rank 0 saves the checkpoint and logs the summary.
    if rank == 0:
        # Save the wrapped model's weights, not the DDP wrapper, so the keys have no "module." prefix and load into a plain MiniGPT.
        torch.save(model.module.state_dict(), out_path)
        # Log the start, the end, and the number of processes.
        log.info(
            "ddp_done",
            extra={"fields": {
                "world_size": world_size,
                "backend": backend,
                "steps": steps,
                "initial_loss": round(losses[0], 4),
                "final_loss": round(losses[-1], 4),
            }},
        )
    # Leave the process group before the process exits.
    cleanup()


# Parses arguments and starts one process per rank.
def main() -> int:
    # Creates the argument parser.
    parser = argparse.ArgumentParser(description="DDP training of Mini-GPT")
    # Number of processes (one per GPU, or per CPU process with gloo).
    parser.add_argument("--world-size", type=int, default=2)
    # Communication backend: gloo for CPU, nccl for GPUs.
    parser.add_argument("--backend", default="gloo", choices=["gloo", "nccl"])
    # Training steps to run.
    parser.add_argument("--steps", type=int, default=100)
    # Examples per process per step. The effective batch is this times the world size.
    parser.add_argument("--batch-size", type=int, default=8)
    # Tokens per example.
    parser.add_argument("--seq-len", type=int, default=64)
    # Learning rate.
    parser.add_argument("--lr", type=float, default=3e-3)
    # Model config file.
    parser.add_argument("--config", default="configs/model/mini_gpt_test.yaml")
    # Where to save the checkpoint.
    parser.add_argument("--out", default="runs/ddp_test.pt")
    # Reads the arguments.
    args = parser.parse_args()

    # Create the output folder if needed.
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    # Load and validate the model config.
    cfg = load_config(args.config, MiniGPTConfig)
    # Start one process per rank. Each runs train_worker with its rank as the first argument.
    mp.spawn(
        train_worker,
        args=(
            args.world_size,
            free_port(),
            args.backend,
            cfg.model_dump(),
            args.steps,
            args.batch_size,
            args.seq_len,
            args.lr,
            args.out,
        ),
        nprocs=args.world_size,
        join=True,
    )
    # Return 0 for success.
    return 0


# Run main only when this file is executed directly. This guard is required for mp.spawn on Windows.
if __name__ == "__main__":
    # Pass main's return value to the operating system as the exit code.
    raise SystemExit(main())
