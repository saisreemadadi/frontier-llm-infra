# Helpers for data-parallel training with DistributedDataParallel (DDP).
"""DDP setup, model wrapping, and a worker that checks gradient equivalence across processes."""

# Lets type hints be written without quotes.
from __future__ import annotations

# Operating-system functions, used to set environment variables.
import os
# Network sockets, used to find a free port.
import socket

# The core tensor library.
import torch
# Functions for process groups and collective operations such as all-reduce.
import torch.distributed as dist
# Functional helpers, used for the loss.
import torch.nn.functional as F
# The wrapper that averages gradients across processes after backward.
from torch.nn.parallel import DistributedDataParallel as DDP

# The config class, used to rebuild the config inside each process.
from frontier_llm.common.config import MiniGPTConfig
# The model that gets wrapped.
from frontier_llm.model.transformer import MiniGPT


# Asks the operating system for an unused TCP port, so that parallel runs don't collide.
def free_port() -> int:
    # Open a socket on port 0, which tells the operating system to pick any free port.
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        # Read back the port that was chosen.
        return s.getsockname()[1]


# Connects this process to the group of processes that will share gradients.
def setup(rank: int, world_size: int, port: int, backend: str) -> None:
    # The address where the first process listens for the others to connect.
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    # The port that the processes use to find each other.
    os.environ["MASTER_PORT"] = str(port)
    # Join the process group. Each process gets a rank (its ID) and the total world size.
    dist.init_process_group(backend=backend, rank=rank, world_size=world_size)
    # NCCL is for GPUs, so bind this process to its own GPU.
    if backend == "nccl":
        torch.cuda.set_device(rank)


# Leaves the process group, if one was created.
def cleanup() -> None:
    # Only destroy the group if it exists, so this is safe to call twice.
    if dist.is_initialized():
        dist.destroy_process_group()


# Builds the model on a device and wraps it in DDP.
def build_ddp_model(cfg: MiniGPTConfig, device: torch.device) -> DDP:
    # Create the model and move it to this process's device.
    model = MiniGPT(cfg).to(device)
    # On a GPU, DDP needs to know which device this process uses. On CPU, pass nothing.
    device_ids = [device.index] if device.type == "cuda" else None
    # Wrap the model. DDP copies rank 0's weights to every process and averages gradients after each backward pass.
    return DDP(model, device_ids=device_ids)


# A worker that runs on one process. It computes gradients on its share of the data and saves rank 0's averaged gradients.
def grad_equivalence_worker(
    rank: int,
    world_size: int,
    port: int,
    backend: str,
    cfg_dict: dict,
    x_all: torch.Tensor,
    y_all: torch.Tensor,
    out_path: str,
) -> None:
    # Join the process group.
    setup(rank, world_size, port, backend)
    # This test runs on CPU, so the device is always the CPU.
    device = torch.device("cpu")
    # Rebuild the config from the dictionary passed in.
    cfg = MiniGPTConfig(**cfg_dict)
    # Fix the seed so every process builds the same starting weights.
    torch.manual_seed(0)
    # Build the DDP model.
    model = build_ddp_model(cfg, device)
    # How many examples each process gets. With N processes, each gets 1/N of the batch.
    per = x_all.shape[0] // world_size
    # This process's slice of the inputs, from rank * per to (rank + 1) * per.
    x = x_all[rank * per : (rank + 1) * per].to(device)
    # This process's slice of the targets.
    y = y_all[rank * per : (rank + 1) * per].to(device)
    # Forward pass and mean loss over this process's tokens.
    loss = F.cross_entropy(model(x).view(-1, cfg.vocab_size), y.view(-1))
    # Backward pass. DDP averages the gradients across processes as part of this call.
    loss.backward()
    # Only rank 0 saves, to avoid every process writing the same file.
    if rank == 0:
        # Read parameter names from the unwrapped model, so the keys have no "module." prefix.
        # The gradients are the same objects that DDP averaged, so nothing else changes.
        grads = {n: p.grad.detach().clone() for n, p in model.module.named_parameters()}
        # Save the dictionary of gradients to the output file.
        torch.save(grads, out_path)
    # Leave the process group.
    cleanup()
