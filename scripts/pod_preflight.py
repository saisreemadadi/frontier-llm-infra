# Pod preflight: confirms the GPUs and measures all-reduce time for the base model's gradient size.
"""Measures real all-reduce bandwidth on this pod, to compare with the Day 5 formula."""

# Lets type hints be written without quotes.
from __future__ import annotations

# Writes the report as JSON.
import json
# Reads torchrun's LOCAL_RANK.
import os
# Measures elapsed time.
import time

# The core tensor library.
import torch
# Distributed communication.
import torch.distributed as dist

# Number of parameters in the base model, which is also the number of fp32 gradient elements.
GRAD_ELEMENTS = 100_092_672


# Runs the measurement on every rank and prints one report from rank 0.
def main() -> int:
    # Join the process group with NCCL, one GPU per process.
    dist.init_process_group("nccl")
    # Bind this process to its GPU.
    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    # Total ranks and this rank's number.
    world = dist.get_world_size()
    rank = dist.get_rank()

    # A buffer the size of the base model's fp32 gradients.
    buf = torch.ones(GRAD_ELEMENTS, device=f"cuda:{local}")
    # Warmup: the first calls set up NCCL channels and are slower.
    for _ in range(3):
        dist.all_reduce(buf)
    # Wait for the GPUs to finish, and for all ranks to reach this point.
    torch.cuda.synchronize()
    dist.barrier()

    # Time ten all-reduces back to back. Values grow by a factor of world each call, which stays within fp32 range.
    iters = 10
    t0 = time.perf_counter()
    for _ in range(iters):
        dist.all_reduce(buf)
    # Wait for the last all-reduce to finish before stopping the clock.
    torch.cuda.synchronize()
    seconds = (time.perf_counter() - t0) / iters

    # Size of the gradient buffer in bytes (4 bytes per fp32 element).
    size_bytes = GRAD_ELEMENTS * 4
    # Bytes each GPU sends in one ring all-reduce, from the Day 5 formula: 2(N-1)/N × S.
    traffic = 2 * (world - 1) / world * size_bytes

    # Rank 0 prints the report.
    if rank == 0:
        report = {
            "gpu": torch.cuda.get_device_name(0),
            "world": world,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "all_reduce_ms": round(seconds * 1000, 2),
            # Bus bandwidth: bytes each GPU moves per second, the standard NCCL measure.
            "bus_bandwidth_GBps": round(traffic / seconds / 1e9, 2),
            # The Day 5 prediction at the 12 GB/s example link, for comparison.
            "predicted_ms_at_12GBps": round(traffic / 12e9 * 1000, 2),
        }
        print(json.dumps(report, indent=2))
    # Leave the process group cleanly.
    dist.destroy_process_group()
    return 0


# Run main only when this file is executed directly, as torchrun does.
if __name__ == "__main__":
    # Pass the return value to the operating system as the exit code.
    raise SystemExit(main())
    