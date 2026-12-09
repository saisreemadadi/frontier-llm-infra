# Measures NCCL AllReduce, ReduceScatter, and AllGather on one buffer size, and reports bus bandwidth for each.
"""Collective benchmark (Day 12): the three collectives behind data, tensor, and sharded training."""

# Lets type hints be written without quotes.
from __future__ import annotations

# Reads command-line options.
import argparse
# Writes the result file.
import json
# Reads LOCAL_RANK, which torchrun sets, and the NCCL settings.
import os
# Measures elapsed time.
import time
# Handles file paths.
from pathlib import Path

# The core tensor library.
import torch
# Distributed operations and collectives.
import torch.distributed as dist

# The op names and the bandwidth conversion.
from frontier_llm.distributed.collectives import OPS, bus_bandwidth_GBps

# Number of fp32 elements in the base model's gradients: the buffer used on Days 5 and 10.
BASE_ELEMENTS = 100_092_672


# Times one collective. Runs warmup calls, then iters calls between synchronized points, and returns the slowest rank's average.
def time_op(fn, iters: int, warmup: int) -> float:
    # Warmup calls set up NCCL channels, so they are not timed.
    for _ in range(warmup):
        fn()
    # Wait for this GPU to finish, and for every rank to arrive, so all ranks start together.
    torch.cuda.synchronize()
    dist.barrier()
    # Start the clock.
    t0 = time.perf_counter()
    # Run the collective the requested number of times.
    for _ in range(iters):
        fn()
    # Wait for the last call's GPU work to finish before stopping the clock.
    torch.cuda.synchronize()
    # This rank's average seconds per call, held as a tensor so it can be reduced across ranks.
    per_call = torch.tensor((time.perf_counter() - t0) / iters, device="cuda")
    # A synchronized collective finishes when its slowest rank does, so keep the maximum.
    dist.all_reduce(per_call, op=dist.ReduceOp.MAX)
    # Return the value as a plain number.
    return per_call.item()


# Parses arguments, times each collective, and writes one JSON file from rank 0.
def main() -> int:
    # Create the argument parser.
    parser = argparse.ArgumentParser(description="NCCL collective bus bandwidth")
    # Number of fp32 elements in the buffer. Must divide evenly by the GPU count.
    parser.add_argument("--elements", type=int, default=BASE_ELEMENTS)
    # Timed calls per collective.
    parser.add_argument("--iters", type=int, default=10)
    # Untimed warmup calls per collective.
    parser.add_argument("--warmup", type=int, default=3)
    # Where rank 0 writes the result.
    parser.add_argument("--out", default="runs/collectives.json")
    # Read the arguments.
    args = parser.parse_args()

    # Join the process group, using NCCL for GPUs.
    dist.init_process_group("nccl")
    # Bind this process to its own GPU.
    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    # Total number of GPUs, and this process's rank.
    world = dist.get_world_size()
    rank = dist.get_rank()

    # The buffer must split evenly into one shard per GPU.
    n = args.elements
    if n % world != 0:
        raise SystemExit(f"elements {n} must divide by world size {world}")
    # Total buffer size in bytes, for fp32 (4 bytes per element).
    size_bytes = n * 4

    # AllReduce works on the full buffer. Its values grow by a factor of world on each call, which stays within fp32 range for these iteration counts.
    full = torch.ones(n, device="cuda")
    # ReduceScatter input is the full buffer. Each GPU receives one summed shard.
    rs_in = torch.ones(n, device="cuda")
    rs_out = torch.empty(n // world, device="cuda")
    # AllGather input is one shard. Each GPU receives the whole buffer back.
    ag_in = torch.ones(n // world, device="cuda")
    ag_out = torch.empty(n, device="cuda")

    # The call for each collective, with its buffers fixed in advance so timing covers only communication.
    calls = {
        "allreduce": lambda: dist.all_reduce(full),
        "reducescatter": lambda: dist.reduce_scatter_tensor(rs_out, rs_in),
        "allgather": lambda: dist.all_gather_into_tensor(ag_out, ag_in),
    }

    # Time each collective and convert its time to bus bandwidth.
    results: dict[str, dict[str, float]] = {}
    for op in OPS:
        # Seconds per call, slowest rank.
        secs = time_op(calls[op], args.iters, args.warmup)
        # Store the milliseconds and the bus bandwidth.
        results[op] = {
            "ms": round(secs * 1000, 2),
            "busbw_GBps": round(bus_bandwidth_GBps(op, world, size_bytes, secs), 2),
        }
        # Print one line per collective from rank 0.
        if rank == 0:
            print(f"{op:<14} {results[op]['ms']:>9.2f} ms  {results[op]['busbw_GBps']:>7.2f} GB/s bus")

    # Write the file from rank 0 only.
    if rank == 0:
        report = {
            "world": world,
            "elements": n,
            "size_MB": round(size_bytes / 1e6, 1),
            "ops": results,
            # ReduceScatter followed by AllGather should match AllReduce. This shows whether that identity holds on this link.
            "rs_plus_ag_ms": round(results["reducescatter"]["ms"] + results["allgather"]["ms"], 2),
            # The NCCL peer-to-peer setting used for this run, which changes the transport.
            "nccl_p2p_disable": os.environ.get("NCCL_P2P_DISABLE", "0"),
            "gpu": torch.cuda.get_device_name(local),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
        }
        # Create the output folder and write the JSON.
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2))

    # Leave the process group cleanly.
    dist.destroy_process_group()
    return 0


# Run main only when this file is executed directly, as torchrun does.
if __name__ == "__main__":
    # Pass the return value to the operating system as the exit code.
    raise SystemExit(main())
    