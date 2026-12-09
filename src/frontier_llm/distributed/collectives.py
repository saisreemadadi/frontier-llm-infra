# Bus-bandwidth conventions for NCCL collectives, the same ones nccl-tests uses.
"""Traffic per GPU and bus bandwidth for AllReduce, ReduceScatter, and AllGather."""

# Lets type hints be written without quotes.
from __future__ import annotations

# The three collectives this study measures.
OPS = ("allreduce", "reducescatter", "allgather")


# Returns the bus-bandwidth factor for one collective over n GPUs.
# Bytes each GPU moves = factor × S, where S is the total buffer size in bytes.
def busbw_factor(op: str, n: int) -> float:
    # A collective needs at least one GPU.
    if n < 1:
        raise ValueError("n must be at least 1")
    # An unknown name is a bug in the caller, so fail loudly.
    if op not in OPS:
        raise ValueError(f"unknown op {op!r}")
    # One GPU has no peers, so no bytes move.
    if n == 1:
        return 0.0
    # AllReduce is ReduceScatter followed by AllGather, so it moves twice as much.
    if op == "allreduce":
        return 2 * (n - 1) / n
    # ReduceScatter and AllGather each move (n-1)/n of the buffer per GPU.
    return (n - 1) / n


# Converts a measured time into bus bandwidth, in GB/s.
def bus_bandwidth_GBps(op: str, n: int, size_bytes: float, seconds: float) -> float:
    # Bus bandwidth is bytes moved per GPU per second.
    return busbw_factor(op, n) * size_bytes / seconds / 1e9
    