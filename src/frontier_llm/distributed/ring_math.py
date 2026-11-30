# Formulas for ring all-reduce, and a simulation that checks them against real arithmetic.
"""Ring all-reduce: how much data each GPU sends, how long it takes, and a simulation that verifies the math."""

# Lets type hints be written without quotes.
from __future__ import annotations


# Returns how many bytes each GPU sends during one all-reduce of a buffer of data_bytes.
def ring_traffic_bytes_per_gpu(n_gpus: int, data_bytes: float) -> float:
    # A single GPU has no one to exchange gradients with, so it sends nothing.
    if n_gpus == 1:
        return 0.0
    # The ring needs at least one GPU.
    if n_gpus < 1:
        raise ValueError("n_gpus must be at least 1")
    # Formula: 2 * (N - 1) / N * S.
    # Reduce-scatter: N-1 steps, each sending S/N bytes, gives (N-1)/N * S.
    # All-gather: the same amount again.
    return 2 * (n_gpus - 1) / n_gpus * data_bytes


# Estimates the time for one all-reduce: transfer time plus startup latency.
def ring_time_seconds(
    n_gpus: int, data_bytes: float, bandwidth_bytes_per_s: float, latency_s: float
) -> float:
    # Transfer time: bytes sent divided by link bandwidth.
    transfer = ring_traffic_bytes_per_gpu(n_gpus, data_bytes) / bandwidth_bytes_per_s
    # Startup cost: each of the 2(N-1) steps pays the per-message latency once.
    startup = 2 * (n_gpus - 1) * latency_s
    # Total time is the sum of the two parts.
    return transfer + startup


# Returns the efficiency of data parallelism: measured throughput over ideal throughput.
def scaling_efficiency(throughput_1: float, throughput_n: float, n_gpus: int) -> float:
    # Ideal throughput on N GPUs is N times the single-GPU throughput.
    # The efficiency is the measured value divided by that ideal. 1.0 means perfect scaling.
    return throughput_n / (n_gpus * throughput_1)


# Simulates ring all-reduce on plain Python lists, one list per simulated GPU.
# Returns the final buffer on each GPU, and the number of elements each GPU sent.
def simulate_ring_allreduce(vectors: list[list[float]]) -> tuple[list[list[float]], list[int]]:
    # Number of simulated GPUs.
    n = len(vectors)
    # Length of each GPU's buffer.
    length = len(vectors[0])
    # The buffer must split evenly into N chunks, one per GPU.
    if length % n:
        raise ValueError("vector length must be divisible by the number of ranks")
    # Elements per chunk.
    c = length // n
    # Copy each GPU's buffer, so the input list is not modified.
    buf = [list(v) for v in vectors]
    # Count of elements each GPU sends, for checking against the formula.
    sent = [0] * n

    # Returns the slice of the buffer that belongs to chunk number i.
    def chunk(i: int) -> slice:
        return slice(i * c, (i + 1) * c)

    # Phase 1: reduce-scatter. Runs N-1 steps.
    for s in range(n - 1):
        # Collect all messages for this step before applying any, so every GPU sends its state from the start of the step.
        msgs = []
        for r in range(n):
            # At step s, GPU r sends chunk (r - s) mod N to its right neighbor.
            idx = (r - s) % n
            # The payload is a copy of that chunk from GPU r's buffer.
            payload = buf[r][chunk(idx)]
            # Record the destination (the right neighbor), the chunk index, and the data.
            msgs.append(((r + 1) % n, idx, payload))
            # Count the elements sent: one chunk, which is c elements.
            sent[r] += c
        # Apply all messages: the receiver adds the incoming chunk into its own copy.
        for dst, idx, payload in msgs:
            buf[dst][chunk(idx)] = [a + b for a, b in zip(buf[dst][chunk(idx)], payload)]

    # Phase 2: all-gather. Runs N-1 steps, copying finished chunks around the ring.
    for s in range(n - 1):
        msgs = []
        for r in range(n):
            # At step s, GPU r sends chunk (r + 1 - s) mod N, which it holds in full.
            idx = (r + 1 - s) % n
            msgs.append(((r + 1) % n, idx, buf[r][chunk(idx)]))
            sent[r] += c
        # The receiver overwrites its copy of that chunk, since the incoming one is already complete.
        for dst, idx, payload in msgs:
            buf[dst][chunk(idx)] = payload

    # Return the final buffer on every GPU, and the elements each one sent.
    return buf, sent
    