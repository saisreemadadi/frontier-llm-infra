# Tests that the traffic formula, the time formula, and the simulation all agree with the math.
import pytest

# The formula functions and the simulator.
from frontier_llm.distributed.ring_math import (
    ring_time_seconds,
    ring_traffic_bytes_per_gpu,
    scaling_efficiency,
    simulate_ring_allreduce,
)


# Checks the traffic formula on hand-computed values for a 1000-byte buffer.
def test_traffic_formula_values():
    # One GPU sends nothing.
    assert ring_traffic_bytes_per_gpu(1, 1000.0) == 0
    # N=2: 2 * (1/2) * 1000 = 1000.
    assert ring_traffic_bytes_per_gpu(2, 1000.0) == pytest.approx(1000.0)
    # N=4: 2 * (3/4) * 1000 = 1500.
    assert ring_traffic_bytes_per_gpu(4, 1000.0) == pytest.approx(1500.0)
    # N=8: 2 * (7/8) * 1000 = 1750.
    assert ring_traffic_bytes_per_gpu(8, 1000.0) == pytest.approx(1750.0)


# Checks that per-GPU traffic stays below 2S as N grows, which is the point of the ring.
def test_traffic_approaches_two_times_data():
    # With 1024 GPUs the traffic is 2 * (1023/1024) * S, just under 2S.
    assert ring_traffic_bytes_per_gpu(1024, 1.0) == pytest.approx(2 * 1023 / 1024)


# Checks the time formula with simple numbers: 1 GB over a 1 GB/s link with no latency takes 2 seconds for N=2, which is 1 GB of traffic.
def test_time_formula_transfer_and_latency():
    # Transfer part: 1e9 bytes * 1 / 1e9 bytes per second = 1 second for N=2.
    assert ring_time_seconds(2, 1e9, 1e9, 0.0) == pytest.approx(1.0)
    # Latency part: 2 * (2 - 1) * 0.5 seconds = 1 second extra.
    assert ring_time_seconds(2, 1e9, 1e9, 0.5) == pytest.approx(2.0)


# Checks that efficiency is 1.0 for perfect scaling and below 1.0 otherwise.
def test_scaling_efficiency():
    # Perfect: 4 GPUs give 4 times the throughput.
    assert scaling_efficiency(100.0, 400.0, 4) == pytest.approx(1.0)
    # Imperfect: 4 GPUs give 300, which is an efficiency of 0.75.
    assert scaling_efficiency(100.0, 300.0, 4) == pytest.approx(0.75)


# Checks the simulation: every GPU must end with the element-wise sum, and each GPU must send exactly the number of elements the formula predicts.
def test_simulation_matches_sum_and_traffic():
    # Four simulated GPUs, each with an 8-element buffer.
    n, length = 4, 8
    # GPU r holds the values r*10, r*10+1, ..., so every element is different on each GPU.
    vectors = [[float(r * 10 + i) for i in range(length)] for r in range(n)]
    # The expected result is the sum over GPUs, computed directly.
    expected = [sum(v[i] for v in vectors) for i in range(length)]

    # Run the simulated ring all-reduce.
    out, sent = simulate_ring_allreduce(vectors)

    # Every GPU must end with the full sum.
    for r in range(n):
        assert out[r] == pytest.approx(expected)
    # Each GPU sends 2(N-1) chunks of length/N elements: 2 * 3 * 2 = 12 elements.
    assert all(s == 2 * (n - 1) * (length // n) for s in sent)
    # With one byte per element, this must equal the formula: 2 * (3/4) * 8 = 12.
    assert sent[0] == ring_traffic_bytes_per_gpu(n, length)
    