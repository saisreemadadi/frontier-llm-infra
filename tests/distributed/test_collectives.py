# Checks the bus-bandwidth factors, the AllReduce identity, and the Day 10 preflight value.
import pytest

# The functions under test.
from frontier_llm.distributed.collectives import bus_bandwidth_GBps, busbw_factor


# Checks the factors against the hand-computed values for 2 and 4 GPUs.
def test_factors_for_two_and_four_gpus():
    # AllReduce on 2 GPUs: 2 × (1/2) = 1.0.
    assert busbw_factor("allreduce", 2) == pytest.approx(1.0)
    # AllReduce on 4 GPUs: 2 × (3/4) = 1.5.
    assert busbw_factor("allreduce", 4) == pytest.approx(1.5)
    # ReduceScatter on 2 GPUs: 1/2.
    assert busbw_factor("reducescatter", 2) == pytest.approx(0.5)
    # AllGather on 4 GPUs: 3/4.
    assert busbw_factor("allgather", 4) == pytest.approx(0.75)


# Checks that AllReduce's factor equals ReduceScatter's plus AllGather's, for several GPU counts.
def test_allreduce_equals_reducescatter_plus_allgather():
    for n in (2, 4, 8, 16):
        total = busbw_factor("reducescatter", n) + busbw_factor("allgather", n)
        assert busbw_factor("allreduce", n) == pytest.approx(total)


# Checks that a single GPU moves no bytes for any collective.
def test_single_gpu_moves_nothing():
    for op in ("allreduce", "reducescatter", "allgather"):
        assert busbw_factor(op, 1) == 0.0


# Checks that an unknown collective name is rejected.
def test_unknown_op_is_rejected():
    with pytest.raises(ValueError):
        busbw_factor("broadcast", 2)


# Checks the Day 10 preflight: 400.37 MB all-reduce over 2 GPUs in 98.64 ms gives 4.06 GB/s.
def test_matches_day10_preflight():
    gbps = bus_bandwidth_GBps("allreduce", 2, 400_370_688, 0.09864)
    assert round(gbps, 2) == 4.06
    