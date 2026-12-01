# Checks the ZeRO formulas against hand-computed values from the study notes and the ZeRO paper.
import pytest

# The functions under test.
from frontier_llm.distributed.zero_math import (
    comm_volume_ratio,
    shard_bounds,
    zero_memory_per_gpu,
)

# Parameter count of the base model, from Day 2.
BASE = 100_092_672


# Checks the base model at N = 4 against the table in the study notes (in GB).
def test_base_model_at_four_gpus():
    # Stage 0: 16 bytes per parameter, no sharding: 1.601 GB.
    assert zero_memory_per_gpu(0, BASE, 4).total_gb == pytest.approx(1.60148, abs=1e-4)
    # Stage 1: 7 * Psi bytes = 0.701 GB.
    assert zero_memory_per_gpu(1, BASE, 4).total_gb == pytest.approx(0.70065, abs=1e-4)
    # Stage 2: 5.5 * Psi bytes = 0.551 GB.
    assert zero_memory_per_gpu(2, BASE, 4).total_gb == pytest.approx(0.55051, abs=1e-4)
    # Stage 3: 4 * Psi bytes = 0.400 GB.
    assert zero_memory_per_gpu(3, BASE, 4).total_gb == pytest.approx(0.40037, abs=1e-4)


# Checks the worked example from the ZeRO paper: 7.5B parameters on 64 GPUs.
def test_paper_example_7_5b_on_64_gpus():
    psi = 7_500_000_000
    # Stage 0: 120 GB.
    assert zero_memory_per_gpu(0, psi, 64).total_gb == pytest.approx(120.0)
    # Stage 1: 31.4 GB.
    assert zero_memory_per_gpu(1, psi, 64).total_gb == pytest.approx(31.4, abs=0.05)
    # Stage 2: 16.6 GB.
    assert zero_memory_per_gpu(2, psi, 64).total_gb == pytest.approx(16.6, abs=0.05)
    # Stage 3: 1.875 GB.
    assert zero_memory_per_gpu(3, psi, 64).total_gb == pytest.approx(1.875)


# Checks that every stage uses less memory than the previous one, for a range of GPU counts.
def test_memory_decreases_with_stage():
    for n in (2, 4, 8, 64):
        totals = [zero_memory_per_gpu(s, BASE, n).total_gb for s in range(4)]
        assert totals == sorted(totals, reverse=True)


# Checks that stage 3 approaches 16 * Psi / N, which goes to zero as N grows.
def test_stage3_scales_with_one_over_n():
    assert zero_memory_per_gpu(3, BASE, 8).total_gb == pytest.approx(
        zero_memory_per_gpu(3, BASE, 4).total_gb / 2
    )


# Checks the communication ratios: stages 0 to 2 match the baseline, and stage 3 is 1.5 times larger.
def test_comm_ratios():
    assert [comm_volume_ratio(s) for s in (0, 1, 2)] == [1.0, 1.0, 1.0]
    assert comm_volume_ratio(3) == pytest.approx(1.5)


# Checks that shard ranges cover every parameter exactly once, including uneven splits.
def test_shard_bounds_cover_everything_once():
    bounds = shard_bounds(1001, 4)
    # The first range starts at 0, and each range starts where the previous one ended.
    assert bounds[0][0] == 0
    assert all(bounds[i][1] == bounds[i + 1][0] for i in range(len(bounds) - 1))
    # The last range ends at the total count.
    assert bounds[-1][1] == 1001
    # The sizes differ by at most one element.
    sizes = [hi - lo for lo, hi in bounds]
    assert max(sizes) - min(sizes) <= 1
    