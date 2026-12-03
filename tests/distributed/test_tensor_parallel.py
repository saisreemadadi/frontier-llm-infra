# Tests that tensor parallelism gives the same outputs and gradients as the full model.
from pathlib import Path

# Pytest helpers: assertion for exceptions and the test runner itself.
import pytest
# The tensor library.
import torch
# Starts the worker processes.
import torch.multiprocessing as mp
# Functional helpers, used in the single-process simulation.
import torch.nn.functional as F

# The config class and loader.
from frontier_llm.common.config import MiniGPTConfig, load_config
# Helper that finds a free port, and the worker that runs the parallel check.
from frontier_llm.distributed.ddp import free_port
from frontier_llm.distributed.tensor_parallel import shard_cols, shard_rows
from frontier_llm.distributed.tensor_parallel_worker import tp_worker
from frontier_llm.distributed.ddp import cleanup
# The reference modules and the RoPE table builder.
from frontier_llm.model.transformer import MLP, precompute_rope

# The repository root, three levels up from this file.
ROOT = Path(__file__).resolve().parents[2]


# Loads the small test config.
def _cfg() -> MiniGPTConfig:
    return load_config(ROOT / "configs/model/mini_gpt_test.yaml", MiniGPTConfig)


# Checks that a size which does not divide by the world size raises an error.
def test_uneven_split_is_rejected():
    # 6 rows cannot be split evenly across 4 ranks.
    with pytest.raises(ValueError):
        shard_rows(torch.zeros(6, 4), 0, 4)


# Checks the MLP split in one process, with the all-reduce replaced by a plain sum.
def test_sim_mlp_split_sums_to_full():
    # Fix the seed so the reference weights are repeatable.
    torch.manual_seed(0)
    # The full reference MLP.
    cfg = _cfg()
    mlp = MLP(cfg)
    # A random input: 2 sequences of 8 tokens.
    x = torch.randn(2, 8, cfg.dim)
    # The full output, computed without any splitting.
    full = mlp(x)
    # Simulate 4 ranks.
    n = 4
    # Running sum of the partial outputs, which stands in for the all-reduce.
    total = torch.zeros_like(full)
    # Each simulated rank computes its own partial output.
    for r in range(n):
        # This rank's gate and up rows, and down columns.
        g = shard_rows(mlp.gate.weight, r, n)
        u = shard_rows(mlp.up.weight, r, n)
        d = shard_cols(mlp.down.weight, r, n)
        # This rank's hidden slice: SiLU of the gate times the up projection.
        h = F.silu(F.linear(x, g)) * F.linear(x, u)
        # This rank's partial output, added into the sum.
        total += F.linear(h, d)
    # The summed partials must equal the full output.
    assert torch.allclose(total, full, atol=1e-5)


# Runs the two-process parallel check on the CPU with gloo, then asserts every recorded difference is small.
def test_tp_matches_reference_on_two_processes(tmp_path):
    # The model config for this test: 4 query heads, 2 KV heads, FFN width 128.
    cfg = _cfg()
    # Fixed input: 2 sequences of 8 tokens, the same for every rank.
    torch.manual_seed(2)
    x_full = torch.randn(2, 8, cfg.dim)
    # Base path for the per-rank result files.
    out = tmp_path / "tp.pt"
    # Start 2 processes, each running the worker.
    mp.spawn(
        tp_worker,
        args=(2, free_port(), "gloo", cfg.model_dump(), x_full, str(out)),
        nprocs=2,
        join=True,
    )
    # Check each rank's file.
    for rank in range(2):
        r = torch.load(f"{out}.{rank}")
        # Each block (mlp and attn) has its own set of differences.
        for block, diffs in r.items():
            for name, d in diffs.items():
                assert d < 1e-5, f"rank {rank} {block} {name}: {d}"
