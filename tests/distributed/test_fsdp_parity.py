# Checks that FSDP training matches DDP training: same losses, same final weights, and about half the parameters per rank.
from pathlib import Path

# Pytest's approximate-equality helper.
import pytest
# The tensor library.
import torch
# Starts the worker processes.
import torch.multiprocessing as mp

# The config class and loader.
from frontier_llm.common.config import MiniGPTConfig, load_config
# The helper that finds a free port.
from frontier_llm.distributed.ddp import free_port
# The worker under test.
from frontier_llm.distributed.fsdp import fsdp_parity_worker
# The Day 2 parameter-count formula, used as the reference for the DDP count.
from frontier_llm.training.memory import count_params

# The repository root, three levels up from this file.
ROOT = Path(__file__).resolve().parents[2]


# Loads the small test config, with a 50-token vocabulary.
def _cfg() -> MiniGPTConfig:
    return load_config(ROOT / "configs/model/mini_gpt_test.yaml", MiniGPTConfig).model_copy(
        update={"vocab_size": 50}
    )

# FSDP needs at least two CUDA devices for real sharding. Skip otherwise.
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="FSDP sharding test needs 2+ CUDA GPUs")
# Runs DDP and FSDP on 2 CPU processes and compares losses, weights, and parameter counts.
def test_fsdp_matches_ddp(tmp_path):
    # The model config for this test.
    cfg = _cfg()
    # Fixed inputs: 16 sequences of 16 tokens, split across the 2 processes.
    torch.manual_seed(1)
    x = torch.randint(0, 50, (16, 16))
    y = torch.randint(0, 50, (16, 16))
    # Where rank 0 saves the results.
    out = tmp_path / "parity.pt"

    # Start 2 processes. Each runs both DDP and FSDP training.
    mp.spawn(
        fsdp_parity_worker,
        args=(2, free_port(), "gloo", cfg.model_dump(), x, y, 10, 1e-2, str(out)),
        nprocs=2,
        join=True,
    )
    # Load the saved results.
    r = torch.load(out)
    ddp, fsdp = r["ddp"], r["fsdp"]

    # The loss at every step must agree, within 1e-4.
    for a, b in zip(ddp["losses"], fsdp["losses"]):
        assert a == pytest.approx(b, abs=1e-4)

    # Both modes must have the same weight names.
    assert ddp["weights"].keys() == fsdp["weights"].keys()
    # Every final weight must match within 1e-4.
    for k in ddp["weights"]:
        assert torch.allclose(ddp["weights"][k], fsdp["weights"][k], atol=1e-4), k

    # DDP stores the full model on each rank. This matches the Day 2 formula.
    assert ddp["local_numel"] == count_params(cfg)
    # FSDP on 2 ranks stores about half. The bound allows for small padding.
    assert fsdp["local_numel"] < 0.6 * ddp["local_numel"]
