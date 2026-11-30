# Checks that DDP gradients on 2 processes match a single process with the combined batch.
from pathlib import Path

# The tensor library.
import torch
# Starts the worker processes.
import torch.multiprocessing as mp
# Functional helpers, used for the loss.
import torch.nn.functional as F

# The config class and the model.
from frontier_llm.common.config import MiniGPTConfig, load_config
from frontier_llm.distributed.ddp import free_port, grad_equivalence_worker
from frontier_llm.model.transformer import MiniGPT

# The repository root, three levels up from this file.
ROOT = Path(__file__).resolve().parents[2]


# Loads the test config and sets the vocabulary to 50, so the test runs quickly.
def _cfg() -> MiniGPTConfig:
    return load_config(ROOT / "configs/model/mini_gpt_test.yaml", MiniGPTConfig).model_copy(
        update={"vocab_size": 50}
    )


# Compares the averaged gradients from 2 processes with the gradients from 1 process on the full batch.
def test_ddp_gradients_match_single_process(tmp_path):
    # The model config for this test.
    cfg = _cfg()
    # A fixed set of inputs: 16 sequences of 16 tokens, which will be split across 2 processes.
    torch.manual_seed(1)
    x = torch.randint(0, 50, (16, 16))
    y = torch.randint(0, 50, (16, 16))

    # Reference: one process, the full batch of 16.
    torch.manual_seed(0)
    ref_model = MiniGPT(cfg)
    # Mean loss over all 16 * 16 tokens.
    loss = F.cross_entropy(ref_model(x).view(-1, 50), y.view(-1))
    loss.backward()
    # Save the reference gradients by parameter name.
    ref = {n: p.grad.clone() for n, p in ref_model.named_parameters()}

    # Where rank 0 will save its averaged gradients.
    out = tmp_path / "grads.pt"
    # Start 2 processes on the CPU, each with a batch of 8.
    mp.spawn(
        grad_equivalence_worker,
        args=(2, free_port(), "gloo", cfg.model_dump(), x, y, str(out)),
        nprocs=2,
        join=True,
    )
    # Load the gradients that rank 0 saved.
    got = torch.load(out)

    # Every parameter's averaged DDP gradient must match the reference within a small tolerance.
    for name in ref:
        assert torch.allclose(ref[name], got[name], atol=1e-5), name
        