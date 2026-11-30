# Prints the largest gradient difference between DDP (2 processes) and one process.
import tempfile
from pathlib import Path

import torch
import torch.multiprocessing as mp
import torch.nn.functional as F

from frontier_llm.common.config import MiniGPTConfig, load_config
from frontier_llm.distributed.ddp import free_port, grad_equivalence_worker
from frontier_llm.model.transformer import MiniGPT


def main() -> None:
    # Same config and inputs as the test.
    cfg = load_config("configs/model/mini_gpt_test.yaml", MiniGPTConfig).model_copy(
        update={"vocab_size": 50}
    )
    torch.manual_seed(1)
    x = torch.randint(0, 50, (16, 16))
    y = torch.randint(0, 50, (16, 16))

    # Reference gradients from one process, full batch.
    torch.manual_seed(0)
    model = MiniGPT(cfg)
    F.cross_entropy(model(x).view(-1, 50), y.view(-1)).backward()
    ref = {n: p.grad.clone() for n, p in model.named_parameters()}

    # Gradients from two processes, each with half the batch.
    out = Path(tempfile.gettempdir()) / "grads_check.pt"
    mp.spawn(
        grad_equivalence_worker,
        args=(2, free_port(), "gloo", cfg.model_dump(), x, y, str(out)),
        nprocs=2,
        join=True,
    )
    got = torch.load(out)

    # Largest absolute difference across every parameter.
    worst = max((ref[n] - got[n]).abs().max().item() for n in ref)
    print(f"max abs difference: {worst:.3e}")


if __name__ == "__main__":
    main()
    