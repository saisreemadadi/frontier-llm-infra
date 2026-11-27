"""Measure the 16 bytes/param claim on a single ~100M-param layer.

Stages: weights -> backward (adds grads) -> first AdamW step (adds m, v) -> steady state.
"""

from __future__ import annotations

import torch

from frontier_llm.common.jsonlog import get_logger

MB = 2**20


def main() -> int:
    log = get_logger()
    if not torch.cuda.is_available():
        log.info("skipped", extra={"fields": {"reason": "no CUDA device; run on a GPU"}})
        return 0

    side = 10_000
    n_params = side * side  # 100,000,000 params exactly
    torch.cuda.empty_cache()
    base = torch.cuda.memory_allocated()

    model = torch.nn.Linear(side, side, bias=False, device="cuda")
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=True)
    x = torch.randn(64, side, device="cuda")

    def report(stage: str) -> None:
        torch.cuda.synchronize()
        delta = torch.cuda.memory_allocated() - base
        log.info(
            stage,
            extra={"fields": {
                "alloc_mb": round(delta / MB, 1),
                "bytes_per_param": round(delta / n_params, 3),
            }},
        )

    report("after_weights")          # expect ~4.0
    model(x).square().mean().backward()
    report("after_backward")         # expect ~8.0 (weights + grads)
    opt.step()
    report("after_first_step")       # expect ~16.0 (AdamW states allocated lazily)
    opt.zero_grad(set_to_none=True)
    model(x).square().mean().backward()
    opt.step()
    report("steady_state")           # expect ~16.0

    log.info("peak", extra={"fields": {
        "max_allocated_mb": round(torch.cuda.max_memory_allocated() / MB, 1),
        "reserved_mb": round(torch.cuda.memory_reserved() / MB, 1),
    }})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
    