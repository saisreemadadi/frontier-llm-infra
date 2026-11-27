"""Timing that is correct on GPU.

CUDA kernels launch asynchronously, so a plain wall-clock timer measures launch overhead,
not compute. This timer synchronizes before starting and before stopping.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import torch


@contextmanager
def timer(device: str | None = None) -> Iterator[dict[str, Any]]:
    """Usage:
        with timer("cuda") as r:
            run()
        print(r["seconds"], r["path"])
    """
    use_cuda = torch.cuda.is_available() and (device is None or device.startswith("cuda"))
    result: dict[str, Any] = {"seconds": None, "path": "cuda" if use_cuda else "cpu"}
    if use_cuda:
        torch.cuda.synchronize()
    start = time.perf_counter()
    try:
        yield result
    finally:
        if use_cuda:
            torch.cuda.synchronize()
        result["seconds"] = time.perf_counter() - start