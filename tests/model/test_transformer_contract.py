"""Contract tests for the Phase 2 model. Marked xfail until the model is implemented.

strict=True means these fail loudly as soon as they start passing, so remember to remove the marker.
"""

from pathlib import Path

import pytest
import torch

from frontier_llm.common.config import MiniGPTConfig, load_config
from frontier_llm.model.transformer import MiniGPT

ROOT = Path(__file__).resolve().parents[2]

pytestmark = pytest.mark.xfail(
    strict=True,
    raises=NotImplementedError,
    reason="Phase 2 model lands on Day 2-3",
)


def _cfg() -> MiniGPTConfig:
    return load_config(ROOT / "configs/model/mini_gpt_test.yaml", MiniGPTConfig)


def test_forward_output_shape():
    cfg = _cfg()
    model = MiniGPT(cfg)
    x = torch.randint(0, cfg.vocab_size, (2, 16))
    assert model(x).shape == (2, 16, cfg.vocab_size)


def test_model_is_causal():
    cfg = _cfg()
    torch.manual_seed(0)
    model = MiniGPT(cfg)
    x = torch.randint(0, cfg.vocab_size, (1, 16))
    x2 = x.clone()
    x2[:, -1] = (x2[:, -1] + 1) % cfg.vocab_size
    with torch.no_grad():
        a, b = model(x), model(x2)
    assert torch.allclose(a[:, :-1], b[:, :-1], atol=1e-6)