from pathlib import Path

import pytest

from frontier_llm.common.config import MiniGPTConfig, load_config
from frontier_llm.training.memory import count_params, estimate

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def base_cfg() -> MiniGPTConfig:
    return load_config(ROOT / "configs/model/mini_gpt_base.yaml", MiniGPTConfig)


def test_base_param_count_is_exact(base_cfg):
    # Hand-computed: 12 layers x 6,292,992 + 32000x768 embedding + 768 final norm
    assert count_params(base_cfg) == 100_092_672


def test_untied_head_adds_one_vocab_matrix(base_cfg):
    untied = base_cfg.model_copy(update={"tie_embeddings": False})
    assert count_params(untied) - count_params(base_cfg) == 32_000 * 768


def test_static_memory_is_16_bytes_per_param(base_cfg):
    est = estimate(base_cfg, batch=8, seq=128)
    assert est.static_gb == pytest.approx(16 * est.n_params / 1e9)


def test_grad_checkpointing_reduces_activations(base_cfg):
    full = estimate(base_cfg, batch=8, seq=2048)
    ckpt = estimate(base_cfg, batch=8, seq=2048, grad_ckpt=True)
    assert ckpt.activations_gb < full.activations_gb / 10
    