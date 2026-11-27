from pathlib import Path

import pytest
from pydantic import ValidationError

from frontier_llm.common.config import (
    BenchConfig,
    MiniGPTConfig,
    TrainConfig,
    load_config,
)

ROOT = Path(__file__).resolve().parents[2]


def test_test_model_config_loads():
    cfg = load_config(ROOT / "configs/model/mini_gpt_test.yaml", MiniGPTConfig)
    assert cfg.n_layers == 2
    assert cfg.n_heads % cfg.n_kv_heads == 0


def test_base_model_config_loads():
    cfg = load_config(ROOT / "configs/model/mini_gpt_base.yaml", MiniGPTConfig)
    assert cfg.norm_eps == pytest.approx(1e-5)  # guards the YAML 1e-5 string pitfall


def test_train_config_loads():
    cfg = load_config(ROOT / "configs/train/single_gpu.yaml", TrainConfig)
    assert cfg.warmup_steps < cfg.max_steps


def test_bench_config_loads():
    cfg = load_config(ROOT / "configs/bench/hf_bf16.yaml", BenchConfig)
    assert cfg.batch_sizes == [1, 8]


def test_roundtrip_is_identity():
    cfg = load_config(ROOT / "configs/model/mini_gpt_test.yaml", MiniGPTConfig)
    assert MiniGPTConfig(**cfg.model_dump()) == cfg


def test_unknown_key_is_rejected(tmp_path):
    text = (ROOT / "configs/model/mini_gpt_test.yaml").read_text()
    path = tmp_path / "bad.yaml"
    path.write_text(text.rstrip() + "\nbogus_field: 1\n")
    with pytest.raises(ValidationError):
        load_config(path, MiniGPTConfig)


def test_gqa_divisibility_is_enforced():
    with pytest.raises(ValidationError, match="divisible"):
        MiniGPTConfig(
            vocab_size=100, dim=64, n_layers=2, n_heads=4, n_kv_heads=3,
            head_dim=16, ffn_hidden=128, max_seq_len=64,
        )


def test_env_override_for_scalar(monkeypatch):
    monkeypatch.setenv("FLINT_NORM_EPS", "1e-6")
    cfg = load_config(ROOT / "configs/model/mini_gpt_test.yaml", MiniGPTConfig)
    assert cfg.norm_eps == pytest.approx(1e-6)