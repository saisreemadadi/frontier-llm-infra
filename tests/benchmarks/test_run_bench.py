from pathlib import Path

from frontier_llm.common.config import BenchConfig, load_config
from frontier_llm.inference.hf_engine import HFEngine

ROOT = Path(__file__).resolve().parents[2]


def test_hf_engine_instantiates_from_config():
    cfg = load_config(ROOT / "configs/bench/hf_bf16.yaml", BenchConfig)
    engine = HFEngine(cfg)
    assert engine.name == "hf"
    engine.close()