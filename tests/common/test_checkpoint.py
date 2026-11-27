from pathlib import Path

import pytest
from pydantic import ValidationError

from frontier_llm.common.checkpoint import FORMAT_VERSION, CheckpointManifest
from frontier_llm.common.config import MiniGPTConfig, load_config

ROOT = Path(__file__).resolve().parents[2]


def _manifest_dict(version: int = FORMAT_VERSION) -> dict:
    cfg = load_config(ROOT / "configs/model/mini_gpt_test.yaml", MiniGPTConfig)
    return {
        "format_version": version,
        "config": cfg.model_dump(),
        "tokenizer": {"type": "sentencepiece", "path": "tokenizer.model", "sha256": "a" * 64},
        "git_sha": "abc1234",
    }


def test_manifest_roundtrip(tmp_path):
    m = CheckpointManifest.model_validate(_manifest_dict())
    path = tmp_path / "manifest.json"
    m.write(path)
    assert CheckpointManifest.read(path) == m


def test_wrong_format_version_is_rejected():
    with pytest.raises(ValidationError, match="unsupported format_version"):
        CheckpointManifest.model_validate(_manifest_dict(version=999))