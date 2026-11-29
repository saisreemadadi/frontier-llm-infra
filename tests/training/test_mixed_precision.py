# Tests for the mixed-precision code. Most run on CPU, so they work without a GPU.
# The GPU test is skipped automatically when no CUDA device is present.
from pathlib import Path

# The tensor library.
import torch
# Pytest. We use its skip marker and its assertion helpers.
import pytest

# The config class and loader.
from frontier_llm.common.config import MiniGPTConfig, load_config
# The model under test.
from frontier_llm.model.transformer import MiniGPT
# The training function under test.
from frontier_llm.training.mixed import train

# The repository root, three levels up from this file (tests/training/file.py).
ROOT = Path(__file__).resolve().parents[2]
# A very simple repeated text. It is easy to learn quickly, so tests stay fast.
CORPUS = "abcab " * 200


# Loads the small test configuration. Every test uses it.
def _cfg() -> MiniGPTConfig:
    return load_config(ROOT / "configs/model/mini_gpt_test.yaml", MiniGPTConfig)


# Checks that bf16 math gives nearly the same output as fp32 math, on CPU.
def test_bf16_forward_close_to_fp32_on_cpu():
    # Fix the seed so both runs use identical weights.
    torch.manual_seed(0)
    # Use a vocabulary of 50 tokens for this test.
    cfg = _cfg().model_copy(update={"vocab_size": 50})
    # Build the model.
    model = MiniGPT(cfg)
    # Make a random batch: 2 sequences of 32 token ids each.
    x = torch.randint(0, 50, (2, 32))
    # Turn off gradient tracking, since we only compare outputs.
    with torch.no_grad():
        # Run the model in normal fp32.
        ref = model(x)
        # Run the same model with bf16 matrix math inside autocast.
        with torch.autocast("cpu", dtype=torch.bfloat16):
            low = model(x)
    # The largest difference between the two outputs must be under 0.05.
    # .float() converts the bf16 result to fp32 so the subtraction is fair.
    assert (ref - low.float()).abs().max() < 0.05


# Checks that fp32 training lowers the loss, on CPU.
def test_fp32_training_converges_on_cpu():
    # Train for 100 steps in fp32 on the CPU.
    r = train(_cfg(), CORPUS, "fp32", steps=100, device="cpu")
    # The final loss must be under 70% of the starting loss.
    assert r.final < 0.7 * r.initial


# Checks that bf16 training lowers the loss and never produces NaN, on CPU.
def test_bf16_training_converges_on_cpu_without_nan():
    # Train for 100 steps in bf16 on the CPU.
    r = train(_cfg(), CORPUS, "bf16", steps=100, device="cpu")
    # Every loss must equal itself. NaN is the only value that does not equal itself,
    # so this check fails if any step produced NaN.
    assert all(loss == loss for loss in r.losses)
    # The final loss must be under 70% of the starting loss.
    assert r.final < 0.7 * r.initial


# Runs only when a CUDA GPU is available. On a laptop without one, pytest reports it as skipped.
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
# Checks that fp16 training on a GPU lowers the loss and never produces NaN.
def test_fp16_training_converges_on_gpu_without_nan():
    # Train for 100 steps in fp16 on the GPU. fp16 needs the GradScaler, which the training code provides.
    r = train(_cfg(), CORPUS, "fp16", steps=100, device="cuda")
    # Every loss must equal itself, so this fails on any NaN.
    assert all(loss == loss for loss in r.losses)
    # The final loss must be under 70% of the starting loss.
    assert r.final < 0.7 * r.initial
