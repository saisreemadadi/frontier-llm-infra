# Tests that check the model produces the right shape and behaves causally.
from pathlib import Path

# The tensor library, needed to create test inputs.
import torch

# The config class and loader.
from frontier_llm.common.config import MiniGPTConfig, load_config
# The model being tested.
from frontier_llm.model.transformer import MiniGPT

# The repository root: three levels up from this file (tests/model/file.py).
ROOT = Path(__file__).resolve().parents[2]


# Loads the small test configuration. Every test uses it.
def _cfg() -> MiniGPTConfig:
    return load_config(ROOT / "configs/model/mini_gpt_test.yaml", MiniGPTConfig)


# Checks that the output has one score per vocabulary token at every position.
def test_forward_output_shape():
    # Load the small config.
    cfg = _cfg()
    # Build a model with that config.
    model = MiniGPT(cfg)
    # Make 2 random sequences of 16 token ids each, all valid ids.
    x = torch.randint(0, cfg.vocab_size, (2, 16))
    # The output should have shape (batch 2, sequence 16, vocabulary size).
    assert model(x).shape == (2, 16, cfg.vocab_size)


# Checks that changing a future token does not change predictions for earlier tokens.
def test_model_is_causal():
    # Load the small config.
    cfg = _cfg()
    # Fix the random seed so the model's weights are the same every run.
    torch.manual_seed(0)
    # Build the model.
    model = MiniGPT(cfg)
    # Make one random sequence of 16 token ids.
    x = torch.randint(0, cfg.vocab_size, (1, 16))
    # Copy it so we can change one token without changing the original.
    x2 = x.clone()
    # Change only the last token, wrapping around with % so it stays a valid id.
    x2[:, -1] = (x2[:, -1] + 1) % cfg.vocab_size
    # Turn off gradient tracking, since we only need the outputs.
    with torch.no_grad():
        # Run the model on both sequences.
        a, b = model(x), model(x2)
    # All positions before the last one should give the same output. A tolerance of 1e-6 allows for rounding.
    assert torch.allclose(a[:, :-1], b[:, :-1], atol=1e-6)
    