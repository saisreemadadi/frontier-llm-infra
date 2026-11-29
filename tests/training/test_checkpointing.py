# Tests that checkpointing changes memory and time only, not the math.
from pathlib import Path

# The tensor library.
import torch
# Functional helpers. The GPU test uses F.cross_entropy for the loss.
import torch.nn.functional as F
# Pytest. We use its assertion helper and its skip marker.
import pytest

# The config class and loader.
from frontier_llm.common.config import MiniGPTConfig, load_config
# The model under test.
from frontier_llm.model.transformer import MiniGPT
# The policy function that sets the checkpoint mode on every layer.
from frontier_llm.training.checkpointing import set_checkpoint_policy

# The repository root, three levels up from this file (tests/training/file.py).
ROOT = Path(__file__).resolve().parents[2]


# Loads the small test config, with a vocabulary of 50 tokens so the test runs fast.
def _cfg() -> MiniGPTConfig:
    return load_config(ROOT / "configs/model/mini_gpt_test.yaml", MiniGPTConfig).model_copy(
        update={"vocab_size": 50}
    )


# Builds a model in the given mode, runs one backward pass, and returns every gradient by name.
def _grads(mode: str) -> dict[str, torch.Tensor]:
    # Fix the seed so the weights are identical for every mode.
    torch.manual_seed(0)
    # Build the model with the test config.
    model = MiniGPT(_cfg())
    # Apply the checkpoint mode to every layer.
    set_checkpoint_policy(model, mode)
    # Training mode, so checkpointing is active.
    model.train()
    # A different seed for the input data, fixed so every mode sees the same input.
    torch.manual_seed(1)
    # Random input token ids: batch 2, sequence 16.
    x = torch.randint(0, 50, (2, 16))
    # Random target token ids, the same shape as the input.
    y = torch.randint(0, 50, (2, 16))
    # Forward pass, then the loss against the targets.
    loss = F.cross_entropy(model(x).view(-1, 50), y.view(-1))
    # Backward pass. This fills in every parameter's gradient.
    loss.backward()
    # Copy each parameter's gradient into a dictionary keyed by parameter name.
    return {name: p.grad.clone() for name, p in model.named_parameters()}


# Checks that selective and full checkpointing give the same gradients as no checkpointing, on CPU.
def test_checkpointing_does_not_change_gradients():
    # The reference gradients, with no checkpointing.
    ref = _grads("none")
    # Compare each checkpointed mode against the reference.
    for mode in ("selective", "full"):
        # Gradients produced with this mode.
        got = _grads(mode)
        # Check every parameter, so a failure names the exact parameter that differs.
        for name in ref:
            assert torch.allclose(ref[name], got[name], atol=1e-6), f"{mode}: {name}"


# Checks that the policy function sets the flag on every block.
def test_policy_sets_block_flags():
    # Build a model with the test config.
    model = MiniGPT(_cfg())
    # Turn on full checkpointing.
    set_checkpoint_policy(model, "full")
    # Every block should now report "full".
    assert all(b.ckpt_mode == "full" for b in model.blocks)
    # Turn checkpointing off again.
    set_checkpoint_policy(model, "none")
    # Every block should now report "none".
    assert all(b.ckpt_mode == "none" for b in model.blocks)


# Checks that an unknown mode name raises an error.
def test_unknown_mode_is_rejected():
    # Calling with "bogus" must raise ValueError. pytest.raises passes only if it does.
    with pytest.raises(ValueError):
        set_checkpoint_policy(MiniGPT(_cfg()), "bogus")


# Runs only when a CUDA GPU is available. On a laptop without one, pytest reports it as skipped.
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
# Checks that the gradients match on the GPU, where kernels round slightly differently from the CPU.
def test_checkpointing_gradients_match_on_gpu():
    # Fix the seed so the weights are identical for every run.
    torch.manual_seed(0)
    # Build the model and move its weights to the GPU.
    model = MiniGPT(_cfg()).cuda()
    # Random input token ids, created directly on the GPU.
    x = torch.randint(0, 50, (2, 16), device="cuda")
    # Random target token ids, also on the GPU.
    y = torch.randint(0, 50, (2, 16), device="cuda")

    # Set the reference mode, with no checkpointing.
    set_checkpoint_policy(model, "none")
    # Training mode, so checkpointing would be active if it were on.
    model.train()
    # Forward and backward pass, which fills in the reference gradients.
    F.cross_entropy(model(x).view(-1, 50), y.view(-1)).backward()
    # Save a copy of each reference gradient, keyed by parameter name.
    ref = {n: p.grad.clone() for n, p in model.named_parameters()}
    # Clear all gradients, so the next pass starts from nothing.
    model.zero_grad(set_to_none=True)

    # Switch to full checkpointing. The weights and inputs stay the same.
    set_checkpoint_policy(model, "full")
    # Forward and backward pass with checkpointing on.
    F.cross_entropy(model(x).view(-1, 50), y.view(-1)).backward()
    # Compare every checkpointed gradient with its reference.
    for n, p in model.named_parameters():
        # Use a looser tolerance than the CPU test, because GPU rounding differs slightly.
        assert torch.allclose(ref[n], p.grad, atol=1e-5), n
        