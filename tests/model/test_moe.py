# Tests that the MoE layer routes correctly, balances load, drops tokens only when over capacity, and trains.
from pathlib import Path

# Pytest helpers.
import pytest
# The tensor library.
import torch
# Functional helpers for the loss in the model test.
import torch.nn.functional as F

# The config class and loader.
from frontier_llm.common.config import MiniGPTConfig, load_config
# The layer under test.
from frontier_llm.model.moe import MoEFeedForward
# The model, and the dense MLP for the unchanged-model check.
from frontier_llm.model.transformer import MLP, MiniGPT

# The repository root, three levels up from this file.
ROOT = Path(__file__).resolve().parents[2]


# Loads the MoE test config, with a 50-token vocabulary.
def _cfg(**overrides) -> MiniGPTConfig:
    cfg = load_config(ROOT / "configs/model/mini_gpt_moe_test.yaml", MiniGPTConfig)
    return cfg.model_copy(update={"vocab_size": 50, **overrides})


# Routes every token to the same two experts by making expert 0 score much higher than the rest.
def _collapse(moe: MoEFeedForward) -> None:
    # No gradients are needed to set weights.
    with torch.no_grad():
        # All router weights start at zero, so all experts score zero.
        moe.router.weight.zero_()
        # Expert 0's weights are all ones. With positive inputs, its score becomes large.
        moe.router.weight[0].fill_(1.0)


# Checks that the output has the same shape as the input.
def test_output_shape():
    # Build one MoE layer from the test config.
    moe = MoEFeedForward(_cfg())
    # A random batch: 2 sequences of 8 tokens, each 64-dimensional.
    x = torch.randn(2, 8, 64)
    # The output must match the input's shape.
    assert moe(x).shape == x.shape


# Checks that, with no dropping, the layer equals a slow token-by-token reference.
def test_matches_token_by_token_reference_when_nothing_is_dropped():
    # Fix the seed so the weights are repeatable.
    torch.manual_seed(0)
    # A very large capacity factor, so no expert ever overflows.
    moe = MoEFeedForward(_cfg(capacity_factor=100.0))
    # Random input batch.
    x = torch.randn(2, 8, 64)
    # The layer's output.
    out = moe(x)

    # Reference computation, done one token at a time.
    flat = x.reshape(-1, 64)
    # The same routing probabilities the layer computes.
    probs = F.softmax(moe.router(flat), dim=-1)
    # The same top-2 choices and renormalized weights.
    top_p, top_i = probs.topk(2, dim=-1)
    weights = top_p / top_p.sum(dim=-1, keepdim=True)
    # Start with zeros, one row per token.
    ref = torch.zeros_like(flat)
    # Go through every token.
    for n in range(flat.shape[0]):
        # Go through the token's two experts.
        for k in range(2):
            # Run this token through its chosen expert, and add the weighted result.
            ref[n] += weights[n, k] * moe.experts[top_i[n, k]](flat[n : n + 1])[0]
    # The layer and the reference must agree.
    assert torch.allclose(out, ref.view(2, 8, 64), atol=1e-5)


# Checks that uniform routing gives a load-balancing loss of exactly 1.0.
def test_uniform_router_gives_aux_one():
    # Build the layer.
    moe = MoEFeedForward(_cfg())
    # Zero router weights mean every expert gets the same score, so the probabilities are uniform.
    with torch.no_grad():
        moe.router.weight.zero_()
    # Run one forward pass.
    moe(torch.randn(2, 8, 64))
    # With uniform probabilities, the loss is the sum of the shares, which is 1.
    assert moe.last_aux.item() == pytest.approx(1.0, abs=1e-6)


# Checks that routing every token to two of four experts gives a loss of about E/k = 2.
def test_collapsed_router_gives_aux_E_over_k():
    # Build the layer and force collapse.
    moe = MoEFeedForward(_cfg())
    _collapse(moe)
    # Positive inputs, so expert 0's score is large.
    moe(torch.ones(2, 8, 64))
    # Expected value: E / k = 4 / 2 = 2.
    assert moe.last_aux.item() == pytest.approx(2.0, abs=0.05)


# Checks that a small capacity drops tokens when an expert is overloaded.
def test_overloaded_expert_drops_tokens():
    # A capacity factor of 0.5 gives each expert only a quarter of the tokens it would need under collapse.
    moe = MoEFeedForward(_cfg(capacity_factor=0.5))
    _collapse(moe)
    # Run with positive inputs, so every token wants expert 0.
    moe(torch.ones(2, 8, 64))
    # Some routing slots must have been dropped.
    assert moe.last_dropped > 0


# Checks that the router receives gradients from the load-balancing loss.
def test_router_gets_gradient_from_aux_loss():
    # Fix the seed and build the layer.
    torch.manual_seed(0)
    moe = MoEFeedForward(_cfg())
    # Run one forward pass.
    moe(torch.randn(2, 8, 64))
    # Backpropagate the balancing loss alone.
    moe.last_aux.backward()
    # The router weights must have a gradient.
    assert moe.router.weight.grad is not None
    assert moe.router.weight.grad.abs().sum().item() > 0


# Checks that a MoE model produces logits, exposes a positive auxiliary loss, and trains every router.
def test_moe_model_forward_and_backward():
    # Fix the seed and build the model.
    torch.manual_seed(0)
    cfg = _cfg()
    model = MiniGPT(cfg)
    # A random batch of token ids.
    x = torch.randint(0, 50, (2, 8))
    # Forward pass.
    logits = model(x)
    # Logits must have one score per vocabulary entry at every position.
    assert logits.shape == (2, 8, 50)
    # The total balancing loss across both blocks.
    aux = model.aux_loss()
    assert aux.item() > 0
    # Backpropagate a loss that includes the balancing term.
    (logits.square().mean() + 0.01 * aux).backward()
    # Every block's router must have received a gradient.
    for block in model.blocks:
        assert block.mlp.router.weight.grad is not None


# Checks that a model with no experts still uses the dense feed-forward layer.
def test_dense_model_is_unchanged():
    # The test config with the experts switched off.
    model = MiniGPT(_cfg(n_experts=0))
    # Every block must use the plain MLP.
    assert all(isinstance(block.mlp, MLP) for block in model.blocks)
    # The balancing loss is zero for a dense model.
    assert model.aux_loss().item() == 0.0
    