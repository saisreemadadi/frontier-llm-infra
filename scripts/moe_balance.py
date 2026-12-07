# Trains a small MoE model with and without the load-balancing loss, and reports how evenly experts are used.
"""Does the load-balancing loss spread tokens across experts? (Day 9 experiment)"""

# Lets type hints be written without quotes.
from __future__ import annotations

# Reads command-line options.
import argparse

# The tensor library.
import torch
# Functional helpers for the loss.
import torch.nn.functional as F

# The config class and loader.
from frontier_llm.common.config import MiniGPTConfig, load_config
# The model.
from frontier_llm.model.transformer import MiniGPT
# Character-level data helpers, reused from the mixed-precision code.
from frontier_llm.training.mixed import build_char_data, get_batch

# Training text: the same family as the earlier experiments.
CORPUS = (
    "The GPU does the math. Weights live in memory. "
    "Mixed precision saves memory and time. "
) * 300


# Trains one model with the given balancing-loss coefficient, then returns the final loss and expert load.
def train_once(cfg: MiniGPTConfig, coef: float, steps: int, seed: int = 1337):
    # Same seed for every run, so the only difference is the coefficient.
    torch.manual_seed(seed)
    # Convert the text to ids, and get the vocabulary size.
    data, vocab = build_char_data(CORPUS)
    # Build the model with that vocabulary.
    model = MiniGPT(cfg.model_copy(update={"vocab_size": vocab}))
    # The optimizer.
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.0)
    # A separate generator for batches, so every run sees the same batches.
    gen = torch.Generator().manual_seed(seed)
    # The most recent language-modeling loss.
    loss = None
    # Train for the requested number of steps.
    for _ in range(steps):
        # One batch of 16 windows, each 64 tokens long.
        x, y = get_batch(data, 64, 16, gen)
        # Forward pass.
        logits = model(x)
        # The language-modeling loss.
        loss = F.cross_entropy(logits.view(-1, vocab), y.view(-1))
        # Add the balancing loss, scaled by the coefficient.
        total = loss + coef * model.aux_loss()
        # Clear old gradients, backpropagate, and update.
        opt.zero_grad(set_to_none=True)
        total.backward()
        opt.step()
    # Expert load from the last training forward pass, in the first MoE block.
    load = model.blocks[0].mlp.last_load
    return loss.item(), load


# Runs both settings and prints a comparison.
def main() -> int:
    # Create the command-line parser.
    parser = argparse.ArgumentParser(description="MoE load balance with and without the aux loss")
    # Number of training steps for each run.
    parser.add_argument("--steps", type=int, default=200)
    # The MoE model config.
    parser.add_argument("--config", default="configs/model/mini_gpt_moe_test.yaml")
    # Read the arguments.
    args = parser.parse_args()
    # Load and validate the config.
    cfg = load_config(args.config, MiniGPTConfig)

    # Print the table header.
    print(f"{'aux coef':>9} {'final CE':>9}  {'load per expert (ideal 1/E each)':<36} {'max/mean':>9}")
    # Run without and with the balancing loss.
    for coef in (0.0, 0.01):
        loss, load = train_once(cfg, coef, args.steps)
        # max/mean: 1.0 is perfectly even. Larger means one expert is overloaded.
        ratio = (load.max() / load.mean()).item()
        # Format each expert's share with three decimals.
        shares = " ".join(f"{v:.3f}" for v in load.tolist())
        print(f"{coef:>9.2f} {loss:>9.4f}  {shares:<36} {ratio:>9.2f}")
    # Return 0 for success.
    return 0


# Run main only when this file is executed directly.
if __name__ == "__main__":
    # Pass the return value to the operating system as the exit code.
    raise SystemExit(main())
    