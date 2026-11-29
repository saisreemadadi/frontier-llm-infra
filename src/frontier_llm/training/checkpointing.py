# Sets the checkpoint mode on every block and attention layer in a model, in one call.
"""Choose the activation-checkpointing mode for a model."""

# Lets type hints be written without quotes.
from __future__ import annotations

# The base class for every PyTorch model, used as the type of the argument.
import torch.nn as nn

# The two layer classes that read the ckpt_mode flag.
from frontier_llm.model.transformer import Attention, Block

# The three allowed mode names.
MODES = ("none", "selective", "full")


# Sets ckpt_mode on every layer. Blocks act on "full" and attention acts on "selective".
def set_checkpoint_policy(model: nn.Module, mode: str) -> None:
    # Reject unknown names early, with a clear message.
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    # Visit every submodule in the model, including nested ones.
    for module in model.modules():
        # Only Block and Attention layers read the flag, so other layers are skipped.
        if isinstance(module, (Block, Attention)):
            # Store the mode on the layer. Each layer decides on its own whether to act on it.
            module.ckpt_mode = mode
            