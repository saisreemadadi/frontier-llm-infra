# Lists every activation autograd saves for backward, grouped by shape, on the base config.
"""Which tensors does autograd keep for backward?."""

# Lets type hints be written without quotes.
from __future__ import annotations

# Reads command-line options such as --batch and --seq.
import argparse
# A dictionary that gives every new key a default value, used for adding up sizes.
from collections import defaultdict

# The tensor library.
import torch
# Functional helpers, used for the loss.
import torch.nn.functional as F

# The config class and the loader.
from frontier_llm.common.config import MiniGPTConfig, load_config
# The model being inspected.
from frontier_llm.model.transformer import MiniGPT

# Number of bytes in one mebibyte.
MB = 2**20


# Runs one forward pass and loss, records every saved tensor, and prints the totals by group.
def main() -> int:
    # Creates the command-line parser.
    parser = argparse.ArgumentParser(description="Saved-activation breakdown")
    # The model config. The base config matches the Day 4 benchmark.
    parser.add_argument("--config", default="configs/model/mini_gpt_base.yaml")
    # Examples per step, the same as the benchmark.
    parser.add_argument("--batch", type=int, default=4)
    # Tokens per example, the same as the benchmark.
    parser.add_argument("--seq", type=int, default=512)
    # Reads the command-line arguments.
    args = parser.parse_args()
    # This script needs a GPU, so exit cleanly without one.
    if not torch.cuda.is_available():
        print("needs a CUDA GPU")
        return 0

    # Load and validate the model config.
    cfg = load_config(args.config, MiniGPTConfig)
    # Build the model, move it to the GPU, and put it in training mode.
    model = MiniGPT(cfg).cuda().train()
    # Memory addresses of the model's own weights. A saved tensor at one of these addresses is a parameter, not an activation.
    param_ptrs = {p.untyped_storage().data_ptr() for p in model.parameters()}
    # The set of weight shapes. Used to recognize fp16 copies of weights made by autocast.
    param_shapes = {tuple(p.shape) for p in model.parameters()}
    # Random input token ids, on the GPU.
    x = torch.randint(0, cfg.vocab_size, (args.batch, args.seq), device="cuda")
    # Random target token ids, on the GPU.
    y = torch.randint(0, cfg.vocab_size, (args.batch, args.seq), device="cuda")

    # Maps each saved memory address to (shape, dtype, bytes). Using the address as the key means a tensor is counted only once.
    saved: dict[int, tuple[tuple, str, int]] = {}

    # Autograd calls this every time an operation saves a tensor for backward. It records the tensor and returns it unchanged.
    def pack(t: torch.Tensor) -> torch.Tensor:
        # The memory address of the tensor's underlying storage.
        ptr = t.untyped_storage().data_ptr()
        # Record it only if it is not a parameter and has not been recorded yet.
        if ptr not in param_ptrs and ptr not in saved:
            # Save the shape, the dtype, and the size of the whole storage in bytes.
            saved[ptr] = (tuple(t.shape), str(t.dtype), t.untyped_storage().nbytes())
        # Return the tensor unchanged, so autograd behaves normally.
        return t

    # Called when backward reads a saved tensor back. The tensor is returned unchanged.
    def unpack(t: torch.Tensor) -> torch.Tensor:
        return t

    # Every save inside this block goes through pack, including the loss.
    with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
        # Run the model under fp16 autocast, the same as the benchmark.
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(x)
        # Compute the loss in fp32 outside autocast, the same as the benchmark.
        loss = F.cross_entropy(logits.float().view(-1, cfg.vocab_size), y.view(-1))

    # Maps each group label to the total bytes in that group.
    groups: dict[str, int] = defaultdict(int)
    # Go through every recorded tensor and put it in a group.
    for shape, dtype, nbytes in saved.values():
        # An fp16 tensor with a weight's shape is an autocast copy of that weight, made once per forward pass.
        if shape in param_shapes and "16" in dtype:
            label = "autocast fp16 weight copies"
        # Otherwise group by shape and dtype, so tensors of the same kind are added together.
        else:
            label = f"{shape} {dtype}"
        # Add this tensor's bytes to its group.
        groups[label] += nbytes

    # The sum of all saved, non-parameter bytes.
    total = sum(groups.values())
    # Print the table header.
    print(f"\n{'saved tensor group':<45} {'MiB':>10}")
    # Print the 15 largest groups, from biggest to smallest.
    for label, nbytes in sorted(groups.items(), key=lambda kv: -kv[1])[:15]:
        print(f"{label:<45} {nbytes / MB:>10.1f}")
    # Print the total for comparison with the checkpointing saving.
    print(f"{'TOTAL saved (non-parameter)':<45} {total / MB:>10.1f}")
    # Remind the reader what to compare the total against.
    print("\nFor comparison: full checkpointing saved 1096.1 MiB in the Day 4 benchmark.")
    # Return 0 for success.
    return 0


# Run main only when this file is executed directly.
if __name__ == "__main__":
    # Pass main's return value to the operating system as the exit code.
    raise SystemExit(main())
