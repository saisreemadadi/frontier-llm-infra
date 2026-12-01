# Prints per-GPU memory for each ZeRO stage, for the base model and the 7.5B worked example.
"""ZeRO memory table: pure arithmetic, runs anywhere."""

# Lets type hints be written without quotes.
from __future__ import annotations

# The function that returns per-GPU memory for one stage.
from frontier_llm.distributed.zero_math import zero_memory_per_gpu

# Parameter count of the base model, from Day 2.
BASE_PARAMS = 100_092_672
# A 7.5B-parameter model, used as the worked example in the ZeRO paper.
EXAMPLE_PARAMS = 7_500_000_000
# Readable names for each stage.
NAMES = {0: "DP", 1: "ZeRO-1", 2: "ZeRO-2", 3: "ZeRO-3"}


# Prints one table for a given parameter count and GPU count.
def print_table(title: str, n_params: int, n_gpus: int) -> None:
    # A heading that says which model and how many GPUs.
    print(f"\n{title}: {n_params:,} parameters on {n_gpus} GPUs")
    # Column headers, aligned to the widths of the rows below.
    print(f"{'stage':<8} {'params GB':>10} {'grads GB':>10} {'optim GB':>10} {'total GB':>10}")
    # One row per stage.
    for stage in range(4):
        # Compute the memory for this stage.
        m = zero_memory_per_gpu(stage, n_params, n_gpus)
        # Print the row with three decimals.
        print(
            f"{NAMES[stage]:<8} {m.params_gb:>10.3f} {m.grads_gb:>10.3f} "
            f"{m.optim_gb:>10.3f} {m.total_gb:>10.3f}"
        )


# Prints both tables.
def main() -> int:
    # The base model on 4 GPUs.
    print_table("Base model", BASE_PARAMS, 4)
    # The worked example on 64 GPUs.
    print_table("Worked example", EXAMPLE_PARAMS, 64)
    # Return 0 for success.
    return 0


# Run main only when this file is executed directly.
if __name__ == "__main__":
    # Pass the return value to the operating system as the exit code.
    raise SystemExit(main())
    