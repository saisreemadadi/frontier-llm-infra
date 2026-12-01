# Memory and communication formulas for ZeRO stages 0 to 3, plus a helper that splits parameters into shards.
"""ZeRO memory math: per-GPU bytes for each stage, communication cost, and shard boundaries."""

# Lets type hints be written without quotes.
from __future__ import annotations

# A simple container class that stores results without extra code.
from dataclasses import dataclass

# Bytes per parameter for the fp16 copy of the weights, used in forward and backward.
BYTES_PARAM_FP16 = 2
# Bytes per parameter for the fp16 gradients, produced by backward.
BYTES_GRAD_FP16 = 2
# Bytes per parameter for optimizer states: fp32 master weights (4), Adam m (4), Adam v (4).
K_OPTIMIZER = 12
# One gigabyte in decimal units, which matches how the earlier results were reported.
GB = 1e9


# Holds the per-GPU memory for one stage, split into its three components.
@dataclass(frozen=True)
class ZeroMemory:
    # Which stage this is: 0, 1, 2, or 3.
    stage: int
    # How many GPUs share the state.
    n_gpus: int
    # Memory for the fp16 weights on one GPU, in GB.
    params_gb: float
    # Memory for the fp16 gradients on one GPU, in GB.
    grads_gb: float
    # Memory for the optimizer states on one GPU, in GB.
    optim_gb: float

    # Total memory per GPU, in GB: the sum of the three components.
    @property
    def total_gb(self) -> float:
        return self.params_gb + self.grads_gb + self.optim_gb


# Returns the per-GPU memory for a given stage, parameter count, and GPU count.
def zero_memory_per_gpu(stage: int, n_params: int, n_gpus: int) -> ZeroMemory:
    # Reject stage numbers that do not exist.
    if stage not in (0, 1, 2, 3):
        raise ValueError("stage must be 0, 1, 2, or 3")
    # At least one GPU is needed.
    if n_gpus < 1:
        raise ValueError("n_gpus must be at least 1")

    # Divisor for weights: only stage 3 shards them, so the others divide by 1.
    param_div = n_gpus if stage == 3 else 1
    # Divisor for gradients: stages 2 and 3 shard them.
    grad_div = n_gpus if stage >= 2 else 1
    # Divisor for optimizer states: stages 1, 2, and 3 shard them.
    optim_div = n_gpus if stage >= 1 else 1

    # Build the result. Each component is (bytes per parameter x parameters / divisor) / 1e9 for GB.
    return ZeroMemory(
        stage=stage,
        n_gpus=n_gpus,
        params_gb=BYTES_PARAM_FP16 * n_params / param_div / GB,
        grads_gb=BYTES_GRAD_FP16 * n_params / grad_div / GB,
        optim_gb=K_OPTIMIZER * n_params / optim_div / GB,
    )


# Returns how many bytes each GPU moves per step, relative to plain data parallelism.
def comm_volume_ratio(stage: int) -> float:
    # Stages 0, 1, and 2 do one all-reduce of 2 * Psi bytes per GPU, the same as data parallelism.
    if stage in (0, 1, 2):
        return 1.0
    # Stage 3 gathers weights in forward (Psi), gathers them again in backward (Psi), and reduce-scatters gradients (Psi). That is 3 * Psi, versus 2 * Psi for the baseline, so 3 / 2 = 1.5.
    if stage == 3:
        return 1.5
    # Any other stage number is invalid.
    raise ValueError("stage must be 0, 1, 2, or 3")


# Splits n_params into n_gpus contiguous ranges, as equal as possible. Returns (start, end) pairs.
def shard_bounds(n_params: int, n_gpus: int) -> list[tuple[int, int]]:
    # Each rank gets at least base elements. The first "extra" ranks get one more, so the sizes sum to n_params.
    base, extra = divmod(n_params, n_gpus)
    # Start position of the next shard.
    start = 0
    # Collected (start, end) pairs, one per rank.
    bounds: list[tuple[int, int]] = []
    # Build one range for each rank.
    for rank in range(n_gpus):
        # This rank's size: base, plus one if it is among the first "extra" ranks.
        size = base + (1 if rank < extra else 0)
        # Record the range [start, start + size).
        bounds.append((start, start + size))
        # Move the start forward for the next rank.
        start += size
    # Return all ranges.
    return bounds
    