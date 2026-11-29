# Sweeps batch and sequence length, and compares measured checkpointing savings with the analytic prediction.
"""Does the checkpointing saving scale with batch and sequence? (Day 4 follow-up)."""

# Lets type hints be written without quotes.
from __future__ import annotations

# Reads command-line options such as --batches and --seqs.
import argparse

# The tensor library. We use it for the GPU check and the out-of-memory error type.
import torch

# The config class and the loader.
from frontier_llm.common.config import MiniGPTConfig, load_config
# The JSON logger.
from frontier_llm.common.jsonlog import get_logger
# The analytic memory estimator.
from frontier_llm.training.memory import estimate
# The benchmark function from the Day 4 script. Running this file from the repo root puts scripts/ on the import path.
from ckpt_bench import run_mode

# Number of bytes in one mebibyte.
MB = 2**20


# Runs the sweep and prints one row per batch and sequence combination.
def main() -> int:
    # Creates the command-line parser.
    parser = argparse.ArgumentParser(description="Checkpointing saving vs batch and sequence")
    # The model config to sweep.
    parser.add_argument("--config", default="configs/model/mini_gpt_base.yaml")
    # Batch sizes to try.
    parser.add_argument("--batches", nargs="+", type=int, default=[2, 4, 8])
    # Sequence lengths to try.
    parser.add_argument("--seqs", nargs="+", type=int, default=[256, 512, 1024])
    # Unmeasured steps before timing.
    parser.add_argument("--warmup", type=int, default=2)
    # Measured steps per mode.
    parser.add_argument("--steps", type=int, default=5)
    # Reads the command-line arguments.
    args = parser.parse_args()

    # Creates the JSON logger.
    log = get_logger()
    # This sweep needs a GPU, so exit cleanly without one.
    if not torch.cuda.is_available():
        log.info("skipped", extra={"fields": {"reason": "needs a CUDA GPU"}})
        return 0

    # Load and validate the model config.
    cfg = load_config(args.config, MiniGPTConfig)
    # Print the table header with aligned columns.
    print(
        f"\n{'batch':>5} {'seq':>5} {'none MiB':>9} {'full MiB':>9} "
        f"{'saved MiB':>10} {'predicted':>10} {'ratio':>6} {'overhead':>9}"
    )
    # Go through every batch size.
    for b in args.batches:
        # For each batch size, go through every sequence length.
        for s in args.seqs:
            # Try this combination. A run that runs out of memory is reported, not allowed to stop the sweep.
            try:
                # Measure the no-checkpointing baseline.
                none = run_mode(cfg, "none", b, s, args.warmup, args.steps)
                # Measure full checkpointing at the same batch and sequence.
                full = run_mode(cfg, "full", b, s, args.warmup, args.steps)
            # Out of GPU memory for this combination.
            except torch.cuda.OutOfMemoryError:
                # Report it in the table, so the gap is visible.
                print(f"{b:>5} {s:>5}  out of memory")
                # Free the cached GPU memory so later combinations can run.
                torch.cuda.empty_cache()
                # Move on to the next combination.
                continue

            # Measured saving: baseline peak minus checkpointed peak, in MiB.
            saved = none["peak_mb"] - full["peak_mb"]
            # The analytic activation memory without checkpointing.
            est = estimate(cfg, b, s)
            # The analytic activation memory with full checkpointing.
            ckpt = estimate(cfg, b, s, grad_ckpt=True)
            # The predicted saving, converted from decimal GB to MiB.
            predicted = (est.activations_gb - ckpt.activations_gb) * 1e9 / MB
            # How many times larger the measured saving is than the prediction. A ratio of 1.0 means they match.
            ratio = saved / predicted if predicted else float("nan")
            # Extra step time for full checkpointing, as a percentage of the baseline.
            overhead = (full["step_ms_median"] / none["step_ms_median"] - 1) * 100
            # Print one row of the table.
            print(
                f"{b:>5} {s:>5} {none['peak_mb']:>9.1f} {full['peak_mb']:>9.1f} "
                f"{saved:>10.1f} {predicted:>10.1f} {ratio:>6.2f} {overhead:>+8.1f}%"
            )
            # Log the same numbers as structured JSON for the record.
            log.info("sweep_point", extra={"fields": {
                "batch": b,
                "seq": s,
                "none_mb": round(none["peak_mb"], 1),
                "full_mb": round(full["peak_mb"], 1),
                "saved_mb": round(saved, 1),
                "predicted_mb": round(predicted, 1),
                "overhead_pct": round(overhead, 1),
            }})
    # Return 0 for success.
    return 0


# Run main only when this file is executed directly.
if __name__ == "__main__":
    # Pass main's return value to the operating system as the exit code.
    raise SystemExit(main())
    