# Measures peak VRAM and median step time for each checkpointing mode, on one GPU.
"""Activation checkpointing: VRAM saved vs step-time cost (Lesson 25)."""

# Lets type hints be written without quotes.
from __future__ import annotations

# Reads command-line options such as --batch and --seq.
import argparse
# Runs garbage collection between modes, so memory from one run doesn't leak into the next.
import gc
# Computes the median, which is less affected by one slow step than the mean.
import statistics

# The tensor library.
import torch
# Functional helpers, used for the loss.
import torch.nn.functional as F

# The config class and the loader.
from frontier_llm.common.config import MiniGPTConfig, load_config
# The JSON logger.
from frontier_llm.common.jsonlog import get_logger
# The timer that synchronizes the GPU before and after the block it measures.
from frontier_llm.common.timing import timer
# The model being benchmarked.
from frontier_llm.model.transformer import MiniGPT
# The helper that sets the checkpoint mode.
from frontier_llm.training.checkpointing import set_checkpoint_policy
# The analytic estimator, used to predict the saving.
from frontier_llm.training.memory import estimate

# Number of bytes in one mebibyte (MiB).
MB = 2**20


# Runs warmup and timed training steps for one checkpoint mode, then returns its numbers.
def run_mode(cfg: MiniGPTConfig, mode: str, batch: int, seq: int, warmup: int, steps: int) -> dict:
    # Use the same seed every time, so each mode starts from identical weights.
    torch.manual_seed(0)
    # Build the model and move it to the GPU.
    model = MiniGPT(cfg).cuda()
    # Apply this run's checkpointing mode.
    set_checkpoint_policy(model, mode)
    # The optimizer, so the measurement includes optimizer states as in real training.
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=True)
    # Loss scaler for fp16 autocast. It prevents small gradients from rounding to zero.
    scaler = torch.amp.GradScaler("cuda")
    # Random input token ids. Real text isn't needed to measure memory and time.
    x = torch.randint(0, cfg.vocab_size, (batch, seq), device="cuda")
    # Random target token ids, the same shape as the input.
    y = torch.randint(0, cfg.vocab_size, (batch, seq), device="cuda")

    # One complete training step: forward, loss, backward, and optimizer update.
    def step() -> None:
        # Run the forward pass in fp16 to match the T4's supported precision.
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(x)
        # Compute the loss in fp32, since cross-entropy needs the extra precision.
        loss = F.cross_entropy(logits.float().view(-1, cfg.vocab_size), y.view(-1))
        # Clear the previous gradients and free their memory.
        opt.zero_grad(set_to_none=True)
        # Scale the loss, then run backward. Checkpointed layers recompute here.
        scaler.scale(loss).backward()
        # Unscale the gradients and update the weights, skipping the update if values overflowed.
        scaler.step(opt)
        # Adjust the loss scale for the next step.
        scaler.update()

    # Run warmup steps that are not measured. These allocate optimizer states and warm up the GPU kernels.
    for _ in range(warmup):
        step()
    # Wait for all queued GPU work to finish before starting measurements.
    torch.cuda.synchronize()
    # Clear the peak counter so the reading covers only the timed steps.
    torch.cuda.reset_peak_memory_stats()

    # Empty list for the time of each measured step.
    times: list[float] = []
    # Run and time each measured step.
    for _ in range(steps):
        # The timer synchronizes the GPU before and after, so it measures real compute time.
        with timer("cuda") as t:
            step()
        # Save this step's time in seconds.
        times.append(t["seconds"])

    # Read the highest memory used during the timed steps, converted to MiB.
    peak_mb = torch.cuda.max_memory_allocated() / MB
    # Package the results for this mode.
    result = {
        "mode": mode,
        "peak_mb": peak_mb,
        "step_ms_median": statistics.median(times) * 1000,
    }
    # Drop references to the model and optimizer so their memory can be freed.
    del model, opt, scaler, x, y
    # Run Python's garbage collector to free unreferenced objects.
    gc.collect()
    # Return the cached GPU memory to the driver, so the next mode starts clean.
    torch.cuda.empty_cache()
    # Return the results.
    return result


# Runs all three modes and prints the comparison table.
def main() -> int:
    # Create the command-line parser.
    parser = argparse.ArgumentParser(description="Activation checkpointing benchmark")
    # The model config. The base config is about 100M parameters.
    parser.add_argument("--config", default="configs/model/mini_gpt_base.yaml")
    # Examples per step.
    parser.add_argument("--batch", type=int, default=4)
    # Tokens per example.
    parser.add_argument("--seq", type=int, default=512)
    # Unmeasured steps before timing starts.
    parser.add_argument("--warmup", type=int, default=3)
    # Measured steps per mode.
    parser.add_argument("--steps", type=int, default=10)
    # Read the command-line arguments.
    args = parser.parse_args()

    # Create the JSON logger.
    log = get_logger()
    # This benchmark needs a GPU. Exit cleanly if there isn't one.
    if not torch.cuda.is_available():
        log.info("skipped", extra={"fields": {"reason": "needs a CUDA GPU"}})
        return 0

    # Load and validate the model config.
    cfg = load_config(args.config, MiniGPTConfig)
    # Run each mode and store its results by name.
    results = {
        m: run_mode(cfg, m, args.batch, args.seq, args.warmup, args.steps)
        for m in ["none", "selective", "full"]
    }
    # The no-checkpointing run is the baseline for comparisons.
    base = results["none"]

    # Predicted activation saving for full checkpointing, in GB, from the analytic model.
    pred_gb = (
        estimate(cfg, args.batch, args.seq).activations_gb
        - estimate(cfg, args.batch, args.seq, grad_ckpt=True).activations_gb
    )
    # Print a table header with aligned columns.
    print(f"\n{'mode':<10} {'peak MiB':>10} {'saved MiB':>10} {'step ms':>10} {'overhead':>10}")
    # Print one row per mode.
    for mode, r in results.items():
        # Memory saved relative to the baseline, in MiB.
        saved = base["peak_mb"] - r["peak_mb"]
        # Extra step time relative to the baseline, as a percentage.
        overhead = (r["step_ms_median"] / base["step_ms_median"] - 1) * 100
        # Print the row with the chosen column widths.
        print(
            f"{mode:<10} {r['peak_mb']:>10.1f} {saved:>10.1f} "
            f"{r['step_ms_median']:>10.1f} {overhead:>+9.1f}%"
        )
    # Print the prediction in MiB, so it can be compared with the table above.
    print(f"\npredicted full-checkpoint saving: {pred_gb * 1e9 / MB:.1f} MiB")

    # Log all results as structured JSON for the record.
    log.info("ckpt_bench_done", extra={"fields": {
        "batch": args.batch,
        "seq": args.seq,
        "results": results,
        "predicted_full_saving_mib": round(pred_gb * 1e9 / MB, 1),
    }})
    # Return 0 for success.
    return 0


# Run main only when this file is executed directly.
if __name__ == "__main__":
    # Pass main's return value to the operating system as the exit code.
    raise SystemExit(main())
    