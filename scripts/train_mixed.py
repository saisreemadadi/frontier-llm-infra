# A command-line script that trains the model in several precisions and compares the results.
"""Train the same model in several precisions and check that each one converges."""

# Lets type hints be written without quotes.
from __future__ import annotations

# Reads command-line arguments such as --modes and --steps.
import argparse

# The config class and the loader that reads YAML into it.
from frontier_llm.common.config import MiniGPTConfig, load_config
# The JSON logger that prints structured results.
from frontier_llm.common.jsonlog import get_logger
# The training function from the training module.
from frontier_llm.training.mixed import train

# A small training text. It repeats three sentences 300 times so the model has an easy pattern to learn.
CORPUS = (
    "The GPU does the math. Weights live in memory. "
    "Mixed precision saves memory and time. "
) * 300


# Runs the script. It returns 0 on success.
def main() -> int:
    # Creates the argument parser, with a short description shown by --help.
    parser = argparse.ArgumentParser(description="fp32 vs bf16 vs fp16 training")
    # --modes takes one or more precision names. The default is fp32 and bf16.
    parser.add_argument("--modes", nargs="+", default=["fp32", "bf16"])
    # --steps is how many training steps to run for each mode.
    parser.add_argument("--steps", type=int, default=300)
    # --config is the model config file to use.
    parser.add_argument("--config", default="configs/model/mini_gpt_test.yaml")
    # Reads the command-line arguments into the args object.
    args = parser.parse_args()

    # Creates the JSON logger.
    log = get_logger()
    # Loads the model config from YAML and checks it against the config rules.
    cfg = load_config(args.config, MiniGPTConfig)
    # An empty dictionary that will hold one result per mode, keyed by mode name.
    results = {}
    # Runs the training loop once for each requested precision.
    for mode in args.modes:
        # Runs training for this mode and returns its losses and peak memory.
        r = train(cfg, CORPUS, mode, steps=args.steps)
        # Saves the result under this mode's name.
        results[mode] = r
        # Prints one structured log line with the summary numbers, rounded for readability.
        log.info(
            "run_done",
            extra={"fields": {
                "mode": mode,
                "initial_loss": round(r.initial, 4),
                "final_loss": round(r.final, 4),
                "peak_mb": round(r.peak_mb, 1),
            }},
        )

    # Prints the table header. The < and > set left or right alignment and the column width.
    print(f"\n{'mode':<6} {'initial':>8} {'final':>8} {'converged':>10} {'|Δ| nats':>10}")
    # The fp32 result is the reference for comparison. It is None if fp32 was not run.
    reference = results.get("fp32")
    # Prints one row for each mode that was run.
    for mode, r in results.items():
        # Converged means the final loss is under half the starting loss.
        # The second check rejects NaN, because NaN is the only value not equal to itself.
        converged = r.final < 0.5 * r.initial and r.final == r.final
        # Starts with an empty difference column, which fp32 keeps.
        diff = ""
        # For any mode other than fp32, when fp32 was run, compute the absolute difference in final loss.
        # Absolute difference is used because relative difference is misleading when losses are near zero.
        if reference and mode != "fp32":
            diff = f"{abs(r.final - reference.final):.4f}"
        # Prints the row, using the same column widths as the header.
        print(f"{mode:<6} {r.initial:>8.3f} {r.final:>8.3f} {str(converged):>10} {diff:>10}")
    # Returns 0 to tell the operating system the script succeeded.
    return 0


# Runs main only when this file is executed directly, not when it is imported by another file.
if __name__ == "__main__":
    # Passes main's return value to the operating system as the exit code.
    raise SystemExit(main())
    