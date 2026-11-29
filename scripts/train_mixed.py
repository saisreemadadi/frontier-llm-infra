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
# The training function from the previous file.
from frontier_llm.training.mixed import train

# A small training text. It repeats a few sentences 300 times so the model has something easy to learn.
CORPUS = (
    "The GPU does the math. Weights live in memory. "
    "Mixed precision saves memory and time. "
) * 300


# Runs the script. It returns 0 on success.
def main() -> int:
    # Creates the argument parser with a short description for --help.
    parser = argparse.ArgumentParser(description="fp32 vs bf16 vs fp16 training")
    # --modes takes one or more names. The default is fp32 and bf16.
    parser.add_argument("--modes", nargs="+", default=["fp32", "bf16"])
    # --steps is how many training steps to run for each mode.
    parser.add_argument("--steps", type=int, default=300)
    # --config is the model config file to use.
    parser.add_argument("--config", default="configs/model/mini_gpt_test.yaml")
    # Read the arguments from the command line.
    args = parser.parse_args()

    # Create the JSON logger.
    log = get_logger()
    # Load the model config from the YAML file and check it.
    cfg = load_config(args.config, MiniGPTConfig)
    # A dictionary that will hold one result per mode.
    results = {}
    # Train once for each requested precision.
    for mode in args.modes:
        # Run the training loop for this mode.
        r = train(cfg, CORPUS, mode, steps=args.steps)
        # Save the result under the mode name.
        results[mode] = r
        # Print one structured log line with the summary numbers, rounded for readability.
        log.info(
            "run_done",
            extra={"fields": {
                "mode": mode,
                "initial_loss": round(r.initial, 4),
                "final_loss": round(r.final, 4),
                "peak_mb": round(r.peak_mb, 1),
            }},
        )

    # Print the table header. The < and > set the column alignment and width.
    print(f"\n{'mode':<6} {'initial':>8} {'final':>8} {'converged':>10} {'vs fp32':>10}")
    # Use the fp32 result as the reference for comparison. This is None if fp32 was not run.
    reference = results.get("fp32")
    # Print one row for each mode.
    for mode, r in results.items():
        # Converged means the final loss is under half the starting loss. The last check rejects NaN.
        converged = r.final < 0.5 * r.initial and r.final == r.final  # not NaN
        # Start with an empty difference column.
        diff = ""
        # If fp32 exists and this row is not fp32, compute the relative difference in final loss.
        if reference and mode != "fp32":
            diff = f"{abs(r.final - reference.final) / reference.final:.1%}"
        # Print the row, with the same column widths as the header.
        print(f"{mode:<6} {r.initial:>8.3f} {r.final:>8.3f} {str(converged):>10} {diff:>10}")
    # Return 0 to signal success to the operating system.
    return 0


# Run main only when this file is executed directly, not when it is imported.
if __name__ == "__main__":
    # Pass main's return value to the system as the exit code.
    raise SystemExit(main())
    