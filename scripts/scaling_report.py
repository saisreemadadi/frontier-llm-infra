# Reads one result file per world size and prints throughput and scaling efficiency.
"""Scaling report: efficiency = throughput(N) / (N × throughput(1)), using the Day 5 function."""

# Lets type hints be written without quotes.
from __future__ import annotations

# Reads command-line options.
import argparse
# Reads the result files.
import json
# Handles file paths.
from pathlib import Path

# The efficiency formula from Day 5, reused so it is defined once.
from frontier_llm.distributed.ring_math import scaling_efficiency


# Prints one row per result file, sorted by world size.
def main() -> int:
    # Create the argument parser.
    parser = argparse.ArgumentParser(description="Scaling efficiency report")
    # One or more result files, one per world size. Must include a 1-GPU run.
    parser.add_argument("files", nargs="+")
    # Read the arguments.
    args = parser.parse_args()

    # Load every result file.
    runs = [json.loads(Path(f).read_text()) for f in args.files]
    # Sort by number of GPUs, so the table reads from smallest to largest.
    runs.sort(key=lambda r: r["world"])
    # The single-GPU run is the baseline for every efficiency value.
    base = next(r for r in runs if r["world"] == 1)

    # Print the table header.
    print(f"{'GPUs':>5} {'tokens/s':>10} {'step ms':>9} {'ideal tok/s':>12} {'efficiency':>11} {'peak MiB':>9}")
    # One row per run.
    for r in runs:
        # Ideal throughput if the work scaled perfectly.
        ideal = base["tokens_per_s"] * r["world"]
        # Measured efficiency from the Day 5 function.
        eff = scaling_efficiency(base["tokens_per_s"], r["tokens_per_s"], r["world"])
        # Print the row.
        print(
            f"{r['world']:>5} {r['tokens_per_s']:>10.0f} {r['step_ms']:>9.1f} "
            f"{ideal:>12.0f} {eff:>11.2f} {r['peak_mb_rank0']:>9.0f}"
        )
    # Return 0 for success.
    return 0


# Run main only when this file is executed directly.
if __name__ == "__main__":
    # Pass the return value to the operating system as the exit code.
    raise SystemExit(main())
    