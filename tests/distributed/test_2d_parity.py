# Runs the 2D training check on real GPUs and asserts losses match unsharded training. Skips without enough GPUs.
"""2D parity test: tensor parallel x FSDP against unsharded training."""

# Runs the training script as a child process.
import json
import subprocess
import sys
# Handles file paths.
from pathlib import Path

# Pytest markers and skip helper.
import pytest
# Used to check how many GPUs are available.
import torch

# The repository root, three levels up from this file.
ROOT = Path(__file__).resolve().parents[2]


# Runs each layout: 2 GPUs as tp=2 only, and 4 GPUs as a full 2 × 2 grid.
@pytest.mark.parametrize("nproc,tp", [(2, 2), (4, 2)])
def test_2d_matches_unsharded_training(tmp_path, nproc, tp):
    # Skip if this machine does not have enough GPUs for the layout.
    if not torch.cuda.is_available() or torch.cuda.device_count() < nproc:
        pytest.skip(f"needs {nproc} CUDA GPUs")
    # Where the training script writes its results.
    out = tmp_path / "2d.json"
    # Launch one process per GPU with torchrun, using this Python environment.
    subprocess.run(
        [
            sys.executable, "-m", "torch.distributed.run",
            "--standalone", f"--nproc_per_node={nproc}",
            str(ROOT / "scripts/train_2d.py"),
            "--tp", str(tp), "--steps", "5", "--out", str(out),
        ],
        check=True,
        cwd=ROOT,
    )
    # Read the results the script wrote.
    r = json.loads(out.read_text())
    # Losses at every step must match unsharded training within 1e-4.
    for a, b in zip(r["losses_2d"], r["losses_ref"]):
        assert abs(a - b) < 1e-4
    # Each rank stores a fraction of the model. The prediction is 52% for 2 GPUs and 26% for 4 GPUs.
    limit = 0.6 if nproc == 2 else 0.3
    assert r["local_numel"] / r["total_numel"] < limit
    