# Day 6: ZeRO Stages 1, 2, and 3 (Sharding Math)

This study works out how much memory each GPU needs as training state is sharded across GPUs, and checks the sharding logic on one process. The memory figures come from formulas, and the sharded optimizer is checked against standard AdamW. No multi-GPU communication was measured.

## Setup

- **Hardware:** Windows laptop, CPU only. No GPU was used.
- **Model sizes:** base model (100,092,672 parameters) on 4 GPUs; a 7.5B-parameter example on 64 GPUs, taken from the ZeRO paper
- **Memory accounting:** 2 bytes fp16 weights, 2 bytes fp16 gradients, and 12 bytes optimizer states (fp32 master weights, Adam first and second moments), for 16 bytes per parameter
- **Code commit:** to be filled in after commit

## 1. Per-GPU memory by stage

Each stage divides only the components it shards:

| Stage | Formula per GPU (bytes per parameter) | What is sharded |
|---|---|---|
| 0 (data parallel) | 16Ψ | nothing |
| 1 | 4Ψ + 12Ψ/N | optimizer states |
| 2 | 2Ψ + 14Ψ/N | optimizer states, gradients |
| 3 | 16Ψ/N | optimizer states, gradients, weights |

Ψ is the parameter count and N is the number of GPUs.

### Base model, N = 4

| Stage | Params GB | Grads GB | Optim GB | Total GB |
|---|---|---|---|---|
| DP (0) | 0.200 | 0.200 | 1.201 | 1.601 |
| ZeRO-1 | 0.200 | 0.200 | 0.300 | 0.701 |
| ZeRO-2 | 0.200 | 0.050 | 0.300 | 0.551 |
| ZeRO-3 | 0.050 | 0.050 | 0.300 | 0.400 |

### Worked example, 7.5B parameters, N = 64

| Stage | Params GB | Grads GB | Optim GB | Total GB |
|---|---|---|---|---|
| DP (0) | 15.000 | 15.000 | 90.000 | 120.000 |
| ZeRO-1 | 15.000 | 15.000 | 1.406 | 31.406 |
| ZeRO-2 | 15.000 | 0.234 | 1.406 | 16.641 |
| ZeRO-3 | 0.234 | 0.234 | 1.406 | 1.875 |

These totals match the ZeRO paper's figures for the same model: 120, 31.4, 16.6, and 1.9 GB.

**Finding:** the largest single reduction comes from stage 1. Optimizer states are 12 of the 16 bytes per parameter, so sharding them removes 75% of the replicated state. Stages 2 and 3 then remove the gradient and weight copies.

## 2. Predicted vs measured

| Quantity | Predicted | Measured | Result |
|---|---|---|---|
| ZeRO-1 total, base model, N=4 | 0.701 GB | 0.701 GB | match |
| ZeRO-3 total, base model, N=8 | 0.200 GB | 0.200 GB | match |
| ZeRO-3 communication vs data parallel | 1.5× | 1.5× (formula) | match |
| Sharded vs full AdamW, 3 steps | max difference < 1e-6 | passed, test `test_sharded_adamw_matches_full_adamw` | match |

The ZeRO-3 communication figure comes from the formula, not a measurement: stage 3 gathers weights in forward (Ψ), gathers them again in backward (Ψ), and reduce-scatters gradients (Ψ), for 3Ψ versus 2Ψ in data parallel.

## 3. Sharded AdamW simulation

A single-process simulator (`zero_sim.py`) splits the flat parameter vector across 4 simulated ranks. Each rank holds the optimizer state for its own shard only. The simulator averages the gradients, updates each shard, and gathers the shards back.

- **Equivalence:** over 3 steps on a 1001-element vector (an uneven split), the sharded result matches standard AdamW to within 1e-6 at every element.
- **Optimizer state per rank:** each rank holds exactly 2 values per parameter in its shard (first and second moments). With 1000 parameters on 4 ranks, each rank holds 500 values, which is one quarter of the total.

**Finding:** the math of sharding is correct for the optimizer update. The simulation does not test communication, so it does not show whether the shards are cheap to exchange.

## Interpretation

- Stage 1 is the best starting point. It removes the largest share of memory and adds no communication over data parallelism.
- Stage 2 removes gradient replication. It also keeps communication unchanged, since the gradient reduce-scatter replaces the all-reduce at the same volume.
- Stage 3 removes weight replication, at a cost of 1.5× communication volume. It is the stage needed when weights alone do not fit.
- The table counts model states only. Activations, logits, and temporary gather buffers are not included, so a configuration that fits the table can still run out of memory.

## Limits

- **Model states only.** Activations, the logits (Day 2), and temporary gather buffers are excluded.
- **No multi-GPU runs.** The simulation runs on one process, so it checks the sharding logic but not communication cost or overlap with compute.
- **Communication is a formula.** The 1.5× figure is derived, not measured.
- **Scaling and timing are not measured.** Those are planned for Days 10 and 11 on rented cloud GPUs.

## Reproduce

```bash
uv run pytest -q tests/distributed/test_zero_math.py tests/distributed/test_zero_sim.py
uv run python scripts/zero_table.py
```
