# Day 5: Data Parallelism (DDP) and Ring All-Reduce

This study checks three things: the communication formula for ring all-reduce, whether DistributedDataParallel (DDP) gives the same gradients as one large batch, and whether training still converges when the batch is split across processes.

## Setup

- **Laptop:** Windows, CPU, `gloo` backend, 2 processes (world size 2)
- **Colab:** NVIDIA T4 (16 GB), `nccl` backend, 1 process (world size 1)
- **Torch version:** 2.14.1+cu130
- **Model:** `configs/model/mini_gpt_test.yaml` for the equivalence test and laptop runs; `mini_gpt_base.yaml` (100,092,672 parameters) for the communication formulas
- **Code commits:** `bef3e20` for the training and equivalence runs; `5e80a55` for the first 100-step run

## 1. Ring all-reduce: predicted communication cost

In a ring of N GPUs, each GPU sends and receives during two phases:

- **Reduce-scatter (Nâˆ’1 steps):** each GPU sends one chunk of size S/N and adds the chunk it receives.
- **All-gather (Nâˆ’1 steps):** each GPU forwards finished chunks until all GPUs hold the full result.

Bytes sent per GPU: 2 Ã— (Nâˆ’1)/N Ã— S, where S is the gradient size in bytes.

For mini_gpt_base with fp32 gradients, S = 100,092,672 Ã— 4 bytes = 400.4 MB.

| GPUs (N) | Bytes sent per GPU | Transfer time at 12 GB/s (example link) |
|---|---|---|
| 2 | 400.4 MB | 33 ms |
| 4 | 600.6 MB | 50 ms |
| 8 | 700.5 MB | 58 ms |

The transfer times assume a 12 GB/s link and no latency. They are model predictions, not measurements. The time model also adds 2(Nâˆ’1) message latencies, which are negligible at this size.

For comparison, a naive reduction to one root GPU at N = 4 sends 1.2 GB into the root.

**Finding:** the per-GPU traffic stays between 2SÃ—(Nâˆ’1)/N, approaching 2S as N grows. Adding GPUs does not increase what each GPU sends, which is why the ring scales.

## 2. Ring simulation: correctness

`simulate_ring_allreduce` runs both phases on plain Python lists and checks two things:

- every simulated GPU ends with the element-wise sum of all inputs;
- each GPU sends exactly 2(Nâˆ’1)Â·L/N elements, matching the traffic formula.

Result: both checks pass in `tests/distributed/test_ring_math.py`, along with the formula, time model, and efficiency tests.

## 3. DDP gradient equivalence

**Question:** if a batch of 16 is split across 2 processes with 8 each, and their gradients are averaged, do the results match one process on the full batch of 16?

| Measurement | Result |
|---|---|
| Equivalence test, `tests/distributed/test_ddp_equivalence.py` | PASSED |
| Largest absolute gradient difference across all parameters | 1.49 Ã— 10â»â¸ |
| Tolerance in the test | 1 Ã— 10â»âµ |

**Finding:** the difference is at float32 precision, about 1e-8 relative to gradients of order 1. Averaging across processes gives the same gradients as one large batch, when the shards are equal in size.

## 4. Training curves

Each DDP step averages gradients over an effective batch of 16 (2 processes Ã— 8). Logged losses are averaged across processes, and only rank 0 writes them.

### 2 processes, gloo, 300 steps (git_sha bef3e20)

| Step | Loss |
|---|---|
| 0 | 3.3207 |
| 50 | 0.3221 |
| 100 | 0.0418 |
| 150 | 0.0420 |
| 200 | 0.0336 |
| 250 | 0.0347 |
| 300 | 0.0341 |

The loss reaches about 0.04 by step 100 and then changes little. The small rise between steps 200 and 250 is ordinary single-batch noise.

### Other runs

| Run | Steps | Initial loss | Final loss | git_sha |
|---|---|---|---|---|
| 2 processes, gloo | 100 | 3.3207 | 0.0591 | 5e80a55 |
| 2 processes, gloo | 300 | 3.3207 | 0.0341 | bef3e20 |
| 1 process, nccl, Colab T4 | 100 | 3.3173 | 0.0728 | bef3e20 |

The initial losses differ slightly (3.3207 vs 3.3173) because each run samples different windows at the start. Losses are not expected to match across runs. The relevant check is that every run falls from about ln(V) to a low value without diverging.

The 2-process 300-step run reaches 0.034, close to the 0.028 from the single-process Day 3 run at the same step count. The two are not directly comparable: the DDP run uses an effective batch of 16 with different sampling, and the Day 3 run used a single process.

## Interpretation

- **Communication cost is close to constant per GPU**, which is the property that makes ring all-reduce scale.
- **Equal-sized shards with averaged gradients reproduce the large-batch gradient** to float32 precision. DDP's averaging is correct, not just approximately so.
- **Training converges under DDP** on both backends, with no divergence and no loss jumps.
- **Scaling efficiency is not measured.** It needs throughput on 1, 2, and 4 GPUs, which requires a multi-GPU machine.

## What this study does not cover

Multi-GPU measurements are planned for Days 10 and 11 of the 90-day plan, on rented cloud GPUs with at least two devices. Until then, the following are not measured:

- Multi-GPU timing. The ring formulas are predictions, and the 12 GB/s link is an assumed value, not a measured one.
- Throughput on two or four GPUs, so scaling efficiency is unknown. This will be measured on the multi-GPU hardware.
- Real inter-GPU communication. The nccl run used one process, so it tests the code path but not communication between GPUs.
- GPU behavior of the laptop runs. Those use CPU processes, so they test the logic of DDP but not GPU communication.
- Gradient equivalence on the base model. It is checked on a small test model, and the base model is covered only by the formulas.

## Reproduce

```bash
uv run pytest -q tests/distributed
uv run pytest -v tests/distributed/test_ddp_equivalence.py
uv run python scripts/check_ddp_max_diff.py
uv run python scripts/train_ddp.py --world-size 2 --backend gloo --steps 300
python scripts/train_ddp.py --world-size 1 --backend nccl --steps 100   # Colab T4
```
