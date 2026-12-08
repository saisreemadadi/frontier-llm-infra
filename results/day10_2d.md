# Day 10: 2D Parallelism (Tensor Parallel × FSDP)

This study checks that tensor parallelism (Day 8) combined with FSDP sharding (Day 7) reproduces unsharded training on real GPUs, and measures the interconnect that the tensor-parallel collectives run on. The run used two GPUs, so only the tensor-parallel layout (tp = 2, dp = 1) was measured. The four-GPU grid (dp = 2, tp = 2) was not run.

## Setup

- **Platform:** Kaggle notebook, free quota, $0
- **GPUs:** 2 × NVIDIA Tesla T4 (16 GB each), no NVLink
- **Interconnect:** `PHB` between GPU 0 and GPU 1 (traffic crosses the PCIe host bridge, not NVLink)
- **Software:** torch 2.11.0+cu130, CUDA 13.0, NCCL backend, Linux, Python 3.13
- **Laptop regression check:** Windows, CPU, torch from uv.lock. Day 8 tensor-parallel tests: 3 passed after the Day 10 group change.
- **Model:** `configs/model/mini_gpt_test.yaml` (77,248 parameters, 4 query heads, 2 KV heads, FFN width 128)
- **Training:** 5 steps, fixed batch of 16 sequences × 16 tokens, same batch on every rank in the tensor-parallel group, unsharded reference trained alongside
- **Code commit:** f6cd6b4 (Day 10 files, pushed before the run)

## 1. Interconnect and all-reduce (pod_preflight)

The preflight all-reduces a buffer the size of the base model's fp32 gradients, 400.4 MB, and times ten calls after warmup.

| Quantity | Predicted | Measured |
|---|---|---|
| All-reduce time, 400 MB fp32, 2 GPUs | 33.4 ms at 12 GB/s (example link) | 98.6 ms |
| Bus bandwidth | 12 GB/s (example link) | 4.06 GB/s |

**Finding:** the measured link is about one third of the example. The `PHB` topology explains it: each all-reduce is routed through the CPU's PCIe host bridge. The value is an effective rate for this preflight on this machine, not a hardware peak.

**Why it matters:** tensor parallelism runs four all-reduces per block, on activations rather than gradients. On this link those collectives set the cost of the parallel layout, so a tensor-parallel degree on a PCIe link should be kept small. Day 8's traffic formula gave 151 MB per step per GPU for the base model at N = 2. At 4.06 GB/s, that traffic alone would take about 37 ms per step, before compute.

## 2. Loss parity with unsharded training (2 GPUs, tp = 2)

| Step | Unsharded | 2D (tp = 2) | Gap |
|---|---|---|---|
| 1 | 3.933187 | 3.933187 | 0 |
| 2 | 3.690441 | 3.690441 | 0 |
| 3 | 3.557087 | 3.557088 | 4.77e-07 |
| 4 | 3.356190 | 3.356190 | 0 |
| 5 | 3.082322 | 3.082322 | 0 |

- **Maximum loss gap over 5 steps:** 4.77e-07, at step 3 only. The other steps match to the printed digits.
- **Test:** `test_2d_matches_unsharded_training[2-2]` passed, with the threshold of 1e-4.

**Finding:** the sharded run reproduces unsharded training to float32 rounding. The one nonzero gap is the size of the rounding difference seen on Days 5 and 8, and it comes from the order of floating-point sums inside the collectives.

## 3. Memory per rank

| Layout | Local parameters per rank | Share of full model | Predicted |
|---|---|---|---|
| tp = 2, dp = 1 (2 GPUs) | 40,384 | 52.3% | 40,384 (52%) |
| tp = 2, dp = 2 (4 GPUs) | not measured | not measured | 20,192 (26%) |

**Finding:** the measured count matches the prediction exactly. The 52% share is above 50% because the norms and the embedding are replicated on each tensor-parallel rank, not split. The four-GPU prediction depends on the data-parallel split, which this run did not exercise.

## 4. Test results

| Test | Result |
|---|---|
| Day 8 tensor-parallel tests, Kaggle (Linux, 2 GPUs) | 3 passed |
| Day 8 tensor-parallel tests, laptop (Windows, CPU) | 3 passed |
| 2D parity, tp = 2 on 2 GPUs | passed |
| 2D parity, dp = 2 and tp = 2 on 4 GPUs | skipped: needs 4 GPUs |

## 5. Interpretation

- **Correctness:** tensor-parallel training on two real GPUs matches unsharded training to float32 rounding, over five steps.
- **Memory:** each rank stores 52% of the model, as the formula predicts.
- **Communication:** the link is PCIe, and the all-reduce runs at about 4 GB/s effective. This is the main constraint for tensor parallelism on this hardware.
- **Scope:** only the tensor-parallel axis was tested. The data-parallel (FSDP) axis across replicas is not exercised by a 2-GPU run, since dp = 1 here.

## 6. Limits

- **Four-GPU grid not measured.** The dp = 2, tp = 2 layout needs four GPUs, which were not available.
- **FSDP sharding across replicas not measured.** With dp = 1, FSDP has nothing to shard across, so the memory result reflects tensor parallelism only.
- **Five steps on a 77k-parameter model.** The run checks correctness, not training quality or throughput.
- **fp32 only.** Mixed precision under 2D sharding is not tested.
- **One interconnect.** The PCIe result does not apply to NVLink. A run on NVLink hardware would show a different all-reduce time.
- **Throughput and scaling efficiency not measured.** Day 11 covers them.

## 7. Reproduce

```bash
torchrun --standalone --nproc_per_node=2 scripts/pod_preflight.py
python -m pytest -q tests/distributed/test_tensor_parallel.py
torchrun --standalone --nproc_per_node=2 scripts/train_2d.py --tp 2 --steps 5 --out runs/2d_tp2.json
python -m pytest -v tests/distributed/test_2d_parity.py -rs
```
