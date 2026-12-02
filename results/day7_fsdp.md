# Day 7: FSDP (FULL_SHARD) Wrapper and Parity with DDP

This study checks that PyTorch's Fully Sharded Data Parallel (FSDP) wrapper runs on CUDA and reproduces DDP training when sharding is off. Real sharding, meaning parameters split across two or more ranks, has not yet been measured. It needs two GPUs.

## Setup

- **Colab:** NVIDIA T4 (16 GB), one process, nccl backend. Torch version: 2.14.1+cu130. 
- **Laptop:** Windows, CPU. FSDP does not run on CPU in this torch version, so the parity test is skipped there.
- **Model:** `configs/model/mini_gpt_test.yaml` with a 50-token vocabulary (77,248 parameters)
- **Training:** 10 steps, AdamW, lr 1e-2, weight decay 0, fixed batch of 16 sequences of 16 tokens, seed 0 for weights
- **Code commit:** to be filled in after commit

## 1. What was measured

The worker trains the same model twice on the same batch: once with DDP, once with FSDP. After each step it records the loss. At the end it saves the full weights and the number of parameters each rank stores.

| Check | Predicted | Measured (T4, 1 rank) | Status |
|---|---|---|---|
| DDP parameters per rank | 77,248 | 77,248 | match |
| FSDP parameters per rank, 1 rank | 77,248 | 77,248 | match, but FSDP ran as NO_SHARD |
| Max loss gap over 10 steps | below 1e-5 | 0.00e+00 | wrapper matches DDP on CUDA |
| Max weight gap after 10 steps | below 1e-5 | 0.00e+00 | wrapper matches DDP on CUDA |
| Final loss, both modes | not predicted | 2.0044 | identical |
| FSDP parameters per rank, 2 ranks | 38,624 | not yet measured | needs two GPUs |
| Real sharded parity, 2 ranks | below 1e-5 | not yet measured | needs two GPUs |

## 2. What the zero gaps mean

PyTorch printed this warning during the run:

```
FSDP is switching to use NO_SHARD instead of ShardingStrategy.FULL_SHARD since the world size is 1.
```

With one rank there is nothing to shard across, so FSDP ran as a plain replica. That explains both results:

- The parameter counts match DDP (77,248 each), because every rank still holds everything.
- The gaps are exactly zero, because the two modes run the same computation.

So the zero gaps confirm two things: the FSDP wrapper runs on CUDA, and it does not change training when sharding is off. They do not confirm sharded parity.

The `FutureWarning` messages about `state_dict_type` deprecation come from the installed torch version. They do not affect these results.

## 3. Interpretation

- The FSDP wrapper works on CUDA and reproduces DDP exactly in the single-rank case.
- Sharding is disabled automatically for one rank, so this run does not test it.
- The claims that matter for sharding (about half the parameters per rank, and matching losses and weights across two ranks) are untested until the two-GPU run.
- The laptop cannot run FSDP, so the parity test is skipped there by design.

## 4. Expected results once two GPUs are available

These are predictions, to be checked on the two-GPU run:

- FSDP parameters per rank on 2 ranks: about 38,624, half the DDP count. The formula is 16 bytes Ã— Î¨ / N for static state, and the parameter count per rank is Î¨ / N.
- Losses at each step match DDP within 1e-5, and final weights match within 1e-5. Small differences come from the order of floating-point sums inside reduce-scatter and all-gather.
- Transient peak during forward and backward is roughly one block's parameters (about 25 MB in fp32 for the base model), not the whole model.

## 5. Limits

- **Sharding is untested.** The two-rank parity check needs two GPUs and is skipped on single-GPU hardware.
- **Transient peak memory is computed, not measured.** Measuring it needs a GPU memory profiler on a multi-rank run.
- **Communication cost is not measured.** The three collectives per step (all-gather forward, all-gather backward, reduce-scatter) are described, not timed.
- **Parity is checked in fp32 only.** Mixed precision inside FSDP is not tested.
- **Deprecated APIs.** The worker uses `FSDP.state_dict_type`, which PyTorch has deprecated in favor of `get_state_dict`. It works in this environment, but it should be migrated before the code is relied on across torch versions.

## 6. Reproduce

Single GPU (wrapper and code path):

```bash
python scripts/fsdp_parity.py --world-size 1 --backend nccl
```

Two GPUs (real sharding), planned:

```bash
python -m pytest -v tests/distributed/test_fsdp_parity.py
python scripts/fsdp_parity.py --world-size 2 --backend nccl
```

Laptop: the parity test is skipped, and `fsdp_parity.py` exits with a message asking for `--backend nccl`.
