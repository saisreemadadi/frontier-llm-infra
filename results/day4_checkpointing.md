# Day 4: Activation Checkpointing

This study measures how much GPU memory activation checkpointing saves on a 100M-parameter Mini-GPT, what it costs in step time, and why the measured results differ from a simple activation-memory formula.

## Setup

- **Hardware:** Google Colab, NVIDIA T4 (16 GB)
- **Software:** torch version 2.14.1+cu130, fp16 autocast, AdamW
- **Model:** `configs/model/mini_gpt_base.yaml` (100,092,672 parameters, 12 layers, dim 768, 12 query heads, 4 KV heads, SwiGLU width 2048)
- **Modes:**
  - `none`: no checkpointing
  - `selective`: recompute only the attention core during backward
  - `full`: recompute each transformer block during backward
- **Timing:** 3 warmup steps, then 10 timed steps per mode. The median is reported. Two independent runs were made.
- **Memory:** peak `torch.cuda.max_memory_allocated()` during the timed steps.

Predicted saving comes from the analytic activation model in `src/frontier_llm/training/memory.py`, using the standard estimate of 34·s·b·h bytes per layer without checkpointing and 2·s·b·h with full checkpointing.

## 1. Main benchmark (batch 4, seq 512)

| Mode | Peak MiB | Saved MiB | Step ms, run 1 / run 2 | Overhead, run 1 / run 2 |
|---|---|---|---|---|
| none | 3418.5 | 0.0 | 141.5 / 140.5 | baseline |
| selective | 3421.0 | -2.5 | 142.3 / 141.8 | +0.6% / +0.9% |
| full | 2322.4 | 1096.1 | 170.0 / 171.2 | +20.2% / +21.8% |

- Peak memory was identical across both runs.
- Step time varied by about 1%.
- Predicted full-checkpoint saving: 576 MiB. **Measured: 1096 MiB, about 1.9× the prediction.**
- Predicted full overhead: about +33%. **Measured: about +21%.**
- Selective saved no memory. Fused attention never stores the full score matrix, so the term the formula counts is absent.

## 2. Where the saved memory comes from

A saved-tensor probe (`scripts/saved_tensors_probe.py`) records every tensor autograd keeps for backward, at batch 4, seq 512. Non-parameter tensors total **1454.7 MiB**.

| Saved tensor group | MiB | Likely source |
|---|---|---|
| autocast fp16 weight copies | 318.0 | Real fp16 weight copies (about 135 MiB) plus fp16 copies of flattened linear inputs |
| (4, 512, 768) fp32 | 300.0 | Residual stream and fp32 RMSNorm copies |
| (4, 512, 2048) fp16 | 288.0 | MLP gate, up, and SiLU outputs |
| (2048, 32000) fp32 | 250.0 | Logits upcast for cross-entropy, outside the blocks |
| (4, 12, 512, 64) fp16 | 144.0 | Queries, expanded keys and values, attention output |
| (2048, 2048) fp16 | 96.0 | Flattened input to the output projection in the MLP |
| (768, 32000) fp16 | 46.9 | lm_head weight copy, outside the blocks |
| (768, 256) fp16 | 9.0 | Key and value weight copies |
| all other groups | 2.8 | Norm statistics, masks, indices |

**Reconciliation.** Tensors outside the blocks (logits and lm_head copy, about 303 MiB) are not affected by checkpointing. Full checkpointing keeps each block's input (12 × 6 MiB fp32 residual stream, about 72 MiB). The predicted net saving is therefore about 1454.7 − 303 − 72 ≈ 1080 MiB, which is within 2% of the measured 1096 MiB.

**Why the formula underestimates.** The formula gives about 51 MiB per layer for block activations. The probe shows about 96 MiB per layer. The missing amounts are:
- fp32 copies in the normalization path, where the formula assumes bf16
- separate fp16 copies of each linear layer's input under autocast
- weight copies, which do not depend on batch or sequence length
- a 2048-wide MLP, not the 4h width the formula assumes

## 3. Batch and sequence sweep

Settings: 2 warmup and 5 timed steps per mode. These settings are shorter than the main benchmark, so the overhead values below are less precise.

| Batch | Seq | Tokens | None MiB | Full MiB | Saved MiB | Predicted MiB | Ratio | Full overhead |
|---|---|---|---|---|---|---|---|---|
| 2 | 256 | 512 | 2170.6 | 1818.5 | 352.1 | 144.0 | 2.45 | +60.1% |
| 2 | 512 | 1024 | 2610.4 | 1984.6 | 625.8 | 288.0 | 2.17 | +24.4% |
| 2 | 1024 | 2048 | 3415.3 | 2326.4 | 1088.9 | 576.0 | 1.89 | +19.0% |
| 4 | 256 | 1024 | 2609.7 | 1984.6 | 625.0 | 288.0 | 2.17 | +32.0% |
| 4 | 512 | 2048 | 3413.8 | 2326.4 | 1087.4 | 576.0 | 1.89 | +18.3% |
| 4 | 1024 | 4096 | 5181.4 | 3137.2 | 2044.1 | 1152.0 | 1.77 | +20.7% |
| 8 | 256 | 2048 | 3413.1 | 2326.4 | 1086.7 | 576.0 | 1.89 | +20.1% |
| 8 | 512 | 4096 | 5179.9 | 3137.2 | 2042.6 | 1152.0 | 1.77 | +20.8% |
| 8 | 1024 | 8192 | 8914.2 | 5062.6 | 3851.6 | 2304.0 | 1.67 | +20.8% |

**Rerun at batch 2, seq 256 with the main benchmark settings (3 warmup, 10 timed):**

| Mode | Peak MiB | Saved MiB | Step ms | Overhead |
|---|---|---|---|---|
| none | 2176.8 | 0.0 | 64.3 | baseline |
| selective | 2178.3 | -1.5 | 75.6 | +17.6% |
| full | 1819.0 | 357.8 | 104.2 | +62.0% |

The rerun confirms the sweep's +60.1% at 512 tokens, so the high overhead is not measurement noise.

## 4. Findings

**Memory saving depends on total tokens (batch × sequence), not on how they are split.** Configurations with the same token count save nearly the same amount. The measured saving fits roughly 170 + 0.45·T MiB, where T is the number of tokens. The formula gives 0.28·T MiB with no fixed term. The fitted line is within about 15% of the 512-token measurements and within about 1% at 2048 tokens and above.

**The measured-to-predicted ratio falls with size.** It decreases from 2.45 at 512 tokens to 1.67 at 8192 tokens. The fixed term (about 170 MiB, likely the autocast weight copies) explains the high ratio at small sizes. The per-token term, about 1.6×, explains the asymptotic ratio. The 1.9× seen at 2048 tokens is one point on this curve, not a constant factor.

**Full-checkpoint step overhead depends on size.** It is about 60% at 512 tokens and 18–21% at 2048 tokens and above. The +21% from the main benchmark applies only to the larger sizes.

**Selective checkpointing costs little at large sizes but more at small ones.** At 2048 tokens its overhead is under 1%. At 512 tokens it is 17.6%. Selective recomputes only the attention core, so its extra arithmetic is small. The extra cost at small sizes is not explained by recomputed FLOPs.

**Selective saves no memory on this hardware.** Fused scaled-dot-product attention already avoids storing the score matrix, so there is nothing for selective checkpointing to recover.

**The logits are the largest unrecoverable cost.** The fp32 logits are about 1 GB at 8192 tokens. Checkpointing leaves them in memory, so their share of the peak grows with token count. This is why the savings ratio keeps falling.

## 5. Interpretation (not yet verified)

**Small-size overhead.** At 512 tokens each GPU kernel does little work, so the GPU often finishes before the CPU can launch the next kernel. Under that condition, step time is set by kernel launch and Python overhead rather than arithmetic. Recomputation repeats those launches, so a full re-forward costs much more time than its FLOP count suggests. This explanation predicts that CPU-side launch time is a large share of step time at 512 tokens and a small share at 2048 tokens. A `torch.profiler` run at both sizes would test it.

## 6. What this study does not cover

- A single GPU (T4). Hopper-class GPUs have different launch costs and memory bandwidth.
- Only fp16 autocast. bf16 was not measured on this hardware.
- Sweep timings use few steps. The sweep's overhead values, except the rerun, have not been repeated with the main benchmark settings.
- The profiler test has not been run.
- No training to convergence with checkpointing. Gradient equivalence is tested, but the effect on long training runs is not measured.

## Reproduce

```bash
python scripts/ckpt_bench.py --batch 4 --seq 512
python scripts/saved_tensors_probe.py
python scripts/ckpt_sweep.py
```