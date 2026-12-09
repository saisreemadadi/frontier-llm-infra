# frontier-llm-infra

A from-scratch study of LLM training and inference systems. It covers memory accounting, mixed-precision training, activation checkpointing, data parallelism, ZeRO and FSDP sharding, tensor parallelism, a 2D layout that combines the two, mixture-of-experts routing, pipeline scheduling, and the NCCL collectives underneath all of them. It also includes a quantized serving benchmark against vLLM, which is still in progress.

The goal is to explain each number, not only report it. Every measured result is checked against a formula, and where the formula is wrong or incomplete, the README says so and gives the reason. Predictions are written down before each run.

## Status

| Component | State |
|---|---|
| Typed configuration with strict validation | Done |
| Checkpoint manifest with a format version | Done |
| GPU-safe timing and structured JSON logging | Done |
| Training memory model | Done, measured on T4 |
| Mini-GPT architecture (RMSNorm, RoPE, GQA, SwiGLU, tied embeddings) | Done |
| Mixed-precision training (fp32, bf16, fp16) | Done, measured on T4 and CPU |
| Activation checkpointing (selective and full) | Done, measured on T4 |
| Data parallelism (DDP) and ring all-reduce model | Done, equivalence on CPU, scaling on two T4s |
| ZeRO memory model and sharded AdamW | Done, formulas and single-process simulation |
| FSDP wrapper | Done on one T4 (sharding disabled for one rank); two-rank sharding pending |
| Tensor parallelism (column and row parallel layers) | Done, matches full model on CPU and on two T4s |
| 2D parallelism (tensor parallel × FSDP) | Done for tp = 2 on two T4s; four-GPU grid pending |
| Mixture-of-experts layer with top-2 routing | Done, unit-tested; balancing effect not yet shown |
| Pipeline bubble and 1F1B schedule | Done, verified by simulation |
| NCCL collective benchmark (AllReduce, ReduceScatter, AllGather) | Done on two T4s over PCIe |
| Multi-GPU scaling efficiency | Done for 1 and 2 GPUs; 4 GPUs pending |
| GPU vs TPU v5p comparison | Study only; no TPU access |
| Phase 1: Hugging Face vs vLLM quantization benchmark | In progress |
| Phase 2: single-GPU training loop with checkpoint export | Pending |
| Phase 3: FSDP and tensor parallelism at scale | In progress |

## Results

Detailed measurements and reasoning are in the `results/` folder. The summaries below give the main findings.

### 1. Training memory: 16 bytes per parameter

For a dense model trained with bf16 autocast and AdamW, static memory is:

| Component | Bytes per parameter | Reason |
|---|---|---|
| fp32 weights | 4 | Kept in fp32, because bf16's 8-bit mantissa rounds away small updates |
| fp32 gradients | 4 | Same dtype as the weights |
| AdamW first moment | 4 | `exp_avg` |
| AdamW second moment | 4 | `exp_avg_sq` |
| **Total** | **16** | |

Measured on a T4 with a 100M-parameter layer: 4.03, 8.21, 16.22, and 16.22 bytes per parameter at the four stages. A 7B-parameter model needs about 112 GB of static memory before activations, which is why sharding is required at that scale.

Details: [`results/day2_memory.md`](results/day2_memory.md)

### 2. Mixed precision: fp16 and bf16 track fp32

| Device | Precision | Final loss | Difference from fp32 |
|---|---|---|---|
| T4 GPU | fp16 | 0.032 | 0.0033 nats |
| CPU | bf16 | 0.028 | 0.0001 nats |

bf16 has the same exponent range as fp32, so it needs no loss scaling. fp16 has a smaller range, so the training loop uses `GradScaler`.

Details: [`results/day3_precision.md`](results/day3_precision.md)

### 3. Activation checkpointing: memory saved vs. step time

On a 100M-parameter model with batch 4 and sequence length 512:

| Mode | Peak memory (MiB) | Saved (MiB) | Step-time overhead |
|---|---|---|---|
| none | 3418.5 | 0 | baseline |
| selective | 3421.0 | -2.5 | +0.6 to +0.9% |
| full | 2322.4 | 1096.1 | +20 to +22% |

- Full checkpointing saves about 1.9× the activation formula's prediction. A saved-tensor probe traced the extra saving to fp32 normalization copies, fp16 copies of linear inputs, and weight copies. With those included, the prediction is within 2% of the measurement.
- Saving depends on total tokens (batch × sequence), not on how they are split.
- Overhead is about 60% at 512 tokens and 18–21% at 2048 tokens and above.

Details: [`results/day4_checkpointing.md`](results/day4_checkpointing.md)

### 4. Data parallelism and sharding

- **Gradient equivalence:** averaging gradients across two processes matched one process on the full batch to 1.5 × 10⁻⁸. This ran on CPU with gloo.
- **Ring all-reduce:** each GPU sends about 2S bytes regardless of GPU count, so per-GPU communication stays flat as the ring grows. This is a formula; the measured two-GPU value is in section 8.
- **ZeRO memory:** sharding optimizer states cuts per-GPU model state from 1.60 GB to 0.70 GB for the base model on 4 GPUs. Stage 3 reaches 0.40 GB. The 7.5B example matches the ZeRO paper (120 GB down to 1.9 GB on 64 GPUs).
- **Sharded AdamW** matches full AdamW to 1e-6 over three steps.
- **FSDP** matched DDP exactly on one T4, with zero loss and weight gaps. PyTorch switches to NO_SHARD for one rank, so this confirms the wrapper runs on CUDA, not that sharding works. FSDP also requires CUDA; it does not run on CPU.

Details: [`results/day5_ddp.md`](results/day5_ddp.md), [`results/day6_zero.md`](results/day6_zero.md), [`results/day7_fsdp.md`](results/day7_fsdp.md)

### 5. Tensor parallelism and the 2D layout

- **Tensor parallelism** splits attention and MLP weights across ranks. Outputs match the full model to 1.8 × 10⁻⁷, and input gradients to under 10⁻⁹, on two CPU processes.
- **Correct backward operators:** the two communication operators behave differently in backward. One sums input gradients; the other passes them through. Getting either wrong makes gradients off by a factor tied to the rank count.
- **2D parallelism on two T4s** (tensor parallel × FSDP, tp = 2): training matched unsharded training to 4.8 × 10⁻⁷ over five steps. Each GPU stores 40,384 of 77,248 parameters (52%), as predicted. The 52% is above 50% because norms and the embedding are replicated.

Details: [`results/day8_tp.md`](results/day8_tp.md), [`results/day10_2d.md`](results/day10_2d.md)

### 6. Mixture of experts and pipeline scheduling

- **MoE layer:** top-2 routing over 4 experts, with a capacity limit and a load-balancing loss. The layer matches a token-by-token reference when no tokens are dropped. The balancing loss takes the predicted values for uniform routing (1.0) and collapsed routing (about 2.0).
- **Balancing effect not shown:** in one 200-step run with one seed, the balancing term at 0.01 raised maximum expert load from 1.22 to 1.25 and cost a little language-model loss. One seed on a tiny corpus cannot settle the question, so it remains open.
- **Pipeline bubble:** idle fraction is (P − 1) / (M + P − 1). For 4 stages and 8 micro-batches it is 27%. A simulator matches the formula across a grid of sizes.
- **1F1B versus GPipe:** both have the same bubble. 1F1B reduces activation memory: stage 0 holds P micro-batches instead of M.

Details: [`results/day9_moe_pipeline.md`](results/day9_moe_pipeline.md)

### 7. Scaling efficiency (weak scaling, 1 and 2 T4s)

| GPUs | Tokens/s | Step ms | Efficiency | Peak MiB per GPU |
|---|---|---|---|---|
| 1 | 14,246 | 143.8 | 1.00 | 3,793 |
| 2 | 21,109 | 194.0 | 0.74 | 3,796 |

- The 50 ms step increase at two GPUs is about half the standalone 400 MB all-reduce (98.6 ms). DDP hides the rest behind backward compute.
- Peak memory is flat across GPU counts under DDP.
- The 1-GPU throughput matched the Day 4 prediction within 2%. The memory prediction was 8% low; a likely cause (DDP gradient buckets) is not yet confirmed.

Details: [`results/day11_scaling_1.json`](results/day11_scaling_1.json), [`results/day11_scaling_2.json`](results/day11_scaling_2.json), [`results/day11_scaling.md`](results/day11_scaling.md)

### 8. NCCL collectives on two T4s over PCIe

| Collective | Time, 400 MB fp32 | Bus bandwidth |
|---|---|---|
| AllReduce | 98.55 ms | 4.06 GB/s |
| ReduceScatter | 62.32 ms | 3.21 GB/s |
| AllGather | 61.03 ms | 3.28 GB/s |

- **Bytes add up, time does not.** ReduceScatter followed by AllGather moves the same bytes as one AllReduce, but takes 123 ms, 25% more. Sharded gradient communication therefore costs more time than the byte count suggests. The Day 6 table counts bytes only.
- **Transport is shared memory.** NCCL's debug log reports `SHM/direct` on this PHB topology, so disabling peer-to-peer changed nothing measurable (differences under 2%).
- **Bandwidth is about a quarter of the PCIe Gen3 rating** (16 GB/s). This is a measured result for this topology, not a link limit.

Details: [`results/day12_collectives.md`](results/day12_collectives.md), [`results/coll_p2p_on.json`](results/coll_p2p_on.json), [`results/coll_p2p_off.json`](results/coll_p2p_off.json)

### Legacy inference measurements

Earlier inference measurements are archived in `results/legacy/` with hardware notes. They predate the current harness and are not directly comparable to new runs.

## Design decisions

- **Typed configurations, unknown keys rejected.** A misspelled field fails at load time, not after a multi-hour run.
- **The model module is import-only.** Training, export, and tests all use the same definition, so the exported model is the trained model.
- **Checkpoint manifest with a format version.** An incompatible version fails loudly instead of loading wrong weights.
- **Timing synchronizes the GPU before and after each measurement.** CUDA kernels launch asynchronously, so a plain wall-clock timer measures launch overhead.
- **Analytic models are checked against measurements.** A disagreement is treated as a finding to explain, not a result to hide.
- **Parallel layers are checked against the full model, not against themselves.** Outputs and gradients of every sharded layer are compared with the unsharded reference, slice by slice.
- **Communication operators are named by what they do in backward.** The tensor-parallel operators have explicit process groups, so the same code runs on the default group or a 2D subgroup.
- **Sharding and communication logic are tested without GPUs where possible.** ZeRO formulas, the sharded optimizer, the pipeline simulator, and the MoE layer run on CPU. Multi-GPU claims are made only where a multi-GPU run exists.

## Layout

```
src/frontier_llm/
  common/       typed configuration, checkpoint manifest, JSON logging, GPU-safe timing
  model/        Mini-GPT architecture, MoE feed-forward layer (no training or inference code)
  training/     memory model, mixed-precision loop, checkpoint policy
  distributed/  DDP helpers, ring all-reduce model, ZeRO memory and sharding,
                FSDP wrapper, tensor-parallel layers, 2D builder, collective
                bandwidth formulas, pipeline schedules and bubble simulator
  inference/    engine interface; Hugging Face and vLLM backends (in progress)
  benchmarks/   sweep harness, metrics, charts (planned)
configs/        YAML only; every shape is validated in common/config.py
scripts/        command-line entry points for each experiment: memory probe, mixed-precision
                comparison, checkpointing benchmark and sweep, DDP training, gradient check,
                ZeRO table, FSDP parity, tensor-parallel check, 2D training, pod preflight,
                MoE balancing, scaling benchmark and report, collective benchmark
tests/          unit tests, equivalence tests, and multi-GPU tests that skip without GPUs
results/        measured results, with notes on hardware, settings, and limits
```

## Quickstart

**Linux or macOS**

```bash
make setup
make test
make lint
```

**Windows (PowerShell)**

```powershell
uv sync --extra dev
uv run pytest -q
uv run ruff check .
```

Single-GPU experiments run on a free Google Colab T4. Two-GPU experiments ran on a free Kaggle notebook with two T4s. Tests that need a GPU, or more GPUs than are present, are skipped automatically.

The base configuration (`configs/model/mini_gpt_base.yaml`) has 100,092,672 parameters, and its exact count is checked in `tests/training/`.

## Environments

Results record the environment they came from:

- **Colab (single T4):** torch 2.14.1+cu130
- **Kaggle (two T4s):** torch 2.11.0+cu130, CUDA 13.0
- **Laptop (Windows, CPU):** the torch version pinned in `uv.lock`

Numbers are not compared across environments unless the results file says so.

## Limitations

- **Two GPUs at most.** Four-GPU and larger layouts (the 2 × 2 grid, scaling beyond two GPUs) are not measured. Ring and tree behavior at larger scale is a formula, not a measurement.
- **One interconnect.** All multi-GPU measurements are PCIe through a host bridge. NVLink numbers in the study are published specifications, not measurements.
- **FSDP sharding is not yet measured across ranks.** The FSDP wrapper runs on CUDA, and its sharded parity on two ranks is pending.
- **Balancing loss effect is unresolved.** One seed, one corpus, 200 steps.
- **Short runs.** Scaling, collective, and parity runs use 5 to 10 timed steps in a single session. Variation between sessions is not known.
- **Tiny models for correctness.** Parity and gradient checks use a 77,248-parameter test model. They establish correctness, not training quality.
- **fp32 for 2D parity.** Mixed precision under tensor parallelism and sharding is not tested.
- **No TPU.** The GPU vs TPU comparison is based on public specifications only.
- **T4 only.** Hopper-class GPUs, which FP8 requires, have different overheads and have not been tested.
- **No serving benchmark yet.** Hugging Face vs vLLM results are pending.

## License

MIT
