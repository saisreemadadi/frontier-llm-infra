# frontier-llm-infra

A from-scratch study of LLM training and inference systems. It covers memory accounting, mixed-precision training, activation checkpointing, data parallelism and ZeRO sharding, a Llama-compatible Mini-GPT, a quantized serving benchmark against vLLM, and distributed training with FSDP and tensor parallelism.

The goal is to explain each number, not only report it. Every measured result is checked against a formula, and where the formula is wrong, the README says so and gives the reason.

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
| Data parallelism (DDP) and ring all-reduce cost model | Done, gradient equivalence checked on CPU |
| ZeRO memory model and sharded AdamW simulation | Done, formulas and single-process simulation checked |
| Multi-GPU communication, throughput, and scaling efficiency | Pending, needs rented multi-GPU hardware |
| Phase 1: Hugging Face vs vLLM quantization benchmark | In progress |
| Phase 2: single-GPU training loop with checkpoint export | Pending |
| Phase 3: FSDP and tensor parallelism | Pending |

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

Measured on a T4 with a 100M-parameter layer: 4.03, 8.21, 16.22, and 16.22 bytes per parameter at the four stages. The per-parameter cost matches the prediction, and the total sits about 21 MiB above the ideal value from a fixed overhead that does not grow with parameter count.

A 7B-parameter model needs about 112 GB of static memory before activations, which is why sharding (ZeRO and FSDP) is required at that scale.

Details: [`results/day2_memory.md`](results/day2_memory.md)

### 2. Mixed precision: fp16 and bf16 track fp32

Training a 2-layer model on the same data and seed in three precisions:

| Device | Precision | Final loss | Difference from fp32 |
|---|---|---|---|
| T4 GPU | fp16 | 0.032 | 0.0033 nats |
| CPU | bf16 | 0.028 | 0.0001 nats |

bf16 has the same exponent range as fp32, so it needs no loss scaling. fp16 has a smaller range, so the training loop uses `GradScaler` to avoid gradient underflow.

Details: [`results/day3_precision.md`](results/day3_precision.md)

### 3. Activation checkpointing: memory saved vs. step time

On a 100M-parameter model with batch 4 and sequence length 512:

| Mode | Peak memory (MiB) | Saved (MiB) | Step-time overhead |
|---|---|---|---|
| none | 3418.5 | 0 | baseline |
| selective | 3421.0 | -2.5 | +0.6 to +0.9% |
| full | 2322.4 | 1096.1 | +20 to +22% |

Three findings:

- **Full checkpointing saves about 1.9× the activation formula's prediction.** A saved-tensor probe found the extra saving comes from fp32 normalization copies, fp16 copies of linear inputs, and weight copies, none of which the formula includes. The probe's prediction is within 2% of the measured saving.
- **The saving depends on total tokens (batch × sequence), not on how they are split.** It fits roughly 170 + 0.45·T MiB across sizes from 512 to 8192 tokens.
- **Step-time overhead depends on size.** It is about 60% at 512 tokens and 18–21% at 2048 tokens and above. Selective checkpointing saves no memory on this hardware, because fused attention already avoids storing the score matrix.

Details: [`results/day4_checkpointing.md`](results/day4_checkpointing.md)

### 4. Data parallelism and sharding

- **Ring all-reduce:** each GPU sends about 2S bytes regardless of GPU count (400 MB for the base model's gradients), so communication per GPU stays flat as the ring grows. These are formula values, not measured transfers.
- **Gradient equivalence:** averaging gradients across two processes matched one process on the full batch to 1.5 × 10⁻⁸, at float32 precision.
- **Training under DDP:** the loss converges on CPU with two processes and on a T4 with the NCCL backend.
- **ZeRO memory:** sharding optimizer states alone cuts per-GPU model state from 1.60 GB to 0.70 GB for the base model on 4 GPUs. Stage 3 reaches 0.40 GB. The 7.5B example matches the ZeRO paper (120 GB down to 1.9 GB on 64 GPUs).
- **Sharded AdamW** matches full AdamW to 1e-6 over three steps on an uneven parameter split.

Multi-GPU throughput and scaling efficiency are not yet measured. They are planned on rented cloud GPUs.

Details: [`results/day5_ddp.md`](results/day5_ddp.md), [`results/day6_zero.md`](results/day6_zero.md)

### Legacy inference measurements

Earlier inference measurements are archived in `results/legacy/` with hardware notes. They predate the current harness and are not directly comparable to new runs.

## Design decisions

- **Typed configurations, unknown keys rejected.** A misspelled field fails at load time, not after a multi-hour run. The pydantic models in `common/config.py` are the single source of truth for every configuration shape.
- **The model module is import-only.** It contains no training or inference logic, so training, export, and tests all use the same definition. An exported model is the trained model.
- **Checkpoint manifest with a format version.** Export and inference read the same contract, and an incompatible version fails loudly instead of loading wrong weights silently.
- **Timing synchronizes the GPU before and after each measurement.** CUDA kernels launch asynchronously, so a plain wall-clock timer measures launch overhead rather than compute.
- **Analytic models are checked against measurements.** `training/memory.py` predicts memory from the configuration, and the scripts measure it. A disagreement is treated as a finding to explain, not a result to hide.
- **Gradient equivalence is tested.** Checkpointing and data parallelism must not change the gradients. Tests check this on CPU and, when a GPU is available, on CUDA with a looser tolerance for hardware rounding.
- **Sharding math is tested without GPUs.** ZeRO memory formulas and the sharded optimizer are checked on CPU, so the logic is verified before any multi-GPU hardware is used.

## Layout

```
src/frontier_llm/
  common/       typed configuration, checkpoint manifest, JSON logging, GPU-safe timing
  model/        Mini-GPT architecture (no training or inference code)
  training/     memory model, mixed-precision loop, checkpoint policy
  distributed/  DDP helpers, ring all-reduce model, ZeRO memory and sharding simulation;
                FSDP and tensor parallelism (planned)
  inference/    engine interface; Hugging Face and vLLM backends
  benchmarks/   sweep harness, metrics, charts (planned)
configs/        YAML only; every shape is validated in common/config.py
scripts/        command-line entry points: memory probe, mixed-precision comparison,
                checkpointing benchmark, saved-tensor probe, batch and sequence sweep,
                DDP training, gradient check, ZeRO memory table
tests/          unit tests and gradient-equivalence tests
results/        measured results, with notes on hardware and settings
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

GPU experiments need a CUDA device. Google Colab with a free T4 runtime is enough for every single-GPU measurement in `results/`. Tests that need a GPU are skipped automatically on machines without one.

The base configuration (`configs/model/mini_gpt_base.yaml`) has 100,092,672 parameters, and its exact count is checked in `tests/training/`.

## Limitations

- **Single-GPU measurements only.** Multi-GPU communication, throughput, and scaling efficiency are planned on rented cloud GPUs. The ring all-reduce and ZeRO communication figures are formulas, not measurements.
- **Distributed tests run on CPU processes.** The DDP and sharding checks use `gloo` on the CPU, and the T4 run uses one NCCL process. Neither measures communication between GPUs.
- The T4 has no hardware bf16 support, so bf16 was measured on CPU only. Hopper-class GPUs, which FP8 requires, have different overheads and have not been tested.
- The step-time results come from a shared Colab GPU, with 10 timed steps per mode. The variation between runs was about 1%, but the numbers are from single sessions.
- The mixed-precision and distributed experiments use a tiny corpus and a small model. Their loss values show that the numerics work, not that the model generalizes.
- No benchmark results for the serving path yet.

## License

MIT
