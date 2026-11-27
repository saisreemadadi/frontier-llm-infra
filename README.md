# frontier-llm-infra

A from-scratch study of LLM training and inference systems: memory accounting,
a Llama-compatible Mini-GPT, a quantized serving benchmark against vLLM, and
distributed training with FSDP and tensor parallelism.

The goal is to show the reasoning behind each number, not only the numbers.
Every result below has a formula it is checked against and a note on where the
formula is approximate.

## Status

| Component | State |
|---|---|
| Typed config with strict validation | Done |
| Checkpoint manifest (format-versioned contract) | Done |
| GPU-safe timing and structured JSON logging | Done |
| Training memory model (`training/memory.py`) | Done, measured on T4 |
| Mini-GPT architecture | In progress |
| Phase 1: HF vs vLLM quantization benchmark | Pending |
| Phase 2: single-GPU training loop | Pending |
| Phase 3: FSDP and tensor parallelism | Pending |

## Results

### Training memory: 16 bytes per parameter

For a dense model trained with bf16 autocast and AdamW, static memory is:

| Component | Bytes/param | Why |
|---|---|---|
| fp32 weights | 4 | Kept in fp32 so small updates are not rounded away by bf16's 8-bit mantissa |
| fp32 gradients | 4 | Same dtype as weights |
| AdamW `exp_avg` | 4 | First moment |
| AdamW `exp_avg_sq` | 4 | Second moment |
| **Total** | **16** | |

Measured on a single NVIDIA T4 (16 GB, Google Colab) with a 100M-parameter layer:

| Stage | Predicted | Measured |
|---|---|---|
| after weights | 4 B/param | 4.031 B/param |
| after backward | 8 B/param | 8.207 B/param |
| after first AdamW step | 16 B/param | 16.218 B/param |
| steady state | 16 B/param | 16.218 B/param |

The measured per-parameter cost matches the prediction. The total runs about
21 MiB above the ideal value at each stage after the first, a fixed overhead
(input tensor, intermediates, and cuBLAS workspace) that does not grow with
parameter count. Peak memory exceeds steady state by 2.4 MiB because fused AdamW
allocates few temporaries.

Consequence: a 7B-parameter model needs about 112 GB of static memory before
activations, which is why sharding (ZeRO/FSDP) is necessary at that scale.

Reproduce: `uv run python scripts/memory_probe.py` (requires CUDA).
Details and raw numbers: [`results/day2_memory.md`](results/day2_memory.md).

### Legacy Phase 1 numbers

Earlier inference measurements are archived in `results/legacy/` with hardware
notes. They were produced before the current harness existed and are not
directly comparable to new runs.

## Design decisions

- **Typed configs, unknown keys rejected.** A misspelled field fails at load
  time, not after a multi-hour run. Configs are validated by pydantic models in
  `common/config.py`, which is the single source of truth for config shapes.
- **Model code is import-only.** The architecture module contains no training or
  inference logic, so training, export, and tests all use the same definition.
  The exported model is the trained model.
- **Checkpoint manifest with a format version.** Export and inference read the
  same contract, and an incompatible version fails loudly instead of loading
  silently wrong weights.
- **GPU timing synchronizes before and after measurement.** CUDA kernels launch
  asynchronously, so a plain wall-clock timer measures launch overhead rather
  than compute.
- **Analytic models are checked against measurements.** `training/memory.py`
  predicts memory from the config; the probe measures it. Disagreement is
  treated as a finding to explain, not a result to hide.

## Layout

```
src/frontier_llm/
  common/       typed config, checkpoint manifest, JSON logging, GPU-safe timing
  model/        Mini-GPT architecture (no training or inference code)
  training/     memory model; single-GPU training loop (planned)
  distributed/  FSDP and tensor parallelism (planned)
  inference/    engine interface; HF and vLLM backends
  benchmarks/   sweep harness, metrics, charts (planned)
configs/        YAML only; every shape is validated in common/config.py
scripts/        CLI entry points (memory probe, benchmark runner)
tests/          unit and contract tests
results/        legacy/ archived runs; day2_memory.md measured results
```

## Quickstart

**Linux / macOS**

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

The base model configuration (`configs/model/mini_gpt_base.yaml`) has
100,092,672 parameters. Its exact count is checked in `tests/training/`.

## Limitations

- Single-GPU only. Multi-GPU results are not yet measured.
- The memory model's activation term is approximate. It assumes a classic
  transformer block and does not yet account for SwiGLU or GQA exactly. The
  Mini-GPT measurement will quantify the error.
- Memory measurements are from one GPU (T4). Other hardware, especially
  Hopper-class GPUs needed for FP8, will have different overhead.
- No benchmark numbers for the serving path yet.
