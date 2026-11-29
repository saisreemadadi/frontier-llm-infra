# Day 3: Mixed Precision (Lesson 24)

Compares fp32, bf16, and fp16 training of a small Mini-GPT on the same data and seed.

## Setup

- **GPU runs (fp32, fp16):** Google Colab, NVIDIA T4 (16 GB), torch version 2.14.1+cu130
- **CPU runs (fp32, bf16):** Windows laptop, CPU only
- **Model:** `configs/model/mini_gpt_test.yaml` (dim 64, 2 layers, 4 query heads, 2 KV heads)
- **Training:** 300 steps, batch 16, sequence length 64, AdamW, lr 3e-3, seed 1337
- **Corpus:** three short sentences repeated 300 times, so the model sees an easy, repeating pattern

Commands:

```
python scripts/train_mixed.py --modes fp32 fp16 --steps 300          # Colab, T4
uv run python scripts/train_mixed.py --modes fp32 bf16 --steps 300   # laptop, CPU
```

## Results

| Device | Mode | Initial loss | Final loss | Converged | Peak MiB | \|Δ\| vs fp32 (nats) |
|---|---|---|---|---|---|---|
| T4 GPU | fp32 | 3.322 | 0.028 | True | 27.8 | reference |
| T4 GPU | fp16 | 3.322 | 0.032 | True | 25.1 | 0.0033 |
| CPU | fp32 | 3.322 | 0.028 | True | n/a | reference |
| CPU | bf16 | 3.322 | 0.028 | True | n/a | 0.0001 |

"Converged" means the final loss is under half the initial loss and contains no NaN.

## Notes on the setup

- **bf16 is not run on the T4.** The T4 has no hardware bf16 support, and the script refuses bf16 there. bf16 is tested on CPU instead.
- **The two tables are separate experiments.** Compare fp32 with fp16 in the GPU table, and fp32 with bf16 in the CPU table. Absolute losses across devices are not directly comparable.
- **Memory is measured on GPU only.** The 2.7 MiB saving is small because this model is tiny. Weights and optimizer states stay fp32 under autocast, so only activations shrink, and those are small here. The savings should be larger on the base configuration.

## Interpretation

- **Initial loss ≈ 3.32 ≈ ln(V).** An untrained model predicts roughly uniformly over the vocabulary, so its loss is ln(V). A value of 3.32 is consistent with a vocabulary of about 28 characters.
- **Final loss ≈ 0.03.** The model memorized a short repeated corpus. This shows the numerics and the training loop work. It does not measure generalization.
- **fp16 and bf16 track fp32.** Final losses differ from fp32 by 0.0033 nats (fp16) and 0.0001 nats (bf16). At this scale, reduced precision did not change the outcome in a meaningful way.

## Why the results look like this

- **bf16 keeps fp32's exponent range,** so gradients do not underflow and no loss scaling is needed.
- **fp16 has a smaller range,** so the training code uses `GradScaler` to multiply the loss before backward and divide the gradients afterward.
- **The fp16 gap (0.0033) is small** and consistent with fp16's 10-bit mantissa.
