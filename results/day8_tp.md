# Day 8: Tensor Parallelism (Megatron-Style, 1D)

This study checks that splitting the MLP and attention weights across ranks reproduces the output and gradients of the full, unsharded model. Each rank holds one slice of every weight matrix in the block, and the only communication is one all-reduce per sublayer in forward and one in backward. The checks run on two CPU processes with the gloo backend. Communication timing on real GPUs has not been measured.

## Setup

- **Laptop:** Windows, CPU, gloo backend, 2 processes. Torch version: LAPTOP_TORCH_VERSION
- **Colab:** Linux, CPU gloo, 2 processes. Torch version: 2.14.1+cu130
- **Model:** `configs/model/mini_gpt_test.yaml` (dim 64, 4 query heads, 2 KV heads, head dim 16, FFN width 128)
- **Input:** fixed random tensor of shape 2 × 8 × 64, the same on every rank
- **Loss for gradient checks:** mean of squared outputs, so the output gradient is known exactly

## 1. What "full model" means in these checks

The reference is the ordinary, unsharded `MLP` or `Attention` module from the model code. All of its weights live in one place. It runs on the full input and produces the full output.

The parallel version is `TPMLP` or `TPAttention`. Each rank holds only its slice of each weight, for example a gate weight of shape (64, 64) per rank instead of (128, 64) in full. Each rank computes a partial result, and the all-reduces combine them into the output.

The comparison is direct:

- **Outputs:** each rank's parallel output equals the full output.
- **Input gradients:** each rank's gradient at the input equals the full model's input gradient.
- **Weight gradients:** each rank's gradient for its weight slice equals the matching slice of the full model's weight gradient. Each rank is checked only against its own slice, since a full gradient is never assembled on any one rank.

## 2. Why the sharded and full results match

For a column-parallel layer, the weight's rows are divided among ranks. Each rank produces different output features, and together they form the full output, so no summing is needed in forward.

For a row-parallel layer, the weight's columns are divided among ranks. Each rank produces a partial sum over its share of the input features, and adding the partials gives the full output. This is why one all-reduce is needed after each row-parallel layer.

The two operators handle gradients:

- **Operator f** (applied to each block's input): identity in forward, all-reduce in backward. Each rank's column-parallel layer contributes only part of the input gradient, so the parts must be summed.
- **Operator g** (applied after each row-parallel layer): all-reduce in forward, identity in backward. Every rank already holds the full output gradient, so no summing is needed, and summing would multiply gradients by the number of ranks.

If f's backward is missing, the input gradient is too small. If g's backward sums, weight gradients are too large. Both would show up in the checks below.

## 3. Results

### Differences from the full model (2 ranks, gloo, CPU)

Each value is the largest absolute difference between the sharded result and the matching slice of the full, unsharded reference, over every element.

| Quantity | What it compares | Rank 0 | Rank 1 |
|---|---|---|---|
| MLP output | parallel MLP output vs full MLP output | 1.49e-07 | 1.49e-07 |
| MLP input gradient | gradient at x vs full gradient at x | 8.73e-11 | 8.73e-11 |
| MLP gate weight gradient | rank's gate slice vs full gate gradient slice | 2.33e-10 | 4.07e-10 |
| MLP down weight gradient | rank's down slice vs full down gradient slice | 3.49e-10 | 2.91e-10 |
| Attention output | parallel attention output vs full attention output | 1.79e-07 | 1.79e-07 |
| Attention input gradient | gradient at x vs full gradient at x | 4.66e-10 | 4.66e-10 |
| Attention Wq gradient | rank's Wq slice vs full Wq gradient slice | 3.78e-10 | 5.57e-10 |
| Attention Wo gradient | rank's Wo slice vs full Wo gradient slice | 9.31e-10 | 6.98e-10 |

**Largest difference:** 1.79e-07, in the attention output.

**Single-process simulation:** the MLP split, summed over 4 simulated shards, matches the full MLP output within 1e-5 (test `test_sim_mlp_split_sums_to_full`, passed).

**Input gradients agree across ranks,** as expected. After operator f's backward all-reduce, every rank holds the full input gradient.

### Test results

| Platform | Torch | Result |
|---|---|---|
| Laptop (Windows, CPU) | LAPTOP_TORCH_VERSION | 3 passed |
| Colab (Linux, CPU gloo) | 2.14.1+cu130 | 3 passed |

The three tests are: uneven splits are rejected, the single-process MLP split sums to the full output, and the two-process check on outputs and gradients.

## 4. Interpretation

- **Outputs match at float32 rounding level (about 1.5e-7 to 1.8e-7).** The sharded MLP and attention compute the same arithmetic, with the sums in a different order.
- **Input gradients are small in absolute terms (8.7e-11 and 4.7e-10).** The absolute scale depends on the size of the gradients in this test, which are small because the loss is a mean over a small tensor. A relative comparison would be more informative, and it is listed as a follow-up.
- **Weight-gradient shards match their reference slices** within about 1e-9 on both ranks. Values differ between ranks because each rank covers different columns or rows.
- **Nothing in these results points to a missing or extra all-reduce.** A missing f would make input gradients differ by about the rank count; a summing g would scale weight gradients by it. Neither appears.

## 5. Limits

- **Absolute differences only.** Relative error was not recorded, so the claim is about absolute size at this gradient scale.
- **CPU only.** The collectives run with gloo, so GPU communication is not tested here.
- **No timing.** All-reduce cost is a formula, not a measurement.
- **Traffic figures are predictions.** The per-step traffic for the base model (151 MB at N = 2) and the per-block count of four all-reduces come from the formula.
- **Partial parallelism.** Embeddings, RMSNorm, the residual stream, and the logits are replicated on every rank, as described in the study. Activation memory for the residual stream is not reduced.
- **Two ranks only.** Four-way and eight-way splits are not tested.

## 6. Predictions versus results

| Quantity | Predicted | Result |
|---|---|---|
| Column-parallel weight per rank, 768 → 2048 at N = 2 | (1024, 768) | (1024, 768) by construction |
| All-reduces per block per step | 4 | 4 (2 forward, 2 backward) |
| Activation bytes per all-reduce, b = 4, s = 512, bf16 | 3.15 MB | formula only |
| Total TP traffic per step, base model, N = 2 | 151 MB | formula only |
| Sharded vs full MLP, simulation | below 1e-5 | pass |
| MLP output difference, 2 ranks | below 1e-5 | 1.49e-07 |
| Input gradient difference, 2 ranks | below 1e-5 | 8.73e-11 |
| Attention output difference, 2 ranks | below 1e-5 | 1.79e-07 |

## 7. Reproduce

```bash
uv run pytest -v tests/distributed/test_tensor_parallel.py
uv run python scripts/tp_check.py --world-size 2 --backend gloo
```
