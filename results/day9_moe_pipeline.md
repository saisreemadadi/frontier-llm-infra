# Day 9: Mixture-of-Experts and Pipeline Bubble Math

This study checks a sparse Mixture-of-Experts (MoE) feed-forward layer with top-2 routing and a load-balancing loss, and the pipeline bubble formula for 1F1B scheduling. The MoE checks are unit tests and a short training experiment. The pipeline checks use a unit-time simulator. Nothing here runs on multiple GPUs.

## Setup

- **Hardware:** Windows laptop, CPU only
- **Torch version:** LAPTOP_TORCH_VERSION (run `uv run python -c "import torch; print(torch.__version__)"`)
- **MoE config:** `configs/model/mini_gpt_moe_test.yaml`: dim 64, 2 layers, 4 query heads, 2 KV heads, FFN width 128, 4 experts, top-2 routing, capacity factor 1.25
- **Balancing experiment:** 200 training steps, AdamW lr 3e-3, batch 16 × 64 tokens, seed 1337, same batches for both runs, character-level corpus of three sentences repeated 300 times

## 1. MoE layer tests

| Check | Expected | Result |
|---|---|---|
| Output shape matches input | same shape | pass |
| Output matches token-by-token reference, no tokens dropped | max difference below 1e-5 | pass |
| Uniform router gives balancing loss | 1.0 | pass |
| Collapsed router (all tokens to 2 of 4 experts) gives balancing loss | about E/k = 2.0 | pass (tolerance 0.05) |
| Overloaded expert drops tokens at capacity factor 0.5 | dropped fraction above 0 | pass |
| Router receives gradient from balancing loss alone | nonzero gradient | pass |
| Full MoE model: logits shape, positive balancing loss, all routers trained | as stated | pass |
| Dense model (n_experts = 0) keeps the plain MLP, balancing loss zero | as stated | pass |

Result: 8 of 8 passed.

## 2. Load-balancing experiment

Same seed, same batches, 200 steps. The balancing loss is `E × Σ f_e × P_e`, with coefficient 0.00 (off) and 0.01 (on).

| Aux coefficient | Final cross-entropy | Load per expert (ideal 0.250 each) | Max / mean |
|---|---|---|---|
| 0.00 | 0.0482 | 0.185, 0.261, 0.306, 0.248 | 1.22 |
| 0.01 | 0.0505 | 0.222, 0.208, 0.312, 0.259 | 1.25 |

### What the numbers show

- **The balancing loss did not reduce the maximum imbalance in this run.** Max/mean rose slightly, from 1.22 to 1.25.
- **The least-used expert improved.** Its share went from 0.185 to 0.222, and the spread between the least- and most-used experts narrowed. Expert 2 stayed the busiest in both runs, so one expert is still favored.
- **The language-modeling loss was slightly higher with the balancing loss on:** 0.0505 against 0.0482. The difference is small, but it is the cost the coefficient is supposed to trade.
- **The prediction I wrote before the run was not confirmed.** I expected the loaded run to move closer to 0.25 per expert. It moved only partly, and the maximum did not fall.

### Why this does not settle the question

- One seed and one run. Routing differences between runs of this size could come from the seed alone.
- A tiny corpus and 200 steps. Routers on repetitive text may have little pressure to spread load.
- Only the first MoE block's load is reported. The other block was not measured.
- A coefficient sweep (for example 0.001, 0.01, 0.1) and several seeds would be needed before any claim about the coefficient.

Read as it stands: at this scale and length, the balancing loss at 0.01 did not measurably balance the experts, and it cost a little language-modeling loss.

## 3. Pipeline bubble

Bubble fraction for P stages and M micro-batches: (P − 1) / (M + P − 1). Printed by the formula script for each combination:

| Stages P | Micro-batches M | Bubble |
|---|---|---|
| 2 | 4 | 20.0% |
| 2 | 8 | 11.1% |
| 2 | 16 | 5.9% |
| 2 | 32 | 3.0% |
| 4 | 4 | 42.9% |
| 4 | 8 | 27.3% |
| 4 | 16 | 15.8% |
| 4 | 32 | 8.6% |
| 8 | 4 | 63.6% |
| 8 | 8 | 46.7% |
| 8 | 16 | 30.4% |
| 8 | 32 | 17.9% |

### Checks against the simulator

| Check | Result |
|---|---|
| Simulated makespan equals 2(M + P − 1) for P in 1 to 6, M in 1 to 12 | pass |
| Simulated bubble equals the formula over the same grid | pass |
| 1F1B and GPipe have the same bubble | pass |
| Each stage's 1F1B plan contains every forward and backward once, in valid order | pass |
| Micro-batches needed for a 10% bubble at P = 4 is 27, and 26 is not enough | pass |
| Peak in-flight micro-batches: 1F1B holds min(P − s, M); GPipe holds M | pass |

The formula is confirmed by the simulator over the tested grid. The table above is the formula's output, not a measurement on hardware.

### 1F1B versus GPipe

Both schedules have the same bubble, so 1F1B does not reduce idle time. Its benefit is memory. For P = 4 and M = 8, stage 0 holds at most 4 micro-batches of activations under 1F1B, against 8 under GPipe, and the last stage holds 1 against 8.

## 4. Interpretation

- **The MoE layer is correct on the checks that matter.** It matches a slow reference when no tokens are dropped, its balancing loss takes the predicted values for uniform and collapsed routing, and it drops tokens only when an expert is over capacity.
- **Load balancing is not yet demonstrated.** The experiment shows the loss is wired in and reaches the router, but not that it evens out expert use.
- **The bubble formula is correct under the unit-time assumption.** Real stages differ in cost, so measured bubbles will be larger when stages are unbalanced.

## 5. Limits

- MoE runs on one process. Expert parallelism across GPUs, with all-to-all token exchange, is not tested.
- The balancing experiment uses one seed and one corpus. It is not enough to support a claim about the coefficient.
- Pipeline results come from a unit-time simulator. Real pipelines need multiple GPUs (Days 10 and 11).
- Capacity dropping is measured in the unit test, not in the experiment. The experiment's dropped fraction was not logged.

## Reproduce

```bash
uv run pytest -v tests/model/test_moe.py
uv run pytest -q tests/model/test_moe.py tests/distributed/test_pipeline_math.py
uv run python scripts/moe_balance.py --steps 200
uv run python -c "from frontier_llm.distributed.pipeline_math import bubble_fraction as b; print([(P,M,round(b(P,M),3)) for P in (2,4,8) for M in (4,8,16,32)])"
```
