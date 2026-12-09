# Day 12: NCCL Collectives, Interconnects, and GPU vs TPU

This study measures the three NCCL collectives behind data, tensor, and sharded training, on two T4 GPUs connected over PCIe. It checks the predictions made before the run, and records which transport NCCL used. The GPU vs TPU comparison is study only, since no TPU was available.

## Setup

- **Platform:** Kaggle notebook, free quota, $0
- **GPUs:** 2 × Tesla T4 (16 GB), no NVLink
- **Topology:** PHB between GPU 0 and GPU 1 (traffic crosses the PCIe host bridge)
- **Software:** torch 2.11.0+cu130, CUDA 13.0, NCCL backend
- **Buffer:** 100,092,672 fp32 elements (400.4 MB), the base model's gradient size
- **Timing:** 3 warmup calls, then 10 timed calls per collective. Slowest rank sets the time.
- **Code:** `scripts/collective_bench.py`, bus-bandwidth formulas in `src/frontier_llm/distributed/collectives.py`

## 1. Predicted vs measured (peer-to-peer enabled, default)

Predictions were written before the run.

| Quantity | Predicted | Measured | Result |
|---|---|---|---|
| AllReduce time | 98.6 ms (Day 10 repeat) | 98.55 ms | match |
| AllReduce bus bandwidth | about 4.06 GB/s | 4.06 GB/s | match |
| ReduceScatter time | about 49 ms | 62.32 ms | 27% higher than predicted |
| AllGather time | about 49 ms | 61.03 ms | 25% higher than predicted |
| ReduceScatter bus bandwidth | about 4 GB/s | 3.21 GB/s | lower |
| AllGather bus bandwidth | about 4 GB/s | 3.28 GB/s | lower |
| ReduceScatter + AllGather vs AllReduce | within 10% | 123.35 ms vs 98.55 ms, 25% higher | not met |

## 2. What the results show

**The byte identity holds; the time identity does not.** AllReduce moves 2(N−1)/N of the buffer per GPU, which equals ReduceScatter's (N−1)/N plus AllGather's (N−1)/N. That is true in the formula and in the bus-bandwidth factors, which is why the tests pass. But on this link, one AllReduce takes 98.55 ms, while a ReduceScatter followed by an AllGather takes 123.35 ms. The two half-collectives together cost 25% more time than the single call.

The likely reason is that a fused AllReduce is pipelined across the whole buffer, so each byte crosses the link once in each direction without a pause in between. Two separate calls each pay setup and synchronization costs, and each runs at a lower measured bus bandwidth (3.2 GB/s against 4.06 GB/s). This is a hypothesis about NCCL's implementation, not something this run isolates.

**The consequence for ZeRO and FSDP.** Day 6 and Day 7 treated stages 0 to 2 as having the same communication cost as data parallelism, because reduce-scatter plus all-gather moves the same bytes as all-reduce. This run shows that equal bytes do not mean equal time. On this link, sharded gradient communication is about 25% slower than DDP's all-reduce, so the memory saving from sharding comes with a measurable communication cost. That cost is not in the Day 6 table.

**The transport was host-memory staged, not direct.** The NCCL debug log reports `via SHM/direct` on every channel, with two channels in each direction. Before the run I predicted P2P. Under PHB topology, NCCL routed the traffic through shared memory. This matches the measured 4 GB/s, which is well below PCIe Gen3's 16 GB/s rating.

**Disabling P2P changed nothing measurable.** With `NCCL_P2P_DISABLE=1`:

| Collective | P2P on | P2P off | Difference |
|---|---|---|---|
| AllReduce | 98.55 ms | 99.04 ms | +0.5% |
| ReduceScatter | 62.32 ms | 62.49 ms | +0.3% |
| AllGather | 61.03 ms | 62.25 ms | +2.0% |

The differences fall within the variation expected from a single session. This is consistent with the debug log: NCCL used shared memory in both settings, so turning off peer access removed nothing. The result would differ on a topology where NCCL can use a direct peer path, such as NVLink.

## 3. Bandwidth against the link

| Link | Rating (per direction, theoretical) | Measured bus bandwidth |
|---|---|---|
| PCIe Gen3 x16 through PHB (T4) | about 16 GB/s | 4.06 GB/s (AllReduce) |

The measured value is about a quarter of the theoretical rate. This is a measured result for this topology and this collective, not a limit of the link. Published PCIe rates are not reached by NCCL through a host bridge, and this run does not separate the link from the transport.

## 4. GPU vs TPU v5p (study only)

Using published specifications, rough compute per byte of interconnect:

- H100 SXM: about 989 TFLOPS bf16 dense, 450 GB/s per direction over NVLink, which is about 2,200 FLOPs per byte
- TPU v5p: about 459 TFLOPS bf16 dense, 4,800 Gbps ICI per chip (about 600 GB/s), which is about 770 FLOPs per byte

These are ratios of spec sheet values, not benchmarks, and the TPU figure depends on how the 4,800 Gbps is counted. The comparison that matters is structural rather than numeric. NVLink gives a fully connected group within a node, then InfiniBand between nodes. The TPU v5p uses a 3D torus where each chip has six neighbors, and collectives run as rings along each axis. Dense matrix work runs on an MXU, a systolic array, and XLA compiles the whole program so collectives can be placed to overlap with compute.

No TPU was run, so none of these statements is measured here.

## 5. Limits

- **Two GPUs.** Ring and tree behavior at four or more GPUs is not measured. The ring traffic per GPU grows from 200 MB to 300 MB per phase at four GPUs.
- **One interconnect.** All measurements are PCIe through PHB. The NVLink figures in the study are published values only.
- **One buffer size.** Only the 400 MB gradient size was tested. Small-message latency and the crossover between ring and tree were not measured.
- **Single session.** Ten timed calls, one run per setting. Variation between sessions is not known, so the 0.3 to 2% P2P differences are not treated as effects.
- **Hypothesis, not isolated.** The explanation for the RS+AG penalty (pipelining in the fused call) is consistent with the data but has not been tested separately.

## 6. Reproduce

```bash
torchrun --standalone --nproc_per_node=2 scripts/collective_bench.py --out runs/coll_p2p_on.json
NCCL_DEBUG=INFO torchrun --standalone --nproc_per_node=2 scripts/collective_bench.py --iters 2 --warmup 1 --out runs/coll_debug.json
NCCL_P2P_DISABLE=1 torchrun --standalone --nproc_per_node=2 scripts/collective_bench.py --out runs/coll_p2p_off.json
python -m pytest -v tests/distributed/test_collectives.py
```
