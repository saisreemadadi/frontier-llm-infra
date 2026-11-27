# frontier-llm-infra

A from-scratch study of LLM inference and training systems: a Llama-compatible Mini-GPT,
a quantization benchmark against vLLM, and (Phase 3) FSDP + tensor-parallel training.

**Status:** Day 1. Infrastructure and contracts are in place. Benchmarks and model training are pending.

## Quickstart

```powershell
uv sync --extra dev
uv run pytest -q
```

## Results

Pending the Phase 1 sweep. Legacy numbers are in `results/legacy/` with hardware notes and are not comparable to new runs.