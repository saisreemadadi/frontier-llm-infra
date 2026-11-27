"""Phase 1 benchmark runner. Day 1: loads config and wires the logger. The sweep lands on Day 4+."""

from __future__ import annotations

import argparse

from frontier_llm.common.config import BenchConfig, load_config
from frontier_llm.common.jsonlog import get_logger


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="frontier-llm-infra Phase 1 benchmark runner")
    parser.add_argument("--config", required=True, help="path to a bench YAML, e.g. configs/bench/hf_bf16.yaml")
    args = parser.parse_args(argv)

    log = get_logger()
    cfg = load_config(args.config, BenchConfig)
    log.info("bench_config_loaded", extra={"fields": cfg.model_dump()})
    log.info("bench_sweep_not_implemented", extra={"fields": {"note": "harness lands on Day 4+"}})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())