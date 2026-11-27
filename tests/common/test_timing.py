import time

from frontier_llm.common.timing import timer


def test_cpu_timer_measures_sleep():
    with timer("cpu") as r:
        time.sleep(0.01)
    assert r["path"] == "cpu"
    assert r["seconds"] >= 0.009