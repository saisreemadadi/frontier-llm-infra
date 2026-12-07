# Checks the bubble formula, the 1F1B schedule, and the timeline simulator against the formula.
import pytest

# The functions under test.
from frontier_llm.distributed.pipeline_math import (
    bubble_fraction,
    microbatches_for_bubble,
    peak_inflight,
    schedule_1f1b,
    schedule_gpipe,
    simulate,
)


# Checks the formula on hand-computed values.
def test_bubble_formula_values():
    # 4 stages, 8 micro-batches: 3/11.
    assert bubble_fraction(4, 8) == pytest.approx(3 / 11)
    # 4 stages, 32 micro-batches: 3/35.
    assert bubble_fraction(4, 32) == pytest.approx(3 / 35)
    # One stage has no bubble.
    assert bubble_fraction(1, 8) == 0.0


# Checks that the micro-batch target is the smallest value that meets the bubble goal.
def test_microbatches_for_bubble_is_minimal():
    # For 4 stages and a 10% bubble, the answer is 27.
    m = microbatches_for_bubble(4, 0.10)
    assert m == 27
    # 27 meets the target, and 26 does not.
    assert bubble_fraction(4, m) <= 0.10
    assert bubble_fraction(4, m - 1) > 0.10


# Checks that each stage runs every forward and every backward exactly once, in a valid order.
def test_1f1b_schedule_is_complete_and_ordered():
    P, M = 4, 8
    plan = schedule_1f1b(P, M)
    for s, ops in enumerate(plan):
        # Each micro-batch appears once as a forward and once as a backward.
        assert sorted(m for k, m in ops if k == "F") == list(range(M))
        assert sorted(m for k, m in ops if k == "B") == list(range(M))
        # Each backward comes after its own forward.
        pos = {op: i for i, op in enumerate(ops)}
        for m in range(M):
            assert pos[("F", m)] < pos[("B", m)]


# Checks the timeline simulator against the formula over a grid of sizes.
def test_simulated_bubble_matches_formula():
    for P in range(1, 7):
        for M in range(1, 13):
            result = simulate(schedule_1f1b(P, M))
            # Makespan: 2 (M + P - 1) time units.
            assert result["makespan"] == 2 * (M + P - 1)
            # Bubble: the formula.
            assert result["bubble"] == pytest.approx(bubble_fraction(P, M), abs=1e-12)


# Checks that GPipe and 1F1B have the same bubble, so the gain from 1F1B is memory.
def test_gpipe_and_1f1b_have_same_bubble():
    for P, M in [(4, 8), (3, 6), (2, 4)]:
        a = simulate(schedule_1f1b(P, M))["bubble"]
        b = simulate(schedule_gpipe(P, M))["bubble"]
        assert a == pytest.approx(b, abs=1e-12)


# Checks the memory claim: 1F1B holds at most P - s micro-batches on stage s, and GPipe holds all M.
def test_inflight_memory_1f1b_vs_gpipe():
    P, M = 4, 8
    f1b = schedule_1f1b(P, M)
    gp = schedule_gpipe(P, M)
    for s in range(P):
        # 1F1B: stage s holds at most P - s, or M if M is smaller.
        assert peak_inflight(f1b[s]) == min(P - s, M)
        # GPipe: every stage holds all M.
        assert peak_inflight(gp[s]) == M
        