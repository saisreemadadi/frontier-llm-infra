# Pipeline parallelism: bubble formula, 1F1B and GPipe schedules, and a timeline simulator that checks the formula.
"""Pipeline bubble math with a unit-time simulator. No GPUs needed."""

# Lets type hints be written without quotes.
from __future__ import annotations

# Provides ceil for the micro-batch target.
import math

# One operation: ("F", micro-batch) or ("B", micro-batch). A stage's plan is a list of these.
Op = tuple[str, int]


# Fraction of time a stage sits idle, when each forward and backward takes one time unit.
def bubble_fraction(stages: int, microbatches: int) -> float:
    # The schedule needs at least one stage and one micro-batch.
    if stages < 1 or microbatches < 1:
        raise ValueError("stages and microbatches must be at least 1")
    # Formula: (P - 1) / (M + P - 1).
    return (stages - 1) / (microbatches + stages - 1)


# Smallest number of micro-batches that keeps the bubble at or below the target fraction.
def microbatches_for_bubble(stages: int, target: float) -> int:
    # The target must be a fraction between 0 and 1, excluding 0.
    if not 0 < target < 1:
        raise ValueError("target must be between 0 and 1")
    # From (P-1)/(M+P-1) <= t, solve for M: M >= (P-1)(1-t)/t.
    # Round to 9 decimals first, so floating-point noise does not add a whole micro-batch.
    return math.ceil(round((stages - 1) * (1 - target) / target, 9))


# Builds the 1F1B plan for every stage: warm up with forwards, alternate one forward and one backward, then finish the backwards.
def schedule_1f1b(stages: int, microbatches: int) -> list[list[Op]]:
    P, M = stages, microbatches
    # One plan per stage.
    plan: list[list[Op]] = []
    # Build each stage's plan in turn.
    for s in range(P):
        # Early stages need more warmup forwards. Never warm up more than there are micro-batches.
        warm = min(P - s - 1, M)
        # Warmup: forwards for the first `warm` micro-batches.
        ops: list[Op] = [("F", m) for m in range(warm)]
        # Steady state: one forward, then one backward, for each remaining micro-batch.
        for i in range(M - warm):
            ops.append(("F", warm + i))
            ops.append(("B", i))
        # Cooldown: the backwards that are left after the last forward.
        for i in range(M - warm, M):
            ops.append(("B", i))
        # Store this stage's plan.
        plan.append(ops)
    return plan


# The GPipe plan: every forward first, then every backward, on every stage.
def schedule_gpipe(stages: int, microbatches: int) -> list[list[Op]]:
    # The same list for every stage, since GPipe does not change order by depth.
    return [
        [("F", m) for m in range(microbatches)] + [("B", m) for m in range(microbatches)]
        for _ in range(stages)
    ]


# Runs a plan on a timeline where every operation takes one time unit.
# An operation starts when its stage is free and its inputs are ready.
def simulate(plan: list[list[Op]]) -> dict:
    P = len(plan)
    # When each operation finishes, keyed by (kind, stage, micro-batch).
    finish: dict[tuple[str, int, int], int] = {}
    # The time at which each stage becomes free.
    free = [0] * P
    # How many operations each stage has started, which is its position in its plan.
    pos = [0] * P
    # How many operations each stage has run, for the busy time.
    busy = [0] * P
    # Total operations across all stages.
    total = sum(len(ops) for ops in plan)
    # Count of operations scheduled so far.
    done = 0

    # Keep scheduling until every operation has run.
    while done < total:
        # Track whether this pass scheduled anything, to detect deadlock.
        progressed = False
        # Look at each stage's next operation.
        for s in range(P):
            # Skip stages with no operations left.
            if pos[s] >= len(plan[s]):
                continue
            kind, m = plan[s][pos[s]]
            # Finish times of the inputs this operation needs.
            deps: list[int] = []
            if kind == "F":
                # A forward needs the previous stage's forward for the same micro-batch.
                if s > 0:
                    key = ("F", s - 1, m)
                    if key not in finish:
                        continue
                    deps.append(finish[key])
            else:
                # A backward needs this stage's own forward for the same micro-batch.
                key = ("F", s, m)
                if key not in finish:
                    continue
                deps.append(finish[key])
                # And the next stage's backward for the same micro-batch, if there is a next stage.
                if s < P - 1:
                    key = ("B", s + 1, m)
                    if key not in finish:
                        continue
                    deps.append(finish[key])
            # Start as soon as both the stage and the inputs are ready. Each operation takes 1 unit.
            start = max([free[s]] + deps)
            end = start + 1
            # Record the finish time and advance this stage.
            finish[(kind, s, m)] = end
            free[s] = end
            busy[s] += 1
            pos[s] += 1
            done += 1
            progressed = True
        # If nothing could run, the plan has a circular wait. That is a bug in the plan.
        if not progressed:
            raise RuntimeError("schedule deadlocked")

    # Total time: when the last stage finishes.
    makespan = max(free)
    # Fraction of all stage-time that was idle.
    bubble = 1 - sum(busy) / (P * makespan)
    return {"makespan": makespan, "busy": busy, "bubble": bubble}


# The largest number of micro-batches a stage holds activations for at once: forwards done minus backwards done.
def peak_inflight(stage_plan: list[Op]) -> int:
    # Current count of forwards without a matching backward yet.
    current = 0
    # Largest value that count reaches.
    peak = 0
    # Walk through the plan in order.
    for kind, _ in stage_plan:
        # A forward stores activations, so the count rises.
        if kind == "F":
            current += 1
            peak = max(peak, current)
        # A backward releases them, so the count falls.
        else:
            current -= 1
    return peak
    