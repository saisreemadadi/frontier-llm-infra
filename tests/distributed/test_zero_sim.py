# Checks that sharded AdamW matches full AdamW, and that each rank holds only its share of the optimizer state.
import torch

# The simulator under test.
from frontier_llm.distributed.zero_sim import Zero1Simulator


# Runs 3 steps of sharded and full AdamW on the same gradients, and compares the parameters after each step.
def test_sharded_adamw_matches_full_adamw():
    # Fix the seed so the test is repeatable.
    torch.manual_seed(0)
    # 1001 is not divisible by 4, so the shards are uneven. This tests the edge case.
    n_params = 1001
    # Number of simulated ranks.
    n_ranks = 4
    # Starting weights, shared by both versions.
    init = torch.randn(n_params)

    # The sharded version.
    sim = Zero1Simulator(init, n_ranks, lr=1e-2)
    # The reference version: one parameter and one standard AdamW optimizer.
    ref = torch.nn.Parameter(init.clone())
    ref_opt = torch.optim.AdamW([ref], lr=1e-2, weight_decay=0.0)

    # Run three steps, each with new random gradients for every rank.
    for _ in range(3):
        grads = [torch.randn(n_params) for _ in range(n_ranks)]
        # Sharded update.
        got = sim.step(grads)
        # Reference update, using the same averaged gradient.
        ref.grad = torch.stack(grads).mean(dim=0)
        ref_opt.step()
        # The two must agree to within 1e-6 at every element.
        assert torch.allclose(got, ref.detach(), atol=1e-6)


# Checks that each rank holds optimizer state for only its own shard, which is 2 values per parameter in that shard.
def test_each_rank_holds_one_nth_of_optimizer_state():
    # 1000 divides evenly by 4, so each shard has 250 parameters.
    sim = Zero1Simulator(torch.zeros(1000), 4, lr=1e-2)
    # One step creates the optimizer state, which is lazily initialized.
    sim.step([torch.ones(1000)] * 4)
    # Each rank should hold 2 * 250 = 500 values (m and v for its shard).
    assert sim.optimizer_elements_per_rank() == [500, 500, 500, 500]
    