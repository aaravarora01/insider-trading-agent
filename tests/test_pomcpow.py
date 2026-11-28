import numpy as np
import pytest

from agent.pomcpow import POMCPOWPlanner, POMCPOWPolicy
from agent.qmdp import QMDPSolver
from experiments.evaluate import run_episode
from market.sim import Action, MarketParams

PARAMS = MarketParams(horizon=20)


@pytest.fixture(scope="module")
def solver():
    return QMDPSolver(PARAMS, grid_size=61)


@pytest.mark.parametrize("leaf", ["particle", "belief"])
@pytest.mark.parametrize("outcome", [0, 1])
def test_buys_the_known_outcome(solver, outcome, leaf):
    planner = POMCPOWPlanner(PARAMS, solver, iterations=150, depth=4, leaf=leaf, seed=0)
    y = np.full(150, outcome)
    i = np.zeros(150, dtype=int)
    belief = np.zeros((2, 2))
    belief[outcome, 0] = 1.0
    # Last step, price far from the known outcome: buying a large lot of that side
    # now gains about 2.4, far more than sampling noise. (Earlier in the market
    # every action is worth about the same, since the agent can buy later.)
    log_odds = -1.5 if outcome == 1 else 1.5
    action, _ = planner.plan(y, i, t=PARAMS.horizon - 1, log_odds=log_odds, position=0,
                             cash=PARAMS.budget, belief=belief)
    assert action == (Action.BUY_YES_LARGE if outcome == 1 else Action.BUY_NO_LARGE)


def test_reproducible_with_a_seed(solver):
    def run():
        policy = POMCPOWPolicy(PARAMS, solver, iterations=30, depth=3, particles=300, seed=7)
        e = run_episode(policy, PARAMS, seed=3)
        return e.reward, [(tr.t, tr.quantity) for tr in e.trades]
    assert run() == run()


def test_respects_position_limit_and_budget(solver):
    params = MarketParams(horizon=20, budget=2.0)
    policy = POMCPOWPolicy(params, QMDPSolver(params, grid_size=61), iterations=30, depth=3,
                           particles=300, seed=1)
    for seed in range(3):
        e = run_episode(policy, params, seed)
        position, cash = 0, params.budget
        for tr in e.trades:
            position += tr.quantity
            cash -= tr.quantity * tr.price
            assert abs(position) <= params.max_position
            assert cash >= -1e-9 and cash + position >= -1e-9


def test_observation_widening_caps_children(solver):
    planner = POMCPOWPlanner(PARAMS, solver, iterations=300, depth=3, k_obs=2.0,
                             alpha_obs=0.25, seed=0)
    y = np.random.default_rng(0).integers(0, 2, 300)
    _, root = planner.plan(y, np.zeros(300, dtype=int), t=0, log_odds=0.0, position=0,
                           cash=PARAMS.budget)
    assert sum(an.n for an in root.actions) == 300
    for an in root.actions:
        assert len(an.children) <= 2.0 * max(an.n, 1) ** 0.25 + 1
        assert sum(an.counts) == an.n
