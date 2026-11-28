import numpy as np

from agent.belief import BeliefFilter
from market import sim
from market.sim import Action, MarketParams

PARAMS = MarketParams()


def simulate(filter_, markets, seed=1):
    rng = np.random.default_rng(seed)
    prob_insider, insider, prob_yes, outcome = [], [], [], []
    for _ in range(markets):
        state, obs = sim.reset(PARAMS, rng)
        filter_.reset(obs)
        while not obs.done:
            state, obs, _ = sim.step(state, Action.HOLD, rng, PARAMS)
            filter_.update(obs)
            prob_insider.append(filter_.prob_insider)
            insider.append(state.insider)
        prob_yes.append(filter_.prob_yes)
        outcome.append(state.outcome)
    return (np.array(prob_insider), np.array(insider),
            np.array(prob_yes), np.array(outcome))


def test_insider_belief_is_calibrated():
    prob, truth, _, _ = simulate(BeliefFilter(PARAMS), markets=300)
    assert abs(prob.mean() - truth.mean()) < 0.03
    confident = prob > 0.8
    assert truth[confident].mean() > 0.9


def test_outcome_belief_is_calibrated():
    _, _, prob_yes, outcome = simulate(BeliefFilter(PARAMS), markets=300)
    assert abs(prob_yes.mean() - outcome.mean()) < 0.05


def test_insider_blind_filter_never_suspects_an_insider():
    prob, _, _, _ = simulate(BeliefFilter(PARAMS, model_insiders=False), markets=20)
    assert np.all(prob == 0.0)


def test_buy_and_hold_spends_a_fraction_of_the_budget():
    from agent.policies import BuyAndHold
    params = MarketParams(budget=10.0, max_position=100)
    policy = BuyAndHold(params, fraction=0.5)
    obs = sim.Observation(t=0, price=0.7, news=0.0, score=0.0, executed=0, done=False)
    policy.reset(obs)
    assert policy.act() == sim.Order(7)        # 5 / 0.70 -> 7 YES contracts
    assert policy.act() == sim.Order(7)        # a limit order is reposted until it fills
    policy.update(sim.Observation(t=1, price=0.7, news=0.0, score=0.0, executed=7, done=False))
    assert policy.act() == Action.HOLD
    policy.reset(sim.Observation(t=0, price=0.2, news=0.0, score=0.0, executed=0, done=False))
    assert policy.act() == sim.Order(-6)       # 5 / 0.80 -> 6 NO contracts


def test_price_is_the_posterior_without_insiders():
    """Efficient price: with no insiders, the filter's P(YES) is the price itself."""
    params = MarketParams(onset_rate=0.0)
    rng = np.random.default_rng(4)
    for _ in range(5):
        state, obs = sim.reset(params, rng)
        f = BeliefFilter(params, model_insiders=False)
        f.reset(obs)
        while not obs.done:
            state, obs, _ = sim.step(state, Action.HOLD, rng, params)
            f.update(obs)
            assert abs(f.prob_yes - obs.price) < 1e-9


def test_no_edge_in_insider_free_markets():
    """An agent that only watches news and prices cannot beat an efficient price."""
    from agent.policies import QMDPPolicy
    from agent.qmdp import QMDPSolver
    from experiments.evaluate import run_episode
    params = MarketParams(onset_rate=0.0)
    policy = QMDPPolicy(params, QMDPSolver(params, model_insiders=False), model_insiders=False)
    returns = np.array([run_episode(policy, params, seed).reward for seed in range(200)])
    assert returns.mean() < 2 * returns.std(ddof=1) / np.sqrt(len(returns))
