import math

import numpy as np
import pandas as pd
import pytest

from agent.belief import observation_loglik
from market.sim import MarketParams
from polymarket import replay as rp
from polymarket.observation import point_in_time_features

T0 = pd.Timestamp("2026-01-01T00:00Z")


def hour(h, minutes=0):
    return T0 + pd.Timedelta(hours=h, minutes=minutes)


def dummy_features(orders):
    """Every wallet fresh, so features are trivially point in time."""
    n = len(orders)
    return pd.DataFrame({"contracts": orders["contracts"].to_numpy(), "fresh": np.ones(n, bool),
                         "age_days": np.nan, "category_share": np.nan,
                         "longshot_bets": 0.0, "longshot_win_rate": np.nan})


def trades_frame(rows):
    """rows: (time, block, taker, side, yes_price, contracts)."""
    df = pd.DataFrame(rows, columns=["time", "block_number", "taker", "taker_side",
                                     "yes_price", "contracts"])
    return df.assign(taker_usd=df["contracts"] * df["yes_price"])


def simple_market(hours=48, reveal=40, close=60, price=0.4, orders_at=()):
    rows = [(hour(h, 30), h, "0xmm", 1, price, 10.0) for h in range(hours)]
    rows += [(hour(h, 10), 1000 + h, f"0xw{h}", 1, price, 5000.0) for h in orders_at]
    return rp.build_market("m", "incident", "q?", 1, hour(close), trades_frame(rows),
                           dummy_features, reveal=hour(reveal), onset=hour(30))


def test_adapter_bins_merges_and_keeps_real_contracts():
    rows = [
        (hour(0, 5), 1, "0xa", 1, 0.40, 1500.0),      # below LARGE_CONTRACTS: not observed
        (hour(0, 10), 2, "0xb", 1, 0.42, 3000.0),     # 0xb buys YES twice in hour 0 ...
        (hour(0, 50), 3, "0xb", 1, 0.45, 2500.0),     # ... merged into one 5,500 order
        (hour(0, 55), 4, "0xb", -1, 0.44, 2200.0),    # opposite side: separate
        (hour(2, 15), 5, "0xb", 1, 0.50, 2100.0),     # another hour: separate
        (hour(2, 20), 5, "0xb", 1, 0.50, 100.0),      # same block: part of the order above
    ]
    trades = trades_frame(rows)
    prices = rp.hourly_prices(trades)
    assert list(prices.index) == [hour(0), hour(1), hour(2)]
    assert prices.tolist() == [0.44, 0.44, 0.50]          # hour 1 has no fills: carried

    orders = rp.large_orders(trades, "m", dummy_features)
    assert sorted(orders["contracts"].tolist()) == [2200.0, 2200.0, 5500.0]
    merged = orders[orders["contracts"] == 5500.0].iloc[0]
    assert merged["time"] == hour(0, 10)                   # time of the first order

    trade = rp.to_large_trades(orders.iloc[:1])[0]
    assert trade.contracts == 5500.0 and trade.fresh and math.isnan(trade.age_days)


def test_merge_keeps_first_order_features_including_nan():
    orders = pd.DataFrame({
        "wallet": ["0xa", "0xa"], "side": [1, 1], "time": [hour(0, 1), hour(0, 2)],
        "contracts": [2000.0, 3000.0], "fresh": [True, False],
        "age_days": [np.nan, 10.0]})
    merged = rp.merge_repeat_orders(orders)
    assert len(merged) == 1 and merged["contracts"].iloc[0] == 5000.0
    assert merged["fresh"].iloc[0] and np.isnan(merged["age_days"].iloc[0])


def test_point_in_time_features_ignore_later_history():
    t = int((hour(100) - pd.Timestamp("1970-01-01", tz="UTC")) / pd.Timedelta("1s"))
    history = pd.DataFrame({
        "wallet": ["0xold", "0xold", "0xlate", "0xold"],
        "market_id": ["a", "b", "c", "m"],
        "first_fill": [t - 86400 * 10, t - 86400, t + 60, t - 86400 * 20],
        "longshot_yes": [t - 86400 * 9, t - 3600, np.nan, t - 86400 * 20],
        "longshot_no": [np.nan] * 4,
        "resolved": [t - 86400 * 5, t + 3600, t + 7200, t - 86400],   # b resolves after
        "outcome": [1.0, 1.0, 1.0, 1.0],
        "category": ["x", "y", "x", "x"],
    })
    orders = pd.DataFrame({"wallet": ["0xold", "0xlate"], "market_id": ["m", "m"],
                           "time": [hour(100), hour(100)], "contracts": [3000.0, 3000.0]})
    x = point_in_time_features(orders, history, pd.Series({"m": "x"}))
    old, late = x.iloc[0], x.iloc[1]
    assert late["fresh"]                                  # its only history is later
    assert not old["fresh"]
    assert old["age_days"] == pytest.approx(10.0)         # market m itself is excluded
    assert old["prior_markets"] == 2
    assert old["longshot_bets"] == 1                      # b had not resolved yet
    assert old["category_share"] == pytest.approx((1 + 0.5) / (2 + 1))


def test_episode_ends_the_hour_before_the_reveal():
    market = simple_market()
    rates = pd.Series(1.0, index=market.prices.index)
    obs = rp.episode(market, 24, rates, MarketParams(horizon=72))
    assert obs[0].hour == hour(16) and obs[-1].hour == hour(39)
    assert obs[-1].done and not any(o.done for o in obs[:-1])


def test_observations_before_the_reveal_do_not_depend_on_it():
    early, late = simple_market(reveal=30, orders_at=(5, 20)), simple_market(
        reveal=45, orders_at=(5, 20))
    params = MarketParams(horizon=72)
    clock = rp.FlowClock()
    a = rp.episode(early, 100, rp.uninformed_rates(early, clock, 3.0), params)
    b = rp.episode(late, 100, rp.uninformed_rates(late, clock, 3.0), params)
    for x, y in zip(a[:-1], b):                           # the last of `a` is done
        assert (x.hour, x.t, x.price, x.trades, x.uninformed_rate) == \
               (y.hour, y.t, y.price, y.trades, y.uninformed_rate)
    # The clock counts down to the scheduled close (hour 60), not the reveal.
    # The hour starting at 42:00 ends at 43:00, 17 hours before the close.
    assert [o.t for o in b[-3:]] == [72 - (60 - 43), 72 - (60 - 44), 72 - (60 - 45)]


def test_clock_is_capped_far_from_close():
    market = simple_market(close=200)
    t = rp.agent_clock(market, market.prices.index, 72)
    assert t[0] == 0 and t.max() < 72


def test_flow_clock_recovers_a_known_shape():
    true = {(-math.inf, 0): 3.0, (0, 6): 3.0, (6, 24): 3.0, (24, 72): 2.0, (72, 168): 1.0,
            (168, 720): 0.5, (720, math.inf): 0.25}
    rng = np.random.default_rng(0)
    samples = []
    for level in (0.5, 2.0, 8.0):                          # markets of different activity
        h = np.tile(np.arange(1, 1000)[::-1], 10).astype(float)
        g = np.array([next(v for (lo, hi), v in true.items() if lo <= x < hi) for x in h])
        samples.append(pd.DataFrame({"hours_to_close": h, "n": rng.poisson(level * g)}))
    clock = rp.fit_flow_clock(samples)
    got = clock.multiplier([3.0, 12.0, 48.0, 100.0, 300.0, 900.0])
    assert got == pytest.approx([3.0, 3.0, 2.0, 1.0, 0.5, 0.25], rel=0.15)


def test_flow_clock_bin_seen_in_one_market_borrows_the_safer_value():
    far = pd.DataFrame({"hours_to_close": [100.0] * 50 + [30.0] * 50, "n": [1] * 50 + [2] * 50})
    near = pd.DataFrame({"hours_to_close": [100.0] * 50 + [30.0] * 50 + [3.0] * 5,
                         "n": [1] * 50 + [2] * 50 + [40] * 5})
    clock = rp.fit_flow_clock([far, near])
    assert clock.multiplier(3.0) == pytest.approx(clock.multiplier(30.0))


def test_uninformed_rate_uses_only_past_hours():
    market = simple_market(orders_at=(10, 11, 12))
    clock = rp.FlowClock()
    rates = rp.uninformed_rates(market, clock, prior_rate=3.0)
    busier = simple_market(orders_at=(10, 11, 12, 20))
    rates2 = rp.uninformed_rates(busier, clock, prior_rate=3.0)
    assert (rates.loc[:hour(20)] == rates2.loc[:hour(20)]).all()   # hour 20 itself unchanged
    assert rates2.loc[hour(21)] > rates.loc[hour(21)]


def test_news_channel_is_off_for_real_data():
    params = rp.agent_params(MarketParams())
    assert params.news_mean == 0 and params.news_weight == 0
    assert params.noise_sd == pytest.approx(math.hypot(0.30, 0.15))
    obs = rp.ReplayObservation(t=0, price=0.5, news=1.7, score=0.0, executed=0, done=False)
    ll = observation_loglik(obs, 0.0, rp.filter_params(MarketParams()),
                            flow_loglik=lambda o, p: np.zeros((2, 2)))
    # Price unchanged: only the public drift separates outcomes, and news adds nothing.
    zero = rp.ReplayObservation(t=0, price=0.5, news=0.0, score=0.0, executed=0, done=False)
    ll0 = observation_loglik(zero, 0.0, rp.filter_params(MarketParams()),
                             flow_loglik=lambda o, p: np.zeros((2, 2)))
    assert ll - ll.max() == pytest.approx(ll0 - ll0.max())


def test_trailing_fresh_share_uses_past_orders_and_shrinks():
    market = simple_market(orders_at=range(5, 25))       # every order is from a fresh wallet
    share = rp.trailing_fresh_share(market, prior_prob=0.1)
    assert share.loc[hour(5)] == pytest.approx(0.1)        # nothing before hour 5
    assert share.loc[hour(25)] == pytest.approx((20 + 50 * 0.1) / (20 + 50))
    assert share.is_monotonic_increasing


def test_composition_ignores_how_many_balanced_orders_arrive():
    from market.flow import FlowParams, LargeTrade
    flow = FlowParams()
    t = LargeTrade(1, 5000.0, False, 100.0, 0.3, 5, 0.2)
    u = LargeTrade(-1, 5000.0, False, 100.0, 0.3, 5, 0.2)
    one = rp.composition_loglik((t, u), flow, cap=math.inf)
    ten = rp.composition_loglik((t, u) * 5, flow, cap=math.inf)
    # Balanced flow: insider evidence does not grow with volume beyond 5x the pair.
    assert (ten - ten[:, :1]) == pytest.approx(5 * (one - one[:, :1]))
    assert np.all((one - one[:, :1])[:, 1] < 0)            # balanced flow argues against


def test_llr_cap_bounds_each_order():
    from market.flow import FlowParams, LargeTrade
    flow = FlowParams()
    loud = LargeTrade(1, 1e6, True, math.nan, math.nan, 0, math.nan)   # very insider-like
    capped = rp.composition_loglik((loud,), flow, cap=1.0)
    free = rp.composition_loglik((loud,), flow, cap=math.inf)
    assert (capped[1, 1] - capped[1, 0]) < (free[1, 1] - free[1, 0])
    bound = math.log(1 + (flow.insider_rate + flow.copy_follow_rate) * math.e
                     / (flow.retail_rate / 2 + flow.copy_base_rate / 2))
    assert capped[1, 1] - capped[1, 0] <= bound


# ---------------------------------------------------------------- price noise and insider jumps

def test_vwap_weights_by_volume():
    rows = [(hour(0, 10), 1, "0xa", 1, 0.40, 100.0), (hour(0, 50), 2, "0xb", 1, 0.60, 300.0),
            (hour(2, 5), 3, "0xc", 1, 0.50, 10.0)]
    m = rp.build_market("m", "calibration", "q?", 1, hour(10), trades_frame(rows), dummy_features,
                        reveal=hour(3))
    assert m.quotes.iloc[0] == pytest.approx(0.55)      # (0.4*100 + 0.6*300) / 400
    assert m.quotes.iloc[1] == pytest.approx(0.55)      # no fills: carried forward
    assert m.prices.iloc[0] == pytest.approx(0.60)      # last fill, used for the reveal


def test_price_noise_fit_recovers_student_t():
    rng = np.random.default_rng(0)
    p = rng.uniform(0.05, 0.95, 20000)
    h = 2 * (p * (1 - p)) ** -2
    true = rp.PriceNoise(s=0.02, kappa=2e-5, dof=2.0)
    dx = np.sqrt(true.s ** 2 + true.kappa * h) * rng.standard_t(true.dof, len(p))
    est = rp.fit_price_noise([pd.DataFrame({"dx": dx, "h": h})])
    assert est.s == pytest.approx(true.s, rel=0.1)
    assert est.dof == pytest.approx(true.dof, rel=0.15)
    assert est.kappa == pytest.approx(true.kappa, rel=0.3)


def test_insider_jump_fit_recovers_mixture():
    rng = np.random.default_rng(1)
    noise = rp.PriceNoise(s=0.02, kappa=0.0, dof=3.0)
    n = 6000
    jump = rng.random(n) < 0.3
    dx = np.where(jump, rng.normal(0.3, 0.1, n), noise.s * rng.standard_t(noise.dof, n))
    est = rp.fit_insider_jumps(pd.DataFrame({"dx": dx, "scale": noise.s}), noise, public_drift=0.0)
    assert est.prob == pytest.approx(0.3, abs=0.03)
    assert est.mean == pytest.approx(0.3, abs=0.02)
    assert est.sd == pytest.approx(0.1, abs=0.02)


def test_jump_likelihood_reads_a_large_move_as_an_insider_on_that_side():
    params = MarketParams(news_mean=0.0, news_weight=0.0, impact=0.0, noise_sd=0.02,
                          obs_noise_sd=0.02, price_tail_dof=1.5, insider_jump_prob=0.3,
                          insider_jump_mean=0.3, insider_jump_sd=0.1)
    obs = rp.ReplayObservation(t=1, price=0.5, news=0.0, score=0.0, executed=0, done=False)
    prev_up = math.log(0.5 / 0.5) - 0.3          # the price rose by 0.3 log-odds
    ll = observation_loglik(obs, prev_up, params, lambda o, p: np.zeros((2, 2)))
    assert ll[1, 1] > ll[1, 0] and ll[1, 1] > ll[0, 1]     # YES-side insider is the best fit
    # A tiny move barely distinguishes the hypotheses: no whipsaw on ticks.
    small = observation_loglik(obs, -0.005, params, lambda o, p: np.zeros((2, 2)))
    assert abs(small[1, 1] - small[0, 1]) < 0.1


def test_default_params_keep_the_gaussian_price_term():
    from agent.belief import normal_logpdf
    params = MarketParams()
    obs = rp.ReplayObservation(t=1, price=0.6, news=0.2, score=0.0, executed=0, done=False)
    ll = observation_loglik(obs, 0.1, params, lambda o, p: np.zeros((2, 2)))
    move = math.log(0.6 / 0.4) - 0.1 - params.news_weight * 0.2
    sign = np.array([[-1.0], [1.0]])
    expected = (normal_logpdf(0.2, params.news_mean * sign, params.news_sd)
                + normal_logpdf(move, (params.insider_drift * np.array([[0.0, 1.0]])
                                       + params.public_drift) * sign, params.noise_sd))
    assert np.allclose(ll, expected)


def test_frozen_model_loads_from_committed_files():
    from experiments.replay import FrozenModel
    model = FrozenModel()
    p = model.params()
    assert p.insider_jump_prob > 0 and p.price_tail_dof < 10 and p.obs_noise_sd is not None
    assert p.insider_drift == pytest.approx(p.insider_jump_prob * p.insider_jump_mean)
    assert model.clock().multiplier([100.0])[0] == pytest.approx(1.0, rel=0.05)


def test_v2_warmup_reads_history_without_trading_and_returns_window_beliefs():
    from agent.qmdp import QMDPSolver
    from agent.belief import BeliefFilter
    from experiments import replay as er
    model = er.FrozenModel()
    params = model.params()
    agent_p = rp.agent_params(params)
    market = simple_market(orders_at=(5, 6, 7, 20))
    rates = pd.Series(0.1, index=market.prices.index)
    warm, obs = er.warm_episode(market, 12, 24, rates, agent_p)
    assert warm[-1].hour + pd.Timedelta(hours=1) == obs[0].hour and obs[-1].hour == hour(39)
    assert obs[0].hour == hour(28) and obs[0].trades == ()          # hour 28 has no orders
    solver = QMDPSolver(agent_p, model_insiders=True)

    def exact(cls, aware, name):
        pol = cls(agent_p, solver, model_insiders=aware)
        pol.filter = BeliefFilter(rp.filter_params(params), model_insiders=aware,
                                  flow_loglik=rp.clock_flow_loglik)
        pol.name = name
        return pol

    cold, = [p for p in er.v2_policies(exact, 0, 1e9) if p.name == "QMDP v2"]
    hot, = [p for p in er.v2_policies(exact, 24, 1e9) if p.name == "QMDP v2"]
    rc = er.run_policy(cold, obs, market, params)
    rh = er.run_policy(hot, obs, market, params, warm)
    assert len(rc.beliefs) == len(rh.beliefs) == len(obs)
    assert not rc.trades and not rh.trades                           # margin blocks all trades
    # the warm filter starts the window having already seen the early orders
    assert rh.beliefs[0][:, 1].sum() > rc.beliefs[0][:, 1].sum()
