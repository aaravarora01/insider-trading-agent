"""Binary prediction market in which an informed trader may become active.

This module is the interface between the market side and the agent side:

    state, obs = reset(params, rng)
    state, obs, reward = step(state, action, rng, params)

Agents see only `Observation`. The hidden parts of `MarketState` (the outcome
and when the insider became active) are for planners that sample states and
for evaluation.

Dynamics are in log-odds, x = logit(price). With s = +1 if YES wins and -1
otherwise:

    x' = x + impact * dq + news_weight * news + (insider_drift * insider + public_drift) * s + noise
    news  ~ N(news_mean * s, news_sd^2)
    noise ~ N(0, noise_sd^2)
    public_drift = noise_sd^2 / 2

Each step also reports the large trades placed by other participants (retail,
the insider, copy-bots) with the wallet features behind them; see
`market.flow`. `score` summarizes them as a log-likelihood ratio for an active
insider.

An inactive insider becomes active with probability `onset_rate` per step and
stays active.

Efficient price. Without an insider the price is the exact posterior given all
public information, so watching it carries no edge:

- news_weight = 2 * news_mean / news_sd^2 makes each news term its own
  log-likelihood ratio.
- The noise term is public information the agent does not see (other news,
  other traders' views), not pure noise. A log-odds move of N(c * s, sigma^2)
  is its own log-likelihood ratio exactly when c = sigma^2 / 2, hence
  `public_drift`. The filter's posterior over the outcome then equals the
  price, step for step.

Earlier versions made the noise pure noise (`efficient_price=False`). The
price then wandered away from the posterior given news, and an agent that saw
the news could profit from the gap even in markets without an insider.

Accounting: buying a NO contract at YES price p costs 1 - p and pays
1 - outcome, which is the same profit and loss as selling a YES contract at p.
We therefore track one signed position (negative means NO). Trading dq
contracts at price p pays -dq * p, and the position settles for
position * outcome.

Budget: the agent starts with `budget` in cash and must stay solvent, able to
pay out whichever way the market resolves: cash >= 0 (YES loses) and
cash + position >= 0 (YES wins). For a long YES position this is "cost <=
cash"; for NO it is "position * (1 - p) <= cash". Orders that would break it
are shrunk until they fit. Planners that ignore cash (QMDP) still see the
position limit; with the default budget equal to max_position, the budget only
binds after losses.

Policies return an `Action` (fixed lots) or an `Order` for an exact number of
contracts.

Limit orders only (`maker_only`, the default, as in the proposal: makers pay
no fees). Each step the agent's order rests at the current price. It fills,
whole, if a large taker order arrives on the other side (a taker buying NO
fills our YES bid, and vice versa) and reaches our quote: each such order
does with probability `maker_fill_share`, so P(fill) = 1 - (1 - share)^n for
n opposite large orders this step. Unfilled orders lapse; the policy may post
again. A resting order does not move the price, so there is no impact, but it
is picked off: an insider buying YES fills our NO bids just before the price
moves their way. With `maker_only=False` orders take liquidity at the
post-impact price (the earlier model).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from enum import IntEnum

import numpy as np

from market.flow import (FlowParams, LargeTrade, flow_loglik, flow_rates, insider_score,
                         sample_flow)


@dataclass(frozen=True)
class MarketParams:
    horizon: int = 50
    onset_rate: float = 0.02
    insider_drift: float = 0.15
    news_mean: float = 0.15
    news_sd: float = 1.0
    news_weight: float = 0.30
    noise_sd: float = 0.15
    flow: FlowParams = field(default_factory=FlowParams)
    impact: float = 0.02
    fee: float = 0.0
    small_lot: int = 1
    large_lot: int = 3
    max_position: int = 6
    budget: float = 6.0          # starting cash; each contract pays 1
    maker_only: bool = True      # post limit orders (see module docstring)
    maker_fill_share: float = 0.5  # chance each opposite large taker order fills our quote
    initial_price_range: tuple[float, float] = (0.2, 0.8)
    efficient_price: bool = True  # False: noise is pure noise (the old model)
    # How the filters read observed prices (agent.belief.observation_loglik).
    # The simulator ignores these; they model real prices in polymarket.replay:
    # tick and bid-ask noise that grows near 0 and 1, and heavy tails.
    obs_noise_sd: float | None = None   # sd (t: scale) of an hourly move away from 0, 1; None: noise_sd
    tick_noise: float = 0.0             # extra variance kappa * (h(p) + h(p_prev)), h = 1/(p(1-p))^2
    price_tail_dof: float = math.inf    # Student-t degrees of freedom; inf: Gaussian
    # Insider as jumps (filters only): while active, each step's move is, with
    # probability insider_jump_prob, a jump toward the outcome ~ N(mean, sd)
    # instead of a quiet move. 0 keeps the steady-drift model (insider_drift).
    insider_jump_prob: float = 0.0
    insider_jump_mean: float = 0.0
    insider_jump_sd: float = 1.0

    @property
    def public_drift(self) -> float:
        """Drift toward the outcome that makes the noise term informative."""
        return self.noise_sd ** 2 / 2 if self.efficient_price else 0.0


class Action(IntEnum):
    HOLD = 0
    BUY_YES_SMALL = 1
    BUY_YES_LARGE = 2
    BUY_NO_SMALL = 3
    BUY_NO_LARGE = 4
    EXIT = 5


@dataclass(frozen=True)
class Order:
    """Trade exactly `quantity` contracts: positive buys YES, negative buys NO."""

    quantity: int


@dataclass(frozen=True)
class MarketState:
    t: int
    log_odds: float
    position: int
    outcome: int
    onset: int | None  # step at which the insider became active
    flow_types: tuple[int, ...] = ()  # true TraderType of each trade in the last Observation
    cash: float = 0.0

    @property
    def price(self) -> float:
        return float(sigmoid(self.log_odds))

    @property
    def insider(self) -> bool:
        return self.onset is not None


@dataclass(frozen=True)
class Observation:
    t: int
    price: float
    news: float
    score: float     # insider log-likelihood ratio of `trades`
    executed: int    # signed contracts we traded on the last step
    done: bool
    trades: tuple[LargeTrade, ...] = ()  # other participants' large trades this step
    cash: float = 0.0    # our cash after this step's trade (and settlement, when done)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def logit(p):
    return np.log(p) - np.log1p(-p)


def outcome_sign(outcome: int) -> int:
    return 1 if outcome == 1 else -1


def requested_quantity(position: int, action: Action | Order, params: MarketParams) -> int:
    if isinstance(action, Order):
        return int(action.quantity)
    return {
        Action.HOLD: 0,
        Action.BUY_YES_SMALL: params.small_lot,
        Action.BUY_YES_LARGE: params.large_lot,
        Action.BUY_NO_SMALL: -params.small_lot,
        Action.BUY_NO_LARGE: -params.large_lot,
        Action.EXIT: -position,
    }[Action(action)]


def solvent(cash: float, position: int, quantity: int, log_odds: float,
            params: MarketParams) -> bool:
    """Whether trading `quantity` leaves us able to pay out either way."""
    after = cash + float(trade_cash(quantity, execution_price(log_odds, quantity, params), params))
    return after >= -1e-9 and after + position + quantity >= -1e-9


def executed_quantity(position: int, action: Action | Order, params: MarketParams,
                      cash: float | None = None, log_odds: float | None = None) -> int:
    """Signed contracts traded by `action`, after the position limit and, when
    `cash` is given, shrunk until the trade is solvent."""
    limit = params.max_position
    requested = requested_quantity(position, action, params)
    quantity = int(np.clip(position + requested, -limit, limit)) - position
    if cash is not None:
        while quantity != 0 and not solvent(cash, position, quantity, log_odds, params):
            quantity -= int(np.sign(quantity))
    return quantity


def fill_price(log_odds, quantity: int, params: MarketParams):
    """A taker order moves the price before it fills, so we pay our own impact."""
    return sigmoid(log_odds + params.impact * quantity)


def execution_price(log_odds, quantity: int, params: MarketParams):
    """Limit orders fill at the quoted (current) price; taker orders at fill_price."""
    return sigmoid(log_odds) if params.maker_only else fill_price(log_odds, quantity, params)


def own_impact(params: MarketParams) -> float:
    """How much our filled contracts move the price: resting orders do not."""
    return 0.0 if params.maker_only else params.impact


def opposite_side_index(quantity: int) -> int:
    """Side index (market.flow.side_index) of the taker orders that fill our quote."""
    return 0 if quantity > 0 else 1


def maker_fill_prob(quantity: int, outcome: int, insider: bool, params: MarketParams) -> float:
    """P(our resting order fills this step | hidden state): opposite large taker
    orders are Poisson, each reaching our quote with probability maker_fill_share."""
    if quantity == 0:
        return 0.0
    if not params.maker_only:
        return 1.0
    rate = flow_rates(outcome, insider, params.flow)[:, opposite_side_index(quantity)].sum()
    return float(1.0 - np.exp(-params.maker_fill_share * rate))


def maker_fills(quantity: int, trades, u: float, params: MarketParams) -> int:
    """Whether a resting order fills given this step's large trades and a uniform u."""
    if quantity == 0 or not params.maker_only:
        return quantity
    side = 1 if opposite_side_index(quantity) == 1 else -1
    n = sum(1 for tr in trades if tr.side == side)
    return quantity if u < 1.0 - (1.0 - params.maker_fill_share) ** n else 0


def trade_cash(quantity: int, price, params: MarketParams):
    return -quantity * price - params.fee * abs(quantity)


def reset(params: MarketParams, rng: np.random.Generator) -> tuple[MarketState, Observation]:
    price = rng.uniform(*params.initial_price_range)
    outcome = int(rng.random() < price)
    state = MarketState(t=0, log_odds=float(logit(price)), position=0,
                        outcome=outcome, onset=None, cash=params.budget)
    obs = Observation(t=0, price=price, news=0.0, score=0.0, executed=0, done=False,
                      cash=params.budget)
    return state, obs


def step(state: MarketState, action: Action | Order, rng: np.random.Generator,
         params: MarketParams) -> tuple[MarketState, Observation, float]:
    requested = executed_quantity(state.position, action, params, state.cash, state.log_odds)

    onset = state.onset
    if onset is None and rng.random() < params.onset_rate:
        onset = state.t + 1
    insider = onset is not None

    s = outcome_sign(state.outcome)
    news = rng.normal(params.news_mean * s, params.news_sd)
    noise = rng.normal(0.0, params.noise_sd)
    trades, types = sample_flow(state.outcome, insider, params.flow, rng)
    quantity = maker_fills(requested, trades, rng.random(), params)
    reward = float(trade_cash(quantity, execution_price(state.log_odds, quantity, params), params))
    position = state.position + quantity
    log_odds = (state.log_odds
                + own_impact(params) * quantity
                + params.news_weight * news
                + (params.insider_drift * insider + params.public_drift) * s
                + noise)
    score = insider_score(flow_loglik(trades, params.flow))

    t = state.t + 1
    done = t >= params.horizon
    if done:
        reward += position * state.outcome

    cash = state.cash + reward
    next_state = replace(state, t=t, log_odds=log_odds, position=position, onset=onset,
                         flow_types=types, cash=cash)
    obs = Observation(t=t, price=float(sigmoid(log_odds)), news=news, score=score,
                      executed=quantity, done=done, trades=trades, cash=cash)
    return next_state, obs, reward
