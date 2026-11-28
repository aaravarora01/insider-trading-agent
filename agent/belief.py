"""Exact Bayes filter over the hidden pair (outcome, insider active).

Both are binary and everything else is observed, so the belief is a 2x2 table
b[outcome, insider]. Wallet types are summed out inside the flow likelihood.
`agent.particle.ParticleFilter` is the sampling version the proposal
describes; it uses the same `observation_loglik` and converges to this filter.
"""
from __future__ import annotations

from typing import Callable

import numpy as np

from market import flow
from market.sim import MarketParams, Observation, logit, own_impact, sigmoid

# log P(other participants' trades | outcome, insider), indexed [outcome, insider].
FlowLogLikelihood = Callable[[Observation, MarketParams], np.ndarray]

SIGN = np.array([[-1.0], [1.0]])     # rows: outcome NO, YES
ACTIVE = np.array([[0.0, 1.0]])      # columns: insider inactive, active


def normal_logpdf(x, mean, sd):
    return -0.5 * ((x - mean) / sd) ** 2 - np.log(sd)


def student_t_logpdf(x, mean, scale, dof):
    """Up to a constant in `dof`."""
    return -0.5 * (dof + 1) * np.log1p(((x - mean) / scale) ** 2 / dof) - np.log(scale)


def normal_logpdf_full(x, mean, sd):
    return -0.5 * ((x - mean) / sd) ** 2 - np.log(sd) - 0.5 * np.log(2 * np.pi)


def student_t_logpdf_full(x, mean, scale, dof):
    from math import lgamma, log, pi
    const = lgamma((dof + 1) / 2) - lgamma(dof / 2) - 0.5 * log(dof * pi)
    return const + student_t_logpdf(x, mean, scale, dof)


def price_move_sd(price: float, prev_price: float, params: MarketParams) -> float:
    """sd (or Student-t scale) of the unexplained log-odds move between two observed prices.

    Rounding a price to a tick (or a fill landing on the bid or the ask) is a
    small error in price but a large one in log-odds near 0 and 1:
    d logit(p) = dp / (p (1 - p)). `tick_noise` scales that term."""
    base = params.noise_sd if params.obs_noise_sd is None else params.obs_noise_sd
    if params.tick_noise == 0.0:
        return base
    h = (price * (1 - price)) ** -2 + (prev_price * (1 - prev_price)) ** -2
    return float(np.sqrt(base ** 2 + params.tick_noise * h))


def price_move_loglik(move: float, mean: np.ndarray, sd: float, params: MarketParams) -> np.ndarray:
    """Gaussian with this sd, or with `price_tail_dof` set, Student-t with this
    scale (heavy tails may have no finite variance, so the scale is what is fitted)."""
    dof = params.price_tail_dof
    if not np.isfinite(dof):
        return normal_logpdf(move, mean, sd)
    return student_t_logpdf(move, mean, sd, dof)


def simulator_flow_loglik(obs: Observation, params: MarketParams) -> np.ndarray:
    """The simulator's own flow model, with wallet type marginalized out."""
    return flow.flow_loglik(obs.trades, params.flow)


def observation_loglik(obs: Observation, prev_log_odds: float, params: MarketParams,
                       flow_loglik: FlowLogLikelihood = simulator_flow_loglik) -> np.ndarray:
    """log P(obs | outcome, insider) as a 2x2 array [outcome, insider].

    The price move not explained by our own trade or the news is the insider's
    drift plus the market's other public information (`public_drift` plus
    noise); the news and the other participants' trades are scored directly.
    On real prices (`polymarket.replay`) the move's sd grows near 0 and 1
    (`tick_noise`) and its tails are Student-t (`price_tail_dof`); with the
    defaults it is Gaussian with sd `noise_sd`, matching the simulator.
    """
    p = params
    unexplained = (float(logit(obs.price)) - prev_log_odds
                   - own_impact(p) * obs.executed
                   - p.news_weight * obs.news)
    sd = price_move_sd(obs.price, float(sigmoid(prev_log_odds)), p)
    if p.insider_jump_prob > 0:
        price = jump_price_loglik(unexplained, sd, p)
    else:
        mean = (p.insider_drift * ACTIVE + p.public_drift) * SIGN
        price = price_move_loglik(unexplained, mean, sd, p)
    return (normal_logpdf(obs.news, p.news_mean * SIGN, p.news_sd)
            + price
            + flow_loglik(obs, p))


def jump_price_loglik(move: float, sd: float, p: MarketParams) -> np.ndarray:
    """Price term [outcome, insider] when the insider moves the price in jumps.

    Inactive: a quiet move (public drift plus noise). Active: the same quiet
    move with probability 1 - insider_jump_prob, otherwise a jump toward the
    outcome ~ N(insider_jump_mean, insider_jump_sd). Densities are normalised,
    since the active column mixes two of them."""
    mean = p.public_drift * SIGN                                         # [2, 1]
    if np.isfinite(p.price_tail_dof):
        quiet = student_t_logpdf_full(move, mean, sd, p.price_tail_dof)
    else:
        quiet = normal_logpdf_full(move, mean, sd)
    jump = normal_logpdf_full(move, p.insider_jump_mean * SIGN, p.insider_jump_sd)
    active = np.logaddexp(np.log1p(-p.insider_jump_prob) + quiet,
                          np.log(p.insider_jump_prob) + jump)
    return np.hstack([quiet, active])


class BeliefFilter:
    """Tracks b[outcome, insider].

    `model_insiders=False` gives the insider-blind ablation: it assumes no
    insider ever appears, so all price moves are read as news or noise.
    `flow_loglik` is where a learned wallet-feature model plugs in.
    """

    def __init__(self, params: MarketParams, model_insiders: bool = True,
                 flow_loglik: FlowLogLikelihood = simulator_flow_loglik):
        self.params = params
        self.onset_rate = params.onset_rate if model_insiders else 0.0
        self.flow_loglik = flow_loglik

    def reset(self, obs: Observation) -> np.ndarray:
        self.belief = np.array([[1.0 - obs.price, 0.0],
                                [obs.price, 0.0]])
        self.log_odds = float(logit(obs.price))
        return self.belief

    def update(self, obs: Observation) -> np.ndarray:
        predicted = self.belief.copy()
        switched_on = predicted[:, 0] * self.onset_rate
        predicted[:, 0] -= switched_on
        predicted[:, 1] += switched_on

        loglik = observation_loglik(obs, self.log_odds, self.params, self.flow_loglik)
        posterior = predicted * np.exp(loglik - loglik.max())
        self.belief = posterior / posterior.sum()
        self.log_odds = float(logit(obs.price))
        return self.belief

    @property
    def prob_yes(self) -> float:
        return float(self.belief[1].sum())

    @property
    def prob_insider(self) -> float:
        return float(self.belief[:, 1].sum())
