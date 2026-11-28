"""Replay real Polymarket trades through the agent, one hour per step.

    python -m polymarket.replay        # fits market/flow_clock.json and market/price_noise.json
                                       # (noise model and insider jumps, all markets: for step 6)
    python -m experiments.replay       # runs the policies (results/replay/)

A `ReplayMarket` is built from a trades table in the YES perspective (columns
time, block_number, taker, taker_side, yes_price, contracts) plus a function
that returns point-in-time wallet features for a table of orders. The Hugging
Face loader below is one source; a loader for newer markets only has to
produce the same two things.

What the agent sees each hour (a `ReplayObservation`):

- price: the hour's volume-weighted average YES price (VWAP), carried forward
  through hours without fills, clipped to [0.01, 0.99]. The last fill bounces
  between the bid and the ask (hourly moves are negatively autocorrelated, as
  low as -0.37); averaging over the hour's fills removes most of that. The
  reveal is still found from last fills, as in calibration.
- price noise: the filters read the hour's price move with a model fitted to
  real prices (`PriceNoise`, market/price_noise.json), not the simulator's
  Gaussian. Real hourly moves are heavy-tailed (4-sd moves in 1-2% of hours,
  100-300x the Gaussian rate) and prices move in ticks, which near 0 or 1 are
  huge in log-odds (one cent at p = 0.02 is 7 model sds). Under the insider
  hypothesis a log-odds move counts 16x as evidence about the outcome, so in
  the first version every tick at a longshot price flipped which side the
  agent thought the insider was on, and it bought after up-ticks and sold
  after down-ticks. The fitted model is Student-t with scale^2 = s^2 +
  kappa (h(p) + h(p')), h(p) = 1/(p(1-p))^2, fitted by maximum likelihood on
  traded hours without an insider (`fit_price_noise`), the held-out market
  left out. Hours without fills carry the price forward (a zero move); they
  are left out of the fit, which would otherwise fit a spike at zero.
- insider drift: why the simulator's steady drift is not used here. Estimated
  under the same noise model (the Student-t location of the hourly moves in
  each insider window) rather than as a plain mean, it is about zero. Insiders on Polymarket move the price in a few jumps;
  the typical hour in an insider window barely moves (median Student-t
  location over incidents +0.001 log-odds, half of them negative), while the
  plain mean (0.025) is set by the jumps. Paired with heavy-tailed noise, the
  plain mean made two or three small upticks read as an insider. With the
  robust drift the price carries little steady insider signal and detection
  rests on the order flow alone, which on real data cannot tell an insider
  from a busy market (controls flagged up to 64%).
- insider jumps (`InsiderJumps`): so the insider is modelled the way the data
  shows it, as occasional jumps toward the outcome. While active, each hour's
  move is a quiet move with probability 1 - prob and otherwise a jump
  ~ N(mean, sd) toward the outcome, fitted by maximum likelihood on the other
  incidents' windows with the noise model fixed. A large move in one direction
  is then evidence for an insider on that side only as far as noise rarely
  makes such moves; symmetric noise jumps are already in the Student-t tails.
- trades: large orders in the hour, defined exactly as in calibration: taker
  orders (fills sharing taker, block and side) of at least LARGE_CONTRACTS
  real contracts. Sizes stay in real contracts, the unit the wallet profiles
  were fitted in. One wallet's same-side large orders within an hour are
  merged into one trade (contracts summed, features from its first order), so
  a wallet that splits a bet into 30 orders counts once, not 30 times.
  Maker orders are not observed: in calibration the insider rate counted
  flagged wallets in either role, so insiders who mostly posted limit orders
  look quieter here than in the model.
- news: none. Real markets have no separate news series, so the agent's
  `news_mean` and `news_weight` are 0, which makes the news term identical
  for both outcomes. Its variance is folded into `noise_sd`, which keeps the
  price efficient in the agent's model (drift = half the variance).
- uninformed_rate: the expected number of uninformed large orders this hour,
  from a clock fitted on other markets times this market's own activity level
  (below).
- retail_fresh: the share of this market's recent large orders from fresh
  wallets, which replaces the retail profile's `fresh_prob`. Popular markets
  draw new users (43% of large orders in the week before the Mamdani market
  settled came from fresh wallets, against 10% across markets), and with a
  fixed retail rate every one of them reads as insider evidence. Computed like
  the activity level: the TRAILING_HOURS hours before t, shrunk toward the
  fitted retail value with PRIOR_ORDERS pseudo-orders.
- The flow likelihood is conditioned on the number of large orders
  (`composition_loglik`): real activity is far burstier than Poisson, so the
  count is dropped and only the side and wallet mix is scored.

Tempering. Even so, the flow evidence on real markets is much stronger than
the model can justify: in the Mamdani market, with no known insider, a steady
trickle of insider-looking wallets (each up to e^10 times likelier under the
insider profile, which rests on 19 wallets) kept P(insider) above 0.5 for 90%
of the final week. Each order's wallet-feature log-likelihood ratio against
retail is clipped to +-LLR_CAP and the hour's flow log-likelihood is
multiplied by FLOW_WEIGHT (a power likelihood). Both are chosen on the three
control markets only, never the incidents: `experiments.replay` takes the
least tempering under which no control is flagged in more than 5% of its last
168 hours.

Uninformed activity. Large orders surge near resolution whether or not anyone
is informed, so a constant rate would read the surge as an insider. The rate
for hour t is

    rate_t = g(hours to close at t) * (N + PRIOR_HOURS * r0) / (G + PRIOR_HOURS)

where g is the `FlowClock` multiplier, N is the number of large orders in the
TRAILING_HOURS hours before t, G is the sum of g over those hours, and r0 is
the calibrated uninformed rate (a prior worth PRIOR_HOURS hours). Only the past
enters, so this is known at t. Retail and copy-bot rates split it in the
calibrated proportion; insider and follower rates are the calibrated ones.

Execution. The historical price was not moved by us. By default the agent
posts limit orders (as in the simulator): an order rests at the hour's price
and fills if a real large taker order on the other side arrives in the next
hour and reaches our quote (probability maker_fill_share each), so fills
come from the actual flow, informed or not. Positions are held to the reveal
and settle at the outcome. The filters are given impact = 0.

Leakage rules:

1. Clock. The agent's clock counts down to the scheduled close
   (`polymarket.selection.SCHEDULED_CLOSE`: the question's deadline or a
   published schedule), never the reveal. t = horizon - hours left, clipped to
   [0, horizon - 1]: more than `horizon` hours out the agent acts as if
   `horizon` remain.
2. Window. The episode covers the `window` hours before the reveal (or the
   whole market if younger), for several window lengths reported side by
   side. The window's placement uses the reveal time, but the agent's inputs
   (observations and clock) do not depend on it, and control markets use the
   same rule.
3. Settlement. The episode ends at the reveal: the earlier of the documented
   announcement and the first hour the price reaches 0.95 on the winning side
   after the onset (as in calibration; for control markets, the first such
   hour). The last observation is the hour before the reveal hour, whose
   move is the news itself. The outcome is used only to settle.
4. Held-out labels. `experiments.replay` refits the wallet profiles without
   the replayed market, takes insider_drift, insider_rate and
   copy_follow_rate as medians over the other incidents, and fits the clock
   without the replayed market.
5. Fixed threshold. Detection uses P(insider active) > 0.5, as in simulation.
6. Tempering is chosen on the control markets only (LLR_CAP, FLOW_WEIGHT)
   and frozen here; a held-out test must use the frozen values.

What still saw the replayed market: the base MarketParams (noise, drift and
uninformed size and rate) were fitted on quiet pre-onset hours of every
market, incidents included (no labels, but the same trades); and the design
of this module (count-conditioned likelihood, fresh-share recalibration,
tempering) was settled while looking at these eleven markets. Only a market
not used here (step 6) is a clean test.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from market import flow as flowmod
from market.flow import LargeTrade
from market.sim import MarketParams, Observation
from polymarket.calibrate import LARGE_CONTRACTS, REVEAL_PRICE, taker_orders

TRAILING_HOURS = 168
PRIOR_HOURS = 24
PRIOR_ORDERS = 50
# Tempering of the flow evidence (see "Tempering" above), selected on the
# control markets by `experiments.replay` and frozen here for later tests.
LLR_CAP_FROZEN = 1.0       # cap on each order's wallet-feature log-likelihood ratio
FLOW_WEIGHT_FROZEN = 0.5   # weight on the hour's flow log-likelihood
LLR_CAP = LLR_CAP_FROZEN
FLOW_WEIGHT = FLOW_WEIGHT_FROZEN
PRICE_CLIP = (0.01, 0.99)
# Hours to close; the first bin is "past the scheduled close".
CLOCK_EDGES = (-math.inf, 0.0, 6.0, 24.0, 72.0, 168.0, 720.0, math.inf)
REFERENCE_BIN = 4          # [72, 168) hours out has multiplier 1
MIN_MARKETS = 2            # markets a clock bin needs before it is trusted
CLOCK_PATH = Path(__file__).resolve().parent.parent / "market" / "flow_clock.json"
PRICE_NOISE_PATH = Path(__file__).resolve().parent.parent / "market" / "price_noise.json"
FEATURE_COLUMNS = ["fresh", "age_days", "category_share", "longshot_bets", "longshot_win_rate"]

FeatureFn = Callable[[pd.DataFrame], pd.DataFrame]


@dataclass(frozen=True)
class ReplayObservation(Observation):
    hour: pd.Timestamp | None = None
    uninformed_rate: float = math.nan
    retail_fresh: float = math.nan


@dataclass
class ReplayMarket:
    id: str
    role: str
    question: str
    outcome: int
    scheduled_close: pd.Timestamp
    prices: pd.Series            # hourly last YES price, every hour, carried forward
    orders: pd.DataFrame         # merged large orders with point-in-time features
    reveal: pd.Timestamp         # evaluation only: end of the episode
    onset: pd.Timestamp | None = None                       # evaluation only
    insider_wallets: frozenset = field(default_factory=frozenset)   # evaluation only
    quotes: pd.Series | None = None   # hourly VWAP on the same index: what the agent sees

    @property
    def agent_prices(self) -> pd.Series:
        return self.prices if self.quotes is None else self.quotes

    @property
    def counts(self) -> pd.Series:
        """Merged large orders per hour, every hour of the market."""
        hours = self.orders["time"].dt.floor("1h")
        return hours.value_counts().reindex(self.prices.index, fill_value=0).sort_index()

    def hours_to_close(self, index: pd.DatetimeIndex | None = None) -> np.ndarray:
        """Hours from the end of each hour to the scheduled close."""
        index = self.prices.index if index is None else index
        return ((self.scheduled_close - (index + pd.Timedelta(hours=1)))
                / pd.Timedelta(hours=1)).to_numpy(dtype=float)


# ---------------------------------------------------------------- building a market

def hourly_prices(trades: pd.DataFrame) -> pd.Series:
    last = trades.sort_values("time", kind="stable").groupby(
        trades["time"].dt.floor("1h"))["yes_price"].last()
    index = pd.date_range(last.index.min(), last.index.max(), freq="1h")
    return last.reindex(index).ffill().clip(*PRICE_CLIP).rename("price")


def hourly_vwap(trades: pd.DataFrame, index: pd.DatetimeIndex) -> pd.Series:
    """Volume-weighted YES price per hour on `index`, carried forward."""
    hour = trades["time"].dt.floor("1h")
    value = (trades["yes_price"] * trades["contracts"]).groupby(hour).sum()
    volume = trades["contracts"].groupby(hour).sum()
    vwap = (value / volume.where(volume > 0)).reindex(index).ffill()
    return vwap.fillna(hourly_prices(trades).reindex(index)).clip(*PRICE_CLIP).rename("quote")


def merge_repeat_orders(orders: pd.DataFrame) -> pd.DataFrame:
    """One wallet's same-side orders within an hour become one order: contracts
    summed, time and features from the first."""
    orders = orders.sort_values("time", kind="stable").assign(
        _hour=lambda d: d["time"].dt.floor("1h"))
    keys = ["wallet", "side", "_hour"]
    total = orders.groupby(keys, sort=False)["contracts"].sum().rename("_total")
    # The first row per key (not groupby.first, which skips NaN column by column).
    first = orders.drop_duplicates(keys, keep="first").join(total, on=keys)
    first["contracts"] = first.pop("_total")
    return first.drop(columns="_hour").sort_values("time", kind="stable").reset_index(drop=True)


def large_orders(trades: pd.DataFrame, market_id: str, features: FeatureFn) -> pd.DataFrame:
    """Large taker orders with point-in-time wallet features, repeat orders merged."""
    orders = taker_orders(trades)
    orders = orders[orders["contracts"] >= LARGE_CONTRACTS].assign(market_id=market_id)
    orders = orders.reset_index(drop=True)
    x = features(orders[["wallet", "market_id", "time", "contracts"]])
    orders = pd.concat([orders[["wallet", "market_id", "time", "side", "contracts"]],
                        x[FEATURE_COLUMNS].reset_index(drop=True)], axis=1)
    return merge_repeat_orders(orders)


def to_large_trades(rows: pd.DataFrame) -> tuple[LargeTrade, ...]:
    out = []
    for r in rows.itertuples():
        fresh = bool(r.fresh)
        bets = 0 if fresh or not np.isfinite(r.longshot_bets) else int(r.longshot_bets)
        out.append(LargeTrade(
            side=int(r.side), contracts=float(r.contracts), fresh=fresh,
            age_days=math.nan if fresh else float(r.age_days),
            category_share=math.nan if fresh else float(r.category_share),
            longshot_bets=bets,
            longshot_win_rate=float(r.longshot_win_rate) if bets > 0 else math.nan))
    return tuple(out)


def price_reveal(prices: pd.Series, outcome: int, after: pd.Timestamp | None = None
                 ) -> pd.Timestamp | None:
    """First hour (after `after`) the price reaches REVEAL_PRICE on the winning side."""
    p = prices if after is None else prices.loc[after:]
    on_side = p if outcome == 1 else 1 - p
    hit = on_side >= REVEAL_PRICE
    return hit.idxmax() if hit.any() else None


def build_market(market_id: str, role: str, question: str, outcome: int,
                 scheduled_close: pd.Timestamp, trades: pd.DataFrame, features: FeatureFn,
                 reveal: pd.Timestamp | None = None, onset: pd.Timestamp | None = None,
                 insider_wallets: frozenset = frozenset()) -> ReplayMarket:
    """Any data source: `trades` in the YES perspective, `features(orders)` point in time.
    Without a `reveal`, the first hour the price reaches 0.95 on the winning side is used."""
    prices = hourly_prices(trades)
    if reveal is None:
        reveal = price_reveal(prices, outcome, onset) or prices.index[-1]
    return ReplayMarket(market_id, role, question, int(outcome), pd.Timestamp(scheduled_close),
                        prices, large_orders(trades, market_id, features), reveal, onset,
                        frozenset(insider_wallets), hourly_vwap(trades, prices.index))


# ---------------------------------------------------------------- price noise

@dataclass(frozen=True)
class PriceNoise:
    """How hourly moves of real prices are distributed, for the filters.

    A move between prices p' and p is Student-t with `dof` degrees of freedom
    and scale^2 = s^2 + kappa (h(p) + h(p')), h(p) = 1/(p(1-p))^2. `s` sets
    the scale at mid prices; kappa covers tick and bid-ask noise, which is
    fixed in price and so grows in log-odds near 0 and 1.
    """

    s: float
    kappa: float
    dof: float

    def apply(self, params: MarketParams) -> MarketParams:
        """`params` with this noise model for the filters (the planner ignores it)."""
        return replace(params, obs_noise_sd=self.s, tick_noise=self.kappa,
                       price_tail_dof=self.dof)

    def save(self, path: Path = None, **extra) -> None:
        path = PRICE_NOISE_PATH if path is None else path
        body = {"s": self.s, "kappa": self.kappa, "dof": self.dof, **extra}
        path.write_text(json.dumps(body, indent=2, default=float) + "\n")

    @classmethod
    def load(cls, path: Path = None) -> "PriceNoise":
        body = json.loads((PRICE_NOISE_PATH if path is None else path).read_text())
        return cls(body["s"], body["kappa"], body["dof"])


def price_noise_sample(market: ReplayMarket) -> pd.DataFrame:
    """Hourly moves of the agent's price without an insider (before the onset if
    there is one, otherwise before the reveal), away from the clip bounds.
    Zero moves are dropped: almost all are hours without fills."""
    stop = market.onset if market.onset is not None else market.reveal
    q = market.agent_prices
    x = np.log(q) - np.log1p(-q)
    h = (q * (1 - q)) ** -2
    inside = (q > PRICE_CLIP[0]) & (q < PRICE_CLIP[1])
    frame = pd.DataFrame({"dx": x.diff(), "h": h + h.shift()})
    keep = (frame.index < stop) & inside & inside.shift(fill_value=False) & (frame["dx"] != 0)
    return frame[keep].dropna()


def _t_nll(dx: np.ndarray, scale: np.ndarray, dof: float) -> float:
    from math import lgamma
    z2 = (dx / scale) ** 2
    const = lgamma((dof + 1) / 2) - lgamma(dof / 2) - 0.5 * np.log(dof * np.pi)
    return float(-(const - np.log(scale) - 0.5 * (dof + 1) * np.log1p(z2 / dof)).sum())


def fit_price_noise(samples: list[pd.DataFrame]) -> PriceNoise:
    """Maximum likelihood over (s, kappa, dof): a grid, then coordinate refinement.
    No scipy needed."""
    data = pd.concat(samples)
    dx, h = data["dx"].to_numpy(), data["h"].to_numpy()

    def nll(theta):
        log_s, log_kappa, log_dof = theta
        scale = np.sqrt(np.exp(2 * log_s) + np.exp(log_kappa) * h)
        return _t_nll(dx, scale, float(np.clip(np.exp(log_dof), 0.5, 200.0)))

    grid = [(ls, lk, ld) for ls in np.log([0.01, 0.02, 0.04, 0.08])
            for lk in np.log([1e-7, 1e-6, 1e-5, 1e-4]) for ld in np.log([1.0, 2.0, 4.0, 10.0])]
    best = np.array(min(grid, key=nll))
    step = np.array([0.5, 1.0, 0.5])
    value = nll(best)
    while step.max() > 1e-3:
        improved = False
        for i in range(3):
            for sign in (1, -1):
                trial = best.copy()
                trial[i] += sign * step[i]
                v = nll(trial)
                if v < value:
                    best, value, improved = trial, v, True
        if not improved:
            step /= 2
    return PriceNoise(float(np.exp(best[0])), float(np.exp(best[1])),
                      float(np.clip(np.exp(best[2]), 0.5, 200.0)))


def fit_price_noise_from(markets: list[ReplayMarket], exclude: str | None = None) -> PriceNoise:
    return fit_price_noise([price_noise_sample(m) for m in markets if m.id != exclude])


@dataclass(frozen=True)
class InsiderJumps:
    """While an insider is active, each hour's move is, with probability `prob`,
    a jump toward the outcome ~ N(mean, sd); otherwise a quiet move."""

    prob: float
    mean: float
    sd: float

    def apply(self, params: MarketParams) -> MarketParams:
        """Filters use the jumps; the planner (which models a steady drift) gets
        the jumps' expected move per hour as its insider_drift."""
        return replace(params, insider_jump_prob=self.prob, insider_jump_mean=self.mean,
                       insider_jump_sd=self.sd, insider_drift=self.prob * self.mean)


def window_moves(market: ReplayMarket, noise: PriceNoise) -> pd.DataFrame:
    """Hourly log-odds moves toward the outcome in the insider window, with the
    noise scale of each."""
    q = market.agent_prices
    x = np.log(q) - np.log1p(-q)
    h = (q * (1 - q)) ** -2
    f = pd.DataFrame({"dx": x.diff(), "h": h + h.shift()})
    w = f[(f.index > market.onset) & (f.index < market.reveal)].dropna()
    return pd.DataFrame({"dx": (1 if market.outcome == 1 else -1) * w["dx"].to_numpy(),
                         "scale": np.sqrt(noise.s ** 2 + noise.kappa * w["h"].to_numpy())})


def fit_insider_jumps(moves: pd.DataFrame, noise: PriceNoise, public_drift: float) -> InsiderJumps:
    """Maximum likelihood of the quiet/jump mixture on insider-window moves,
    with the noise model held fixed. Jumps are constrained to be larger than
    the noise scale at mid prices, so the jump part cannot just fit noise."""
    from math import lgamma, log, pi
    dx, scale, dof = moves["dx"].to_numpy(), moves["scale"].to_numpy(), noise.dof
    const = lgamma((dof + 1) / 2) - lgamma(dof / 2) - 0.5 * log(dof * pi)
    quiet = (const - np.log(scale)
             - 0.5 * (dof + 1) * np.log1p(((dx - public_drift) / scale) ** 2 / dof))
    floor = 3 * noise.s

    def nll(theta):
        logit_p, log_excess, log_sd = theta
        prob = 1 / (1 + np.exp(-logit_p))
        mean, sd = floor + np.exp(log_excess), np.exp(log_sd)
        jump = -0.5 * ((dx - mean) / sd) ** 2 - log_sd - 0.5 * np.log(2 * np.pi)
        return -float(np.logaddexp(np.log1p(-prob) + quiet, np.log(prob) + jump).sum())

    grid = [(lp, le, ls) for lp in (-4.0, -3.0, -2.0, -1.0) for le in np.log([0.01, 0.05, 0.2, 0.5])
            for ls in np.log([0.05, 0.1, 0.3, 0.6])]
    best = np.array(min(grid, key=nll))
    value, step = nll(best), np.array([0.5, 0.5, 0.5])
    while step.max() > 1e-3:
        improved = False
        for i in range(3):
            for sign in (1, -1):
                trial = best.copy()
                trial[i] += sign * step[i]
                v = nll(trial)
                if v < value:
                    best, value, improved = trial, v, True
        if not improved:
            step /= 2
    prob = float(1 / (1 + np.exp(-best[0])))
    return InsiderJumps(prob, float(floor + np.exp(best[1])), float(np.exp(best[2])))


def fit_insider_jumps_from(markets: list[ReplayMarket], noise: PriceNoise, public_drift: float,
                           exclude: str | None = None) -> InsiderJumps:
    moves = pd.concat([window_moves(m, noise) for m in markets
                       if m.onset is not None and m.id != exclude])
    return fit_insider_jumps(moves, noise, public_drift)


# ---------------------------------------------------------------- the activity clock

@dataclass(frozen=True)
class FlowClock:
    """Multiplier on the uninformed rate by hours to the scheduled close."""

    edges: tuple[float, ...] = CLOCK_EDGES
    log_multiplier: tuple[float, ...] = (0.0,) * (len(CLOCK_EDGES) - 1)

    def multiplier(self, hours_to_close) -> np.ndarray:
        h = np.asarray(hours_to_close, dtype=float)
        i = np.clip(np.searchsorted(np.array(self.edges), h, side="right") - 1,
                    0, len(self.log_multiplier) - 1)
        return np.exp(np.array(self.log_multiplier)[i])

    def save(self, path: Path = CLOCK_PATH, **extra) -> None:
        body = {"edges_hours_to_close": [None if math.isinf(e) else e for e in self.edges],
                "log_multiplier": list(self.log_multiplier),
                "multiplier": [math.exp(v) for v in self.log_multiplier], **extra}
        path.write_text(json.dumps(body, indent=2, default=float) + "\n")

    @classmethod
    def load(cls, path: Path = CLOCK_PATH) -> "FlowClock":
        body = json.loads(path.read_text())
        edges = [(-math.inf if i == 0 else math.inf) if e is None else e
                 for i, e in enumerate(body["edges_hours_to_close"])]
        return cls(tuple(edges), tuple(body["log_multiplier"]))


def fit_flow_clock(samples: list[pd.DataFrame], edges=CLOCK_EDGES, iterations: int = 200
                   ) -> FlowClock:
    """Poisson fit of counts ~ activity[market] * g[bin(hours to close)].

    `samples`: one frame per market with columns hours_to_close and n (large
    orders that hour), already restricted to hours without an insider. The
    market effects absorb how busy each market is, so g is the shape alone,
    normalised to 1 at REFERENCE_BIN. Bins with no data keep their neighbour's
    value.
    """
    n_bins = len(edges) - 1
    counts = np.zeros((len(samples), n_bins))
    hours = np.zeros((len(samples), n_bins))
    for m, s in enumerate(samples):
        b = np.clip(np.searchsorted(np.array(edges), s["hours_to_close"].to_numpy(), "right") - 1,
                    0, n_bins - 1)
        np.add.at(counts[m], b, s["n"].to_numpy())
        np.add.at(hours[m], b, 1.0)
    g = np.ones(n_bins)
    empty = hours.sum(0) == 0
    for _ in range(iterations):
        a = counts.sum(1) / np.maximum((hours * g).sum(1), 1e-12)
        exposure = (hours * a[:, None]).sum(0)
        g = np.where(empty, 0.0, counts.sum(0) / np.maximum(exposure, 1e-12))
    # A bin seen in fewer than MIN_MARKETS markets (the last hours before close
    # come almost only from the Super Bowl's pre-game rush) borrows the value of
    # the next bin further from the close, the smaller and safer surge.
    supported = (hours > 0).sum(0) >= MIN_MARKETS
    for i in reversed(range(n_bins)):
        if not supported[i]:
            further = [k for k in range(i + 1, n_bins) if supported[k]]
            nearer = [k for k in range(i) if supported[k]]
            g[i] = g[further[0]] if further else g[nearer[-1]]
    g = np.maximum(g, 1e-3)
    g = g / g[REFERENCE_BIN]
    return FlowClock(tuple(edges), tuple(float(v) for v in np.log(g)))


def clock_sample(market: ReplayMarket) -> pd.DataFrame:
    """Hours usable for fitting the clock: before the onset if there is an
    insider, otherwise before the reveal."""
    stop = market.onset if market.onset is not None else market.reveal
    counts = market.counts
    keep = counts.index < stop
    return pd.DataFrame({"hours_to_close": market.hours_to_close()[keep],
                         "n": counts.to_numpy()[keep]})


def uninformed_rates(market: ReplayMarket, clock: FlowClock, prior_rate: float) -> pd.Series:
    """Expected uninformed large orders in each hour, from past hours only."""
    g = clock.multiplier(market.hours_to_close())
    n = market.counts.to_numpy(dtype=float)
    # Sums over [t - TRAILING_HOURS, t - 1]: exclusive of hour t itself.
    cn = np.concatenate([[0.0], np.cumsum(n)])
    cg = np.concatenate([[0.0], np.cumsum(g)])
    t = np.arange(len(n))
    lo = np.maximum(t - TRAILING_HOURS, 0)
    trailing_n, trailing_g = cn[t] - cn[lo], cg[t] - cg[lo]
    level = (trailing_n + PRIOR_HOURS * prior_rate) / (trailing_g + PRIOR_HOURS)
    return pd.Series(g * level, index=market.prices.index, name="uninformed_rate")


def trailing_fresh_share(market: ReplayMarket, prior_prob: float) -> pd.Series:
    """Share of large orders from fresh wallets over the past TRAILING_HOURS hours
    (excluding the current hour), shrunk toward `prior_prob`."""
    hours = market.orders["time"].dt.floor("1h")
    fresh = market.orders["fresh"].astype(float).groupby(hours).sum()
    fresh = fresh.reindex(market.prices.index, fill_value=0.0).to_numpy()
    n = market.counts.to_numpy(dtype=float)
    cf = np.concatenate([[0.0], np.cumsum(fresh)])
    cn = np.concatenate([[0.0], np.cumsum(n)])
    t = np.arange(len(n))
    lo = np.maximum(t - TRAILING_HOURS, 0)
    share = (cf[t] - cf[lo] + PRIOR_ORDERS * prior_prob) / (cn[t] - cn[lo] + PRIOR_ORDERS)
    return pd.Series(np.clip(share, 0.01, 0.99), index=market.prices.index, name="retail_fresh")


def market_context(market: ReplayMarket, clock: FlowClock, params: MarketParams) -> pd.DataFrame:
    """Per hour, from past hours only: the uninformed rate and the retail fresh share."""
    f = params.flow
    return pd.concat([
        uninformed_rates(market, clock, f.retail_rate + f.copy_base_rate),
        trailing_fresh_share(market, f.profiles[flowmod.TraderType.RETAIL].fresh_prob),
    ], axis=1)


def clock_flow_loglik(obs: Observation, params: MarketParams) -> np.ndarray:
    """`flow_loglik` for the filters on real data.

    The step's uninformed rate replaces the constant one (split between retail
    and copy-bots in the calibrated share), and the likelihood is conditioned
    on the number of large orders: it scores which streams the orders came
    from (side and wallet features), not how many there were. Real activity
    is far burstier than Poisson (an hour with 30 large orders against an
    expected 5 is common in busy markets), and under the Poisson count term
    every such burst reads as an insider. Bursts of uninformed flow are
    symmetric, so the composition still carries the insider's signal.
    """
    rate = getattr(obs, "uninformed_rate", math.nan)
    fresh = getattr(obs, "retail_fresh", math.nan)
    f = params.flow
    if np.isfinite(rate):
        share = f.copy_base_rate / max(f.retail_rate + f.copy_base_rate, 1e-12)
        f = replace(f, retail_rate=rate * (1 - share), copy_base_rate=rate * share)
    if np.isfinite(fresh):
        profiles = list(f.profiles)
        retail = flowmod.TraderType.RETAIL
        profiles[retail] = replace(profiles[retail], fresh_prob=float(fresh))
        f = replace(f, profiles=tuple(profiles))
    return FLOW_WEIGHT * composition_loglik(obs.trades, f)


def composition_loglik(trades: tuple[LargeTrade, ...], flow: flowmod.FlowParams,
                       cap: float | None = None) -> np.ndarray:
    """log P(trades | their number, outcome, insider), indexed [outcome, insider].

    Given N orders from independent Poisson streams, each order comes from
    stream (type, side) with probability rate / total rate, independently.
    `cap` clips each order's wallet-feature log-likelihood ratio against
    retail (default LLR_CAP).
    """
    if not trades:
        return np.zeros((2, 2))
    cap = LLR_CAP if cap is None else cap
    rates = np.array([[flowmod.flow_rates(y, bool(i), flow) for i in (0, 1)] for y in (0, 1)])
    total = rates.sum(axis=(2, 3))                                                  # [y, i]
    wallet = np.stack([flowmod.wallet_loglik(trades, prof) for prof in flow.profiles])
    # Relative to retail (a common term that cancels across hypotheses), clipped.
    wallet = np.clip(wallet - wallet[flowmod.TraderType.RETAIL], -cap, cap)
    sides = np.array([flowmod.side_index(t.side) for t in trades])
    with np.errstate(divide="ignore"):
        log_rates = np.log(rates[..., sides])                                       # [y, i, k, j]
    per_trade = np.logaddexp.reduce(log_rates + wallet, axis=2)                     # [y, i, j]
    return per_trade.sum(axis=-1) - len(trades) * np.log(total)


# ---------------------------------------------------------------- episodes

def frozen_params() -> MarketParams:
    """The frozen model for held-out markets, from committed files only:
    market/calibrated.json and market/wallet_profiles.json (calibrated_params),
    market/price_noise.json (noise model and insider jumps, fitted on all
    development markets). The clock is FlowClock.load(); the flow tempering is
    LLR_CAP_FROZEN and FLOW_WEIGHT_FROZEN."""
    from market.calibration import calibrated_params
    body = json.loads(PRICE_NOISE_PATH.read_text())
    jumps = InsiderJumps(**body["insider_jumps"])
    return jumps.apply(PriceNoise.load().apply(calibrated_params()))


def agent_params(params: MarketParams) -> MarketParams:
    """The agent's model on real data: no news channel, its variance folded into noise."""
    noise_sd = math.hypot(params.news_weight * params.news_sd, params.noise_sd)
    return replace(params, news_mean=0.0, news_weight=0.0, noise_sd=noise_sd)


def filter_params(params: MarketParams) -> MarketParams:
    """For the filters: our counterfactual trades did not move the historical price."""
    return replace(agent_params(params), impact=0.0)


def agent_clock(market: ReplayMarket, index: pd.DatetimeIndex, horizon: int) -> np.ndarray:
    left = market.hours_to_close(index)
    return np.clip(horizon - np.ceil(left), 0, horizon - 1).astype(int)


def episode(market: ReplayMarket, window: int, context: pd.DataFrame | pd.Series,
            params: MarketParams) -> list[ReplayObservation]:
    """Observations from `window` hours before the reveal to the hour before it.

    `context` is `market_context(...)` (or just the uninformed rates). Our own
    trades (`executed`) and cash are filled in by the runner."""
    if isinstance(context, pd.Series):
        context = context.rename("uninformed_rate").to_frame()
    if "retail_fresh" not in context:
        context = context.assign(retail_fresh=math.nan)
    horizon = params.horizon
    end = market.reveal - pd.Timedelta(hours=1)
    start = max(market.reveal - pd.Timedelta(hours=window), market.prices.index[0])
    index = market.prices.loc[start:end].index
    if len(index) < 2:
        return []
    clock = agent_clock(market, index, horizon)
    by_hour = market.orders.groupby(market.orders["time"].dt.floor("1h"))
    groups = {h: g for h, g in by_hour}
    out = []
    for k, hour in enumerate(index):
        rows = groups.get(hour)
        trades = () if (rows is None or k == 0) else to_large_trades(rows)
        rate = float(context.at[hour, "uninformed_rate"])
        fresh = float(context.at[hour, "retail_fresh"])
        flow_ll = clock_flow_loglik(
            ReplayObservation(t=0, price=0.5, news=0.0, score=0.0, executed=0, done=False,
                              trades=trades, uninformed_rate=rate, retail_fresh=fresh), params)
        out.append(ReplayObservation(
            t=int(clock[k]), price=float(market.agent_prices.loc[hour]), news=0.0,
            score=flowmod.insider_score(flow_ll), executed=0, done=k == len(index) - 1,
            trades=trades, hour=hour, uninformed_rate=rate, retail_fresh=fresh))
    return out


# ---------------------------------------------------------------- Hugging Face source

def load_local_markets(out_dir: Path | None = None) -> list[ReplayMarket]:
    """The downloaded calibration and incident markets."""
    from polymarket.calibrate import prepare
    from polymarket.data import OUT_DIR, load_trades
    from polymarket.flagged import load_flagged
    from polymarket.observation import point_in_time_features, wallet_history
    from polymarket.selection import MARKETS, SCHEDULED_CLOSE

    out_dir = OUT_DIR if out_dir is None else out_dir
    flagged = load_flagged()
    documented = {m["id"]: m.get("reveal_utc") for m in MARKETS}
    metas = [m for m in json.loads((out_dir / "markets.json").read_text())
             if m["outcome"] in (0, 1)]
    trades = {m["id"]: load_trades(m["id"], out_dir) for m in metas}

    wallets = set()
    for t in trades.values():
        o = taker_orders(t)
        wallets |= set(o.loc[o["contracts"] >= LARGE_CONTRACTS, "wallet"])
    history, categories = wallet_history(wallets)

    def features(orders):
        return point_in_time_features(orders, history, categories)

    markets = []
    for meta in metas:
        mid = meta["id"]
        close = (SCHEDULED_CLOSE[mid][0] if mid in SCHEDULED_CLOSE else meta["end_date"])
        onset = reveal = None
        insiders = frozenset()
        if meta["role"] == "incident":
            m = prepare(meta, flagged, documented.get(mid), out_dir)
            onset, reveal = m.onset, m.reveal
            insiders = frozenset(flagged.loc[flagged["market_ids"].map(
                lambda ids: mid in ids) & (flagged["label"] != "weak"), "address"])
        markets.append(build_market(
            mid, meta["role"], meta["question"], int(meta["outcome"]),
            pd.Timestamp(close).tz_convert("UTC"), trades[mid], features,
            reveal=reveal, onset=onset, insider_wallets=insiders))
    return markets


def fit_clock_from(markets: list[ReplayMarket], exclude: str | None = None) -> FlowClock:
    return fit_flow_clock([clock_sample(m) for m in markets if m.id != exclude])


def main() -> None:
    markets = load_local_markets()
    clock = fit_clock_from(markets)
    clock.save(markets=[m.id for m in markets],
               note="multiplier on the uninformed large-order rate by hours to the "
                    "scheduled close; 1 at 72-168 h; fitted on hours without an insider "
                    "(see polymarket/replay.py)")
    for lo, hi, g in zip(clock.edges[:-1], clock.edges[1:], clock.multiplier(
            [(-1.0 if math.isinf(lo) else lo + 0.5) for lo in clock.edges[:-1]])):
        print(f"  hours to close [{lo}, {hi}): x{g:.2f}")
    print(f"wrote {CLOCK_PATH}")
    from dataclasses import asdict
    from market.calibration import calibrated_params
    noise = fit_price_noise_from(markets)
    jumps = fit_insider_jumps_from(markets, noise, agent_params(calibrated_params()).public_drift)
    noise.save(markets=[m.id for m in markets], insider_jumps=asdict(jumps),
               note="hourly moves of the VWAP in log-odds on traded hours without an "
                    "insider: Student-t, dof degrees of freedom, scale^2 = s^2 + kappa "
                    "(h(p) + h(p_prev)), h = 1/(p(1-p))^2 (see polymarket/replay.py)")
    for p in (0.02, 0.1, 0.5):
        scale = math.sqrt(noise.s ** 2 + 2 * noise.kappa / (p * (1 - p)) ** 2)
        print(f"  price {p}: scale of an hourly move {scale:.3f} log-odds")
    print(f"  s={noise.s:.4f} kappa={noise.kappa:.2e} dof={noise.dof:.2f}; wrote {PRICE_NOISE_PATH}")
    print(f"  insider jumps: prob {jumps.prob:.2f}, mean {jumps.mean:.3f}, sd {jumps.sd:.3f}")


if __name__ == "__main__":
    main()
