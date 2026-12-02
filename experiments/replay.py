"""Replay the flagged incidents and three control markets through the agent.

    python -m experiments.replay          # writes results/replay/

For each market, everything learned from its own labels is refit without it
(wallet profiles, insider drift and rates, the activity clock); see the
leakage rules in `polymarket.replay`. Each market is replayed over the last
24, 72 and 168 hours before the reveal. With eight incidents these are case
studies, not statistics.
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd

from agent.belief import BeliefFilter
from agent.particle import ParticleFilter
from agent.policies import BuyAndHold, QMDPPolicy
from agent.qmdp import QMDPSolver
from experiments.evaluate import Episode, Trade, adverse_selection_loss
from market.calibration import calibrated_params, load_report
from market.flow import TraderType, WalletProfile
from market.sim import (Action, MarketParams, Order, executed_quantity, execution_price,
                        maker_fills, logit,
                        trade_cash)
from polymarket import replay as rp

WINDOWS = (24, 72, 168)
PRIMARY = 168
THRESHOLD = 0.5
PARTICLES = 2000
HOLD_MARGIN = 0.05
POLICIES = ("buy-and-hold", "buy YES (reference)", "QMDP (insider-blind)", "QMDP",
            "QMDP (particle filter)", "QMDP (insider-blind), hold margin", "QMDP, hold margin")
SHORT = {"buy-and-hold": "B&H", "buy YES (reference)": "YES-ref",
         "QMDP (insider-blind)": "blind", "QMDP": "QMDP", "QMDP (particle filter)": "QMDP-PF",
         "QMDP (insider-blind), hold margin": "blind+m", "QMDP, hold margin": "QMDP+m",
         "POMCPOW": "POMCPOW", "QMDP v2 (insider-blind)": "blind-v2", "QMDP v2": "QMDP-v2"}
POMCPOW_ITERATIONS = 0   # set by --pomcpow; 0 leaves POMCPOW out
# v2 (post-hoc, after the step 6 held-out test; not part of frozen-v1). Two fixes:
# - warm-up: the filter reads V2_WARMUP hours before the window (observe only), so
#   short windows do not start from a blank belief;
# - hold margin: trade only when the best action beats holding by V2_MARGIN ($).
#   Far from the close QMDP's values are nearly tied and plain argmax trades on
#   tenths of a cent (dev: median edge 0.0001 when nothing is flagged, 0.003-0.016
#   when an insider is); HOLD_MARGIN = 0.05 is so wide it never trades.
# Both are chosen on the dev markets only (`python -m experiments.v2_select`,
# results/v2_selection/). Off unless V2 is set (--v2), so the frozen columns are unchanged.
V2 = False
V2_WARMUP = 72
V2_MARGIN = 0.001
V2_POLICIES = ("QMDP v2 (insider-blind)", "QMDP v2")
# Tempering of the flow evidence, chosen on the control markets only: the
# first setting (least tempering first) under which no control market is
# flagged in more than CONTROL_MAX_FLAGGED of its hours.
TEMPERING_GRID = [(cap, w) for w in (1.0, 0.5, 0.25, 0.1) for cap in (math.inf, 4.0, 2.0, 1.0)]
CONTROL_MAX_FLAGGED = 0.05


# ---------------------------------------------------------------- held-out model

class HeldOutModel:
    """Model pieces refit without one market."""

    def __init__(self, markets: list[rp.ReplayMarket]):
        from polymarket import observation as ob
        self.markets = markets
        self.base = calibrated_params()
        self.report = load_report()
        self.orders = ob.large_orders()
        self.x = ob.order_features(self.orders)
        self.reveals = ob.reveal_times()
        self._cache: dict[str | None, MarketParams] = {}
        self.jumps: dict[str | None, rp.InsiderJumps] = {}

    def profiles(self, exclude: str | None) -> tuple[WalletProfile, ...]:
        """Wallet profiles fitted without `exclude`'s orders or labels."""
        from polymarket import observation as ob
        keep = (self.orders["market_id"] != exclude).to_numpy()
        orders = self.orders[keep].reset_index(drop=True)
        x = self.x[keep].reset_index(drop=True)
        labels = np.zeros((len(orders), len(TraderType)))
        labels[:, TraderType.INSIDER] = ob.per_wallet(ob.insider_weights(orders, self.reveals),
                                                      orders)
        bots, _ = ob.copybot_wallets(orders)
        is_copy = orders["wallet"].isin(bots).to_numpy() & (labels.sum(axis=1) == 0)
        labels[is_copy, TraderType.COPYBOT] = ob.per_wallet(
            np.where(is_copy, ob.COPY_WEIGHT, 0.0), orders)[is_copy]
        return tuple(ob.fit(x, labels))

    def params(self, exclude: str | None) -> MarketParams:
        """Calibrated params with every incident-derived number, and the price-noise
        model, taken without `exclude`."""
        if exclude not in self._cache:
            est = self.report["estimates"]
            others = [r for r in est["insider"]["incidents"] if r["market_id"] != exclude]
            flow = replace(self.base.flow,
                           insider_rate=float(np.median([r["flagged_per_hour"] for r in others])),
                           copy_follow_rate=max(float(np.median(
                               [r["excess_follow_per_hour"] for r in others])), 0.0),
                           profiles=self.profiles(exclude))
            noise = rp.fit_price_noise_from(self.markets, exclude=exclude)
            public_drift = rp.agent_params(self.base).public_drift
            jumps = rp.fit_insider_jumps_from(self.markets, noise, public_drift, exclude=exclude)
            self.jumps[exclude] = jumps
            self._cache[exclude] = jumps.apply(noise.apply(replace(self.base, flow=flow)))
        return self._cache[exclude]

    def clock(self, exclude: str | None) -> rp.FlowClock:
        return rp.fit_clock_from(self.markets, exclude=exclude)


class FrozenModel:
    """The frozen model for held-out markets (step 6): the committed files,
    nothing refit, the same pieces for every market. Use it in place of
    HeldOutModel, with rp.LLR_CAP, rp.FLOW_WEIGHT = rp.LLR_CAP_FROZEN,
    rp.FLOW_WEIGHT_FROZEN, and do not change it after seeing test data."""

    def __init__(self):
        self._params = rp.frozen_params()
        self._clock = rp.FlowClock.load()

    def params(self, exclude: str | None = None) -> MarketParams:
        return self._params

    def clock(self, exclude: str | None = None) -> rp.FlowClock:
        return self._clock


# ---------------------------------------------------------------- running a policy

@dataclass
class Run:
    policy: str
    reward: float
    trades: list[Trade] = field(default_factory=list)
    beliefs: np.ndarray | None = None


class MarginQMDP(QMDPPolicy):
    """QMDP that trades only when the best action beats holding by `margin` ($).

    Far from the close QMDP's action values are nearly tied (it assumes the
    outcome is revealed next step, so trading now or later looks the same),
    and plain argmax then trades on differences of a tenth of a cent. A
    sensitivity check, not the frozen agent."""

    margin = HOLD_MARGIN

    def act(self) -> Action:
        q = self.solver.q_values(self.obs.t, float(logit(self.obs.price)), self.position)
        v = np.einsum("yi,yia->a", self.filter.belief, q)
        best = int(np.argmax(v))
        return Action(best) if v[best] - v[Action.HOLD] > self.margin else Action.HOLD


class BuyYes(BuyAndHold):
    """Reference only: spend the same budget on YES whatever the price. Every
    incident resolved YES, so this shows how much the incident set rewards
    simply backing YES."""

    name = "buy YES (reference)"

    def reset(self, obs) -> None:
        self.order = Order(int(self.fraction * self.params.budget // obs.price))


def make_policies(params: MarketParams, solvers: dict[bool, QMDPSolver]) -> list:
    """The policies, each with the replay filter. POMCPOW (with --pomcpow) plans
    with the simulator as its generative model under the replay params and reads
    real observations through the replay particle filter."""
    agent_p, filter_p = rp.agent_params(params), rp.filter_params(params)

    def exact(cls, aware, name):
        pol = cls(agent_p, solvers[aware], model_insiders=aware)
        pol.filter = BeliefFilter(filter_p, model_insiders=aware, flow_loglik=rp.clock_flow_loglik)
        pol.name = name
        return pol

    particle = QMDPPolicy(agent_p, solvers[True], particles=PARTICLES)
    particle.filter = ParticleFilter(filter_p, PARTICLES, flow_loglik=rp.clock_flow_loglik)
    return [BuyAndHold(agent_p), BuyYes(agent_p),
            exact(QMDPPolicy, False, "QMDP (insider-blind)"), exact(QMDPPolicy, True, "QMDP"),
            particle,
            exact(MarginQMDP, False, "QMDP (insider-blind), hold margin"),
            exact(MarginQMDP, True, "QMDP, hold margin"),
            *([pomcpow(agent_p, filter_p, solvers[True])] if POMCPOW_ITERATIONS else []),
            *(v2_policies(exact) if V2 else [])]


def v2_policies(exact, warmup: int | None = None, margin: float | None = None) -> list:
    out = []
    for aware, name in zip((False, True), V2_POLICIES):
        pol = exact(MarginQMDP, aware, name)
        pol.margin = V2_MARGIN if margin is None else margin
        pol.warmup_hours = V2_WARMUP if warmup is None else warmup
        out.append(pol)
    return out


def pomcpow(agent_p: MarketParams, filter_p: MarketParams, solver: QMDPSolver):
    from agent.pomcpow import POMCPOWPolicy
    pol = POMCPOWPolicy(agent_p, solver, iterations=POMCPOW_ITERATIONS, particles=PARTICLES)
    pol.filter = ParticleFilter(filter_p, PARTICLES, flow_loglik=rp.clock_flow_loglik)
    return pol


def run_policy(policy, obs: list[rp.ReplayObservation], market: rp.ReplayMarket,
               params: MarketParams, warmup: list[rp.ReplayObservation] = ()) -> Run:
    """Counterfactual execution. With limit orders (the default) our order rests
    at this hour's price and fills if a real large taker order on the other side
    arrives in the next hour and reaches our quote (each with probability
    maker_fill_share; seeded per market). Taker orders fill at the observed
    price plus our impact. The observed prices are not moved by us. Settles at
    the outcome at the reveal. `warmup` (v2): observations before the window that
    the policy reads without trading; beliefs are returned for the window only."""
    p = rp.agent_params(params)
    rng = np.random.default_rng(int(market.id) if market.id.isdigit() else 0)
    if warmup:
        policy.reset(warmup[0])
        for o in list(warmup[1:]) + [obs[0]]:
            policy.update(o)
    else:
        policy.reset(obs[0])
    position, cash, trades = 0, p.budget, []
    for k in range(len(obs) - 1):
        action = policy.act()
        x = float(logit(obs[k].price))
        requested = executed_quantity(position, action, p, cash, x)
        q = maker_fills(requested, obs[k + 1].trades, rng.random(), p)
        if q:
            price = float(execution_price(x, q, p))
            cash += float(trade_cash(q, price, p))
            position += q
            active = market.onset is not None and obs[k].hour >= market.onset
            trades.append(Trade(k, q, price, active))
        policy.update(replace(obs[k + 1], executed=q, cash=cash))
    reward = cash + position * market.outcome - p.budget
    beliefs = getattr(policy, "beliefs", None)
    return Run(policy.name, float(reward), trades,
               None if beliefs is None else np.array(beliefs[len(warmup):]))


def warm_episode(market: rp.ReplayMarket, window: int, warmup: int, context, agent_p
                 ) -> tuple[list, list]:
    """(warm-up observations, window observations) from one long episode, so the
    window's first hour keeps its trades."""
    obs = rp.episode(market, window, context, agent_p)
    if not obs:
        return [], []
    long = rp.episode(market, window + warmup, context, agent_p)
    warm = [o for o in long if o.hour < obs[0].hour]
    return warm, long[len(warm):]


# ---------------------------------------------------------------- metrics

def detection(prob: np.ndarray, hours: pd.DatetimeIndex, market: rp.ReplayMarket) -> dict:
    flagged = prob > THRESHOLD
    out = {"hours": int(len(hours)), "max_prob": float(prob.max()),
           "final_prob": float(prob[-1])}
    if market.onset is None:
        out |= {"flagged_share": float(flagged.mean()), "any_flag": bool(flagged.any())}
        return out
    before = hours < market.onset
    after = ~before
    first = np.flatnonzero(flagged & after)
    out |= {
        "onset_in_window": bool(before.any()),
        "pre_onset_hours": int(before.sum()),
        "pre_onset_flag": bool((flagged & before).any()),
        "pre_onset_flag_share": float(flagged[before].mean()) if before.any() else math.nan,
        "detected": bool(first.size),
        "hours_onset_to_flag": (float((hours[first[0]] - max(market.onset, hours[0]))
                                      / pd.Timedelta(hours=1)) if first.size else math.nan),
        "hours_flag_to_reveal": (float((market.reveal - hours[first[0]]) / pd.Timedelta(hours=1))
                                 if first.size else math.nan),
    }
    return out


def adverse(run: Run, market: rp.ReplayMarket) -> float:
    episode = Episode(outcome=market.outcome, onset=None, trades=run.trades)
    return float(adverse_selection_loss(episode))


# ---------------------------------------------------------------- main

def control_flagged_share(market: rp.ReplayMarket, model: HeldOutModel) -> float:
    """Share of the control's PRIMARY-window hours flagged by the exact filter."""
    params = model.params(market.id)
    context = rp.market_context(market, model.clock(market.id), params)
    obs = rp.episode(market, PRIMARY, context, rp.agent_params(params))
    f = BeliefFilter(rp.filter_params(params), flow_loglik=rp.clock_flow_loglik)
    f.reset(obs[0])
    prob = np.array([0.0] + [float(f.update(o)[:, 1].sum()) for o in obs[1:]])
    return float((prob > THRESHOLD).mean())


def select_tempering(markets: list[rp.ReplayMarket], model: HeldOutModel) -> dict:
    """Pick the flow tempering on the control markets only (no incident is used)."""
    controls = [m for m in markets if m.role != "incident"]
    grid = []
    chosen = None
    for cap, weight in TEMPERING_GRID:
        rp.LLR_CAP, rp.FLOW_WEIGHT = cap, weight
        shares = {m.id: control_flagged_share(m, model) for m in controls}
        grid.append({"llr_cap": cap, "flow_weight": weight, "control_flagged_share": shares})
        if chosen is None and max(shares.values()) <= CONTROL_MAX_FLAGGED:
            chosen = (cap, weight)
            break
    if chosen is None:
        chosen = TEMPERING_GRID[-1]
    rp.LLR_CAP, rp.FLOW_WEIGHT = chosen
    return {"llr_cap": chosen[0], "flow_weight": chosen[1], "grid": grid,
            "rule": f"first setting with every control flagged in at most "
                    f"{CONTROL_MAX_FLAGGED:.0%} of its last {PRIMARY} h"}


def replay_all(markets: list[rp.ReplayMarket], model: HeldOutModel) -> dict:
    results = {}
    for market in markets:
        params = model.params(market.id)
        agent_p = rp.agent_params(params)
        solvers = {aware: QMDPSolver(agent_p, model_insiders=aware) for aware in (False, True)}
        clock = model.clock(market.id)
        context = rp.market_context(market, clock, params)
        per_window = {}
        for window in WINDOWS:
            obs = rp.episode(market, window, context, agent_p)
            if len(obs) < 2:
                continue
            hours = pd.DatetimeIndex([o.hour for o in obs])
            runs = []
            for pol in make_policies(params, solvers):
                if getattr(pol, "warmup_hours", 0):
                    warm, wobs = warm_episode(market, window, pol.warmup_hours, context, agent_p)
                    runs.append(run_policy(pol, wobs, market, params, warm))
                else:
                    runs.append(run_policy(pol, obs, market, params))
            per_window[window] = {
                "start": str(hours[0]), "hours": len(obs),
                "returns": {r.policy: r.reward for r in runs},
                "adverse_selection_loss": {r.policy: adverse(r, market) for r in runs},
                "trades": {r.policy: len(r.trades) for r in runs},
                "detection": {r.policy: detection(r.beliefs[:, :, 1].sum(axis=1), hours, market)
                              for r in runs if r.beliefs is not None},
                "_trace": {"hours": hours, "price": np.array([o.price for o in obs]),
                           "trades": np.array([len(o.trades) for o in obs]),
                           **{r.policy: r.beliefs[:, :, 1].sum(axis=1)
                              for r in runs if r.beliefs is not None}},
            }
        results[market.id] = {
            "role": market.role, "question": market.question, "outcome": market.outcome,
            "onset": None if market.onset is None else str(market.onset),
            "reveal": str(market.reveal), "scheduled_close": str(market.scheduled_close),
            "price_at_window_start": {w: float(market.agent_prices.loc[pd.Timestamp(d["start"])])
                                      for w, d in per_window.items()},
            "insider_drift": params.insider_drift, "insider_rate": params.flow.insider_rate,
            "copy_follow_rate": params.flow.copy_follow_rate,
            "clock_multiplier": [math.exp(v) for v in clock.log_multiplier],
            "large_orders_in_primary_window": int(per_window[PRIMARY]["_trace"]["trades"].sum())
            if PRIMARY in per_window else 0,
            "flagged_wallet_orders_observed": int(market.orders["wallet"].isin(
                market.insider_wallets).sum()),
            "windows": per_window,
        }
    return results


def fmt(v, spec="+.2f"):
    return "—" if v is None or (isinstance(v, float) and math.isnan(v)) else format(v, spec)


def summary(results: dict, tempering: dict) -> str:
    lines = [f"Flow tempering chosen on the 3 control markets: per-order LLR cap "
             f"{tempering['llr_cap']}, flow weight {tempering['flow_weight']} "
             f"({tempering['rule']}).", ""]
    for name in ("QMDP", "QMDP (particle filter)"):
        lines.append(f"Detection, {name}, last {PRIMARY} h before the reveal "
                     f"(flag: P(insider) > {THRESHOLD})")
        head = (f"{'market':<9}{'onset→reveal':>13}{'pre-onset h':>12}{'flag pre-onset':>15}"
                f"{'share pre':>10}{'onset→flag':>11}{'flag→reveal':>12}")
        lines += [head, "-" * len(head)]
        for mid, r in results.items():
            w = r["windows"].get(PRIMARY)
            if r["role"] != "incident" or w is None:
                continue
            d = w["detection"][name]
            span = (pd.Timestamp(r["reveal"]) - pd.Timestamp(r["onset"])) / pd.Timedelta(hours=1)
            lines.append(f"{mid:<9}{span:>12.0f}h{d['pre_onset_hours']:>12}"
                         f"{'yes' if d['pre_onset_flag'] else 'no':>15}"
                         f"{fmt(d['pre_onset_flag_share'], '.0%'):>10}"
                         f"{fmt(d['hours_onset_to_flag'], '.0f'):>11}"
                         f"{fmt(d['hours_flag_to_reveal'], '.0f'):>12}")
        lines.append(f"Controls (no insider; tuned on), last {PRIMARY} h before the price reached 0.95:")
        for mid, r in results.items():
            w = r["windows"].get(PRIMARY)
            if r["role"] == "incident" or w is None:
                continue
            d = w["detection"][name]
            lines.append(f"  {mid:<9} {r['question'][:46]:<46} flagged {d['flagged_share']:>4.0%} "
                         f"of {d['hours']} h, max P {d['max_prob']:.2f}")
        lines.append("")
    for window in WINDOWS:
        lines.append(f"Returns per market ($; 1 contract = 1,000 real), last {window} h before "
                     f"the reveal")
        head = f"{'market':<9}{'p0':>6}" + "".join(f"{SHORT[p]:>9}" for p in POLICIES)
        lines += [head, "-" * len(head)]
        totals = {p: [] for p in POLICIES}
        for mid, r in results.items():
            w = r["windows"].get(window)
            if w is None:
                continue
            if r["role"] == "incident":
                for p in POLICIES:
                    totals[p].append(w["returns"][p])
            tag = mid if r["role"] == "incident" else f"{mid}*"
            lines.append(f"{tag:<9}{r['price_at_window_start'][window]:>6.2f}"
                         + "".join(f"{w['returns'][p]:>+9.2f}" for p in POLICIES))
        lines.append(f"{'incidents':<15}" + "".join(f"{np.mean(totals[p]):>+9.2f}"
                                                   for p in POLICIES))
        lines.append("* control market")
        lines.append("")
    w = PRIMARY
    lines.append(f"Adverse-selection loss, last {w} h (incidents)")
    head = f"{'market':<9}" + "".join(f"{SHORT[p]:>9}" for p in POLICIES)
    lines += [head, "-" * len(head)]
    for mid, r in results.items():
        if r["role"] == "incident" and w in r["windows"]:
            lines.append(f"{mid:<9}" + "".join(
                f"{r['windows'][w]['adverse_selection_loss'][p]:>9.2f}" for p in POLICIES))
    return "\n".join(lines)


def figure(results: dict, path: Path) -> None:
    import matplotlib.pyplot as plt
    from experiments.plots import INK, MUTED, POLICY_COLORS, SURFACE, _style, GRID

    ids = ([m for m, r in results.items() if r["role"] == "incident"]
           + [m for m, r in results.items() if r["role"] != "incident"])
    ids = [m for m in ids if PRIMARY in results[m]["windows"]]
    cols = 4
    rows = math.ceil(len(ids) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(10, 2.1 * rows), sharey=True,
                             facecolor=SURFACE, squeeze=False)
    for ax in axes.flat[len(ids):]:
        ax.set_visible(False)
    for ax, mid in zip(axes.flat, ids):
        r = results[mid]
        tr = r["windows"][PRIMARY]["_trace"]
        reveal = pd.Timestamp(r["reveal"])
        x = (tr["hours"] - reveal) / pd.Timedelta(hours=1)
        _style(ax)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.plot(x, tr["price"], color=MUTED, lw=1, ls=":", label="price (YES)")
        ax.plot(x, tr["QMDP"], color=POLICY_COLORS["QMDP"], lw=1.8, label="P(insider), exact")
        ax.plot(x, tr["QMDP (particle filter)"], color=POLICY_COLORS["QMDP (particle filter)"],
                lw=1, ls="--", label="P(insider), particle")
        if r["onset"] is not None:
            onset = (pd.Timestamp(r["onset"]) - reveal) / pd.Timedelta(hours=1)
            if onset >= x[0]:
                ax.axvline(onset, color=INK, lw=0.9, ls="--")
        title = r["question"] if len(r["question"]) <= 34 else r["question"][:32] + "…"
        ax.set_title(f"{title}\n{'control' if r['role'] != 'incident' else mid}",
                     fontsize=7, color=INK, loc="left")
        ax.set_ylim(0, 1)
        ax.set_xlim(x[0], 0)
    for ax in axes[-1]:
        ax.set_xlabel("hours before the reveal", fontsize=7, color=MUTED)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles + [plt.Line2D([], [], color=INK, lw=0.9, ls="--")],
               labels + ["first flagged-wallet trade"], loc="upper center", ncol=4,
               fontsize=7, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("results/replay"))
    parser.add_argument("--v2", action="store_true",
                        help="add the post-hoc v2 policies (warm-up + hold margin)")
    parser.add_argument("--pomcpow", type=int, default=0,
                        help="POMCPOW iterations per decision (0: leave it out)")
    args = parser.parse_args()
    global POMCPOW_ITERATIONS, POLICIES, V2
    POMCPOW_ITERATIONS = args.pomcpow
    if args.pomcpow:
        POLICIES = POLICIES + ("POMCPOW",)
    if args.v2:
        V2 = True
        POLICIES = POLICIES + V2_POLICIES

    markets = rp.load_local_markets()
    model = HeldOutModel(markets)
    tempering = select_tempering(markets, model)
    if (tempering["llr_cap"], tempering["flow_weight"]) != (rp.LLR_CAP_FROZEN,
                                                           rp.FLOW_WEIGHT_FROZEN):
        print("note: the selected tempering differs from the frozen defaults in "
              "polymarket/replay.py; update them before any held-out test")
    results = replay_all(markets, model)

    args.out.mkdir(parents=True, exist_ok=True)
    text = summary(results, tempering)
    print(text)
    (args.out / "summary.txt").write_text(text + "\n")
    figure(results, args.out / "incidents.png")
    clean = {mid: {**r, "windows": {w: {k: v for k, v in d.items() if k != "_trace"}
                                    for w, d in r["windows"].items()}}
             for mid, r in results.items()}
    report = {"tempering": tempering, "markets": clean,
              "settings": {"windows": WINDOWS, "primary": PRIMARY, "threshold": THRESHOLD,
                           "particles": PARTICLES, "hold_margin": HOLD_MARGIN,
                           "trailing_hours": rp.TRAILING_HOURS, "prior_hours": rp.PRIOR_HOURS,
                           "prior_orders": rp.PRIOR_ORDERS}}
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2, default=float) + "\n")


if __name__ == "__main__":
    main()
