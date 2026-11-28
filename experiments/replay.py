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
from market.sim import MarketParams, executed_quantity, fill_price, logit, trade_cash
from polymarket import replay as rp

WINDOWS = (24, 72, 168)
PRIMARY = 168
THRESHOLD = 0.5
PARTICLES = 2000
POLICIES = ("buy-and-hold", "QMDP (insider-blind)", "QMDP", "QMDP (particle filter)")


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
        """Calibrated params with every incident-derived number taken without `exclude`."""
        if exclude not in self._cache:
            est = self.report["estimates"]
            others = [r for r in est["insider"]["incidents"] if r["market_id"] != exclude]
            drift = float(np.median([r["drift"] for r in others])
                          - est["price"]["efficient_drift"])
            flow = replace(self.base.flow,
                           insider_rate=float(np.median([r["flagged_per_hour"] for r in others])),
                           copy_follow_rate=max(float(np.median(
                               [r["excess_follow_per_hour"] for r in others])), 0.0),
                           profiles=self.profiles(exclude))
            self._cache[exclude] = replace(self.base, insider_drift=max(drift, 0.0), flow=flow)
        return self._cache[exclude]

    def clock(self, exclude: str | None) -> rp.FlowClock:
        return rp.fit_clock_from(self.markets, exclude=exclude)


# ---------------------------------------------------------------- running a policy

@dataclass
class Run:
    policy: str
    reward: float
    trades: list[Trade] = field(default_factory=list)
    beliefs: np.ndarray | None = None


def make_policies(params: MarketParams, solvers: dict[bool, QMDPSolver]) -> list:
    agent_p, filter_p = rp.agent_params(params), rp.filter_params(params)
    blind = QMDPPolicy(agent_p, solvers[False], model_insiders=False)
    blind.filter = BeliefFilter(filter_p, model_insiders=False, flow_loglik=rp.clock_flow_loglik)
    aware = QMDPPolicy(agent_p, solvers[True])
    aware.filter = BeliefFilter(filter_p, flow_loglik=rp.clock_flow_loglik)
    particle = QMDPPolicy(agent_p, solvers[True], particles=PARTICLES)
    particle.filter = ParticleFilter(filter_p, PARTICLES, flow_loglik=rp.clock_flow_loglik)
    return [BuyAndHold(agent_p), blind, aware, particle]


def run_policy(policy, obs: list[rp.ReplayObservation], market: rp.ReplayMarket,
               params: MarketParams) -> Run:
    """Counterfactual execution: fills at the observed price plus our impact; the
    observed prices are not moved by us. Settles at the outcome at the reveal."""
    p = rp.agent_params(params)
    policy.reset(obs[0])
    position, cash, trades = 0, p.budget, []
    for k in range(len(obs) - 1):
        action = policy.act()
        x = float(logit(obs[k].price))
        q = executed_quantity(position, action, p, cash, x)
        if q:
            price = float(fill_price(x, q, p))
            cash += float(trade_cash(q, price, p))
            position += q
            active = market.onset is not None and obs[k].hour >= market.onset
            trades.append(Trade(k, q, price, active))
        policy.update(replace(obs[k + 1], executed=q, cash=cash))
    reward = cash + position * market.outcome - p.budget
    beliefs = getattr(policy, "beliefs", None)
    return Run(policy.name, float(reward), trades,
               None if beliefs is None else np.array(beliefs))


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

def replay_all(markets: list[rp.ReplayMarket], model: HeldOutModel) -> dict:
    results = {}
    for market in markets:
        params = model.params(market.id)
        agent_p = rp.agent_params(params)
        solvers = {aware: QMDPSolver(agent_p, model_insiders=aware) for aware in (False, True)}
        clock = model.clock(market.id)
        prior = params.flow.retail_rate + params.flow.copy_base_rate
        rates = rp.uninformed_rates(market, clock, prior)
        per_window = {}
        for window in WINDOWS:
            obs = rp.episode(market, window, rates, agent_p)
            if len(obs) < 2:
                continue
            hours = pd.DatetimeIndex([o.hour for o in obs])
            runs = [run_policy(pol, obs, market, params)
                    for pol in make_policies(params, solvers)]
            per_window[window] = {
                "start": str(hours[0]), "hours": len(obs),
                "returns": {r.policy: r.reward for r in runs},
                "adverse_selection_loss": {r.policy: adverse(r, market) for r in runs},
                "trades": {r.policy: len(r.trades) for r in runs},
                "detection": {r.policy: detection(r.beliefs[:, :, 1].sum(axis=1), hours, market)
                              for r in runs if r.beliefs is not None},
                "_trace": {"hours": hours, "price": np.array([o.price for o in obs]),
                           "trades": np.array([len(o.trades) for o in obs]),
                           "rate": np.array([o.uninformed_rate for o in obs]),
                           **{r.policy: r.beliefs[:, :, 1].sum(axis=1)
                              for r in runs if r.beliefs is not None}},
            }
        results[market.id] = {
            "role": market.role, "question": market.question, "outcome": market.outcome,
            "onset": None if market.onset is None else str(market.onset),
            "reveal": str(market.reveal), "scheduled_close": str(market.scheduled_close),
            "insider_drift": params.insider_drift, "insider_rate": params.flow.insider_rate,
            "clock_multiplier": [math.exp(v) for v in clock.log_multiplier],
            "flagged_orders_observed": int(market.orders["wallet"].isin(
                market.insider_wallets).sum()),
            "windows": per_window,
        }
    return results


def fmt(v, spec="+.2f"):
    return "—" if v is None or (isinstance(v, float) and math.isnan(v)) else format(v, spec)


def summary(results: dict) -> str:
    lines = []
    short = {"buy-and-hold": "B&H", "QMDP (insider-blind)": "blind", "QMDP": "QMDP",
             "QMDP (particle filter)": "QMDP-PF"}
    lines.append(f"Detection, QMDP with the exact filter, last {PRIMARY} h before the reveal "
                 f"(flag: P(insider) > {THRESHOLD})")
    head = (f"{'market':<9}{'onset→reveal':>13}{'pre-onset h':>12}{'false alarm':>12}"
            f"{'flagged pre':>12}{'onset→flag':>11}{'flag→reveal':>12}{'max P':>7}")
    lines += [head, "-" * len(head)]
    for mid, r in results.items():
        w = r["windows"].get(PRIMARY)
        if r["role"] != "incident" or w is None:
            continue
        d = w["detection"]["QMDP"]
        span = (pd.Timestamp(r["reveal"]) - pd.Timestamp(r["onset"])) / pd.Timedelta(hours=1)
        lines.append(f"{mid:<9}{span:>12.0f}h{d['pre_onset_hours']:>12}"
                     f"{'yes' if d['pre_onset_flag'] else 'no':>12}"
                     f"{fmt(d['pre_onset_flag_share'], '.0%'):>12}"
                     f"{fmt(d['hours_onset_to_flag'], '.0f'):>11}"
                     f"{fmt(d['hours_flag_to_reveal'], '.0f'):>12}{d['max_prob']:>7.2f}")
    lines.append("")
    lines.append(f"Controls (no insider), last {PRIMARY} h before the price reached 0.95")
    for mid, r in results.items():
        w = r["windows"].get(PRIMARY)
        if r["role"] == "incident" or w is None:
            continue
        d = w["detection"]["QMDP"]
        lines.append(f"  {mid:<9} {r['question'][:48]:<48} hours {d['hours']:>4}  "
                     f"flagged {d['flagged_share']:.0%}  max P {d['max_prob']:.2f}")
    for window in WINDOWS:
        lines.append("")
        lines.append(f"Returns per market ($, 1 contract = 1,000 real), last {window} h before "
                     f"the reveal  [adverse-selection loss]")
        head = f"{'market':<9}{'role':<12}" + "".join(f"{short[p]:>16}" for p in POLICIES)
        lines += [head, "-" * len(head)]
        totals = {p: [] for p in POLICIES}
        for mid, r in results.items():
            w = r["windows"].get(window)
            if w is None:
                continue
            cells = ""
            for p in POLICIES:
                totals[p].append(w["returns"][p]) if r["role"] == "incident" else None
                cells += f"{w['returns'][p]:>+9.2f} [{w['adverse_selection_loss'][p]:.2f}]"
            lines.append(f"{mid:<9}{r['role']:<12}{cells}")
        lines.append(f"{'incident mean':<21}" + "".join(
            f"{np.mean(totals[p]):>+9.2f}{'':7}" for p in POLICIES))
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
    args = parser.parse_args()

    markets = rp.load_local_markets()
    model = HeldOutModel(markets)
    results = replay_all(markets, model)

    args.out.mkdir(parents=True, exist_ok=True)
    text = summary(results)
    print(text)
    (args.out / "summary.txt").write_text(text + "\n")
    figure(results, args.out / "incidents.png")
    clean = {mid: {**r, "windows": {w: {k: v for k, v in d.items() if k != "_trace"}
                                    for w, d in r["windows"].items()}}
             for mid, r in results.items()}
    (args.out / "metrics.json").write_text(json.dumps(clean, indent=2, default=float) + "\n")


if __name__ == "__main__":
    main()
