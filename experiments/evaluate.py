"""Run every policy on the same simulated markets and report metrics.

    python -m experiments.evaluate --markets 1000
    python -m experiments.evaluate --markets 300 --params calibrated

The simulator draws the same random numbers whatever the policy does, so a
given seed produces the same market for every policy apart from our own
price impact.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np

from agent.policies import BuyAndHold, Oracle, QMDPPolicy
from agent.qmdp import QMDPSolver
from experiments import plots
from market import sim
from market.calibration import calibrated_params
from market.sim import MarketParams, outcome_sign


@dataclass(frozen=True)
class Trade:
    t: int
    quantity: int
    price: float
    insider_active: bool


@dataclass
class Episode:
    outcome: int
    onset: int | None
    reward: float = 0.0
    prices: list[float] = field(default_factory=list)
    insider: list[bool] = field(default_factory=list)
    trades: list[Trade] = field(default_factory=list)
    beliefs: np.ndarray | None = None


def _view(policy, state, obs):
    return state if policy.full_information else obs


def run_episode(policy, params: MarketParams, seed: int) -> Episode:
    rng = np.random.default_rng(seed)
    state, obs = sim.reset(params, rng)
    policy.reset(_view(policy, state, obs))
    prices, insider, trades, total = [obs.price], [state.insider], [], 0.0

    while not obs.done:
        prior = state
        state, obs, reward = sim.step(state, policy.act(), rng, params)
        policy.update(_view(policy, state, obs))
        total += reward
        prices.append(obs.price)
        insider.append(state.insider)
        if obs.executed:
            price = float(sim.fill_price(prior.log_odds, obs.executed, params))
            trades.append(Trade(prior.t, obs.executed, price, prior.insider))

    beliefs = getattr(policy, "beliefs", None)
    return Episode(outcome=state.outcome, onset=state.onset, reward=total,
                   prices=prices, insider=insider, trades=trades,
                   beliefs=None if beliefs is None else np.array(beliefs))


def adverse_selection_loss(episode: Episode) -> float:
    """Loss on trades made against an active insider, valued at resolution."""
    insider_side = outcome_sign(episode.outcome)
    return sum(abs(tr.quantity) * abs(episode.outcome - tr.price)
               for tr in episode.trades
               if tr.insider_active and np.sign(tr.quantity) == -insider_side)


def trading_metrics(episodes: list[Episode]) -> dict:
    returns = np.array([e.reward for e in episodes])
    insider = np.array([e.onset is not None for e in episodes])
    sd = returns.std(ddof=1)

    def split(mask):
        r = returns[mask]
        return (r.mean(), r.std(ddof=1) / np.sqrt(len(r))) if len(r) > 1 else (np.nan, np.nan)

    (ins_mean, ins_se), (clean_mean, clean_se) = split(insider), split(~insider)
    return {
        "mean_return": returns.mean(),
        "stderr_return": sd / np.sqrt(len(returns)),
        "mean_return_insider": ins_mean,
        "stderr_return_insider": ins_se,
        "mean_return_clean": clean_mean,
        "stderr_return_clean": clean_se,
        "sharpe": returns.mean() / sd if sd > 0 else float("nan"),
        "adverse_selection_loss": np.mean([adverse_selection_loss(e) for e in episodes]),
        "trades_per_market": np.mean([len(e.trades) for e in episodes]),
    }


def detection_metrics(episodes: list[Episode], threshold: float) -> dict:
    """Flag a market when P(insider active) exceeds `threshold`."""
    delays, leads = [], []
    clean_markets = flagged_clean_markets = 0
    inactive_steps = flagged_inactive_steps = 0

    for e in episodes:
        flagged = e.beliefs[:, :, 1].sum(axis=1) > threshold
        active = np.array(e.insider)
        inactive_steps += (~active).sum()
        flagged_inactive_steps += (flagged & ~active).sum()

        if e.onset is None:
            clean_markets += 1
            flagged_clean_markets += flagged.any()
            continue
        hits = np.flatnonzero(flagged[e.onset:])
        if hits.size:
            delays.append(hits[0])
            leads.append(len(flagged) - 1 - (e.onset + hits[0]))
        else:
            delays.append(np.nan)

    delays = np.array(delays, dtype=float)
    return {
        "markets_with_insider": len(delays),
        "detected_share": np.mean(~np.isnan(delays)),
        "median_delay_steps": np.nanmedian(delays),
        "median_lead_steps": np.median(leads),
        "false_positive_rate_markets": flagged_clean_markets / clean_markets,
        "false_positive_rate_steps": flagged_inactive_steps / inactive_steps,
    }


def print_table(results: dict[str, dict]) -> None:
    header = (f"{'policy':<26}{'return':>16}{'sharpe':>8}{'adverse':>9}{'trades':>8}"
              f"{'insider mkts':>16}{'no insider':>16}")
    print(header)
    print("-" * len(header))
    for name, m in results.items():
        ret = f"{m['mean_return']:+.2f} ± {m['stderr_return']:.2f}"
        ins = f"{m['mean_return_insider']:+.2f} ± {m['stderr_return_insider']:.2f}"
        clean = f"{m['mean_return_clean']:+.2f} ± {m['stderr_return_clean']:.2f}"
        print(f"{name:<26}{ret:>16}{m['sharpe']:>8.2f}"
              f"{m['adverse_selection_loss']:>9.2f}{m['trades_per_market']:>8.1f}{ins:>16}{clean:>16}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--markets", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--params", choices=["toy", "calibrated"], default="toy",
                        help="toy defaults, or the fit to Polymarket data in market/calibrated.json")
    parser.add_argument("--random-walk-noise", action="store_true",
                        help="the old model: price noise carries no information (gives a "
                             "spurious edge in insider-free markets)")
    parser.add_argument("--particles", type=int, default=2000,
                        help="particles for the particle-filter QMDP (0 to skip it)")
    args = parser.parse_args()

    params = MarketParams() if args.params == "toy" else calibrated_params()
    if args.random_walk_noise:
        params = replace(params, efficient_price=False)
    aware = QMDPSolver(params, model_insiders=True)
    blind = QMDPSolver(params, model_insiders=False)
    policies = [
        BuyAndHold(params),
        QMDPPolicy(params, blind, model_insiders=False),
        QMDPPolicy(params, aware),
        *([QMDPPolicy(params, aware, particles=args.particles, seed=args.seed)]
          if args.particles else []),
        Oracle(aware),
    ]

    seeds = range(args.seed * args.markets, (args.seed + 1) * args.markets)
    episodes = {p.name: [run_episode(p, params, s) for s in seeds] for p in policies}
    trading = {name: trading_metrics(eps) for name, eps in episodes.items()}
    filters = [name for name in ("QMDP", "QMDP (particle filter)") if name in episodes]
    detection = {name: detection_metrics(episodes[name], args.threshold) for name in filters}

    print_table(trading)
    print()
    print(f"{'detection':<30}" + "".join(f"{name:>24}" for name in filters))
    for key in detection["QMDP"]:
        print(f"{key:<30}" + "".join(f"{detection[name][key]:>24.3f}" for name in filters))

    args.out.mkdir(parents=True, exist_ok=True)
    report = {"params": asdict(params), "markets": args.markets,
              "trading": trading, "detection": detection}
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2, default=float))
    unit = "step" if args.params == "toy" else "hour"
    plots.belief_traces(episodes["QMDP"], args.out / "belief_traces.png", unit=unit)
    plots.return_distributions(episodes, args.out / "returns.png")
    plots.onset_aligned({name: episodes[name] for name in filters},
                        args.out / "onset_aligned.png", unit=unit)


if __name__ == "__main__":
    main()
