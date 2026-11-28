"""How the insider-aware agent does when insiders are rare.

    python -m experiments.base_rate        # -> results/base_rate/{summary.txt, metrics.json, base_rate.png}

In the calibrated simulator about half the markets get an insider within the
horizon, far more than on Polymarket. This sweeps the share of markets with
an insider (through the onset rate) and runs, on the same seeds:

- the insider-blind QMDP;
- QMDP whose prior knows the true rate;
- QMDP whose prior keeps the calibrated rate (it expects insiders in about
  half the markets), the realistic case when the base rate is unknown;
- the oracle.

False alarms then cost more: at a 5% share most flags are in insider-free
markets, and a mis-set prior raises how often they happen.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

from agent.policies import Oracle, QMDPPolicy
from agent.qmdp import QMDPSolver
from experiments import plots
from experiments.evaluate import detection_metrics, run_episode, trading_metrics
from market.calibration import calibrated_params
from market.sim import MarketParams

SHARES = (0.02, 0.05, 0.1, 0.2, 0.5)
MISSET = "QMDP (prior: calibrated rate)"
POLICIES = ("QMDP (insider-blind)", "QMDP", MISSET, "oracle")
STYLE = {"QMDP (insider-blind)": (plots.POLICY_COLORS["QMDP (insider-blind)"], "-"),
         "QMDP": (plots.POLICY_COLORS["QMDP"], "-"),
         MISSET: (plots.POLICY_COLORS["QMDP"], "--"),
         "oracle": (plots.POLICY_COLORS["oracle"], "-")}


def onset_rate_for(share: float, horizon: int) -> float:
    """Per-step onset probability giving an insider in `share` of markets."""
    return 1.0 - (1.0 - share) ** (1.0 / horizon)


def insider_share(params: MarketParams) -> float:
    return 1.0 - (1.0 - params.onset_rate) ** params.horizon


def run_share(base: MarketParams, share: float, seeds, threshold: float,
              misset_solver: QMDPSolver) -> dict:
    params = replace(base, onset_rate=onset_rate_for(share, base.horizon))
    aware = QMDPSolver(params, model_insiders=True)
    blind = QMDPSolver(params, model_insiders=False)
    misset = QMDPPolicy(base, misset_solver)
    misset.name = MISSET
    policies = [QMDPPolicy(params, blind, model_insiders=False), QMDPPolicy(params, aware),
                misset, Oracle(aware)]
    episodes = {p.name: [run_episode(p, params, s) for s in seeds] for p in policies}
    return {
        "onset_rate": params.onset_rate,
        "markets_with_insider": int(sum(e.onset is not None for e in episodes["QMDP"])),
        "trading": {name: trading_metrics(eps) for name, eps in episodes.items()},
        "detection": {name: detection_metrics(episodes[name], threshold)
                      for name in ("QMDP", MISSET)},
    }


def plot(results: dict[float, dict], path: Path) -> None:
    shares = sorted(results)
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6))
    ax = axes[0]
    for name in POLICIES:
        color, ls = STYLE[name]
        mean = [results[s]["trading"][name]["mean_return"] for s in shares]
        se = [results[s]["trading"][name]["stderr_return"] for s in shares]
        ax.errorbar(shares, mean, yerr=se, color=color, ls=ls, lw=2, marker="o", ms=5,
                    capsize=2, label=name)
    ax.axhline(0, color=plots.MUTED, lw=0.8)
    ax.set_xscale("log")
    ax.set_xticks(shares, [f"{s:.0%}" for s in shares])
    ax.set_xlabel("markets with an insider", color=plots.INK, fontsize=9)
    ax.set_ylabel("mean return per market", color=plots.INK, fontsize=9)
    ax.set_title("Return", color=plots.INK, fontsize=10, loc="left")
    ax.legend(fontsize=7, frameon=False)

    ax = axes[1]
    for name in ("QMDP", MISSET):
        color, ls = STYLE[name]
        fp = [results[s]["detection"][name]["false_positive_rate_markets"] for s in shares]
        ax.plot(shares, fp, color=color, ls=ls, lw=2, marker="o", ms=5, label=name)
    ax.set_xscale("log")
    ax.set_xticks(shares, [f"{s:.0%}" for s in shares])
    ax.set_ylim(0, None)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("markets with an insider", color=plots.INK, fontsize=9)
    ax.set_ylabel("insider-free markets ever flagged", color=plots.INK, fontsize=9)
    ax.set_title("False alarms", color=plots.INK, fontsize=10, loc="left")
    ax.legend(fontsize=7, frameon=False)
    for ax in axes:
        ax.minorticks_off()
        plots._style(ax)
        ax.grid(axis="y", color=plots.GRID, lw=0.6)
    fig.patch.set_facecolor(plots.SURFACE)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--markets", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--out", type=Path, default=Path("results/base_rate"))
    args = parser.parse_args()

    base = calibrated_params()
    seeds = range(args.seed * args.markets, (args.seed + 1) * args.markets)
    misset_solver = QMDPSolver(base, model_insiders=True)
    results = {s: run_share(base, s, seeds, args.threshold, misset_solver) for s in SHARES}

    lines = [f"Calibrated simulator, {args.markets} markets per share (same seeds); the "
             f"calibrated onset rate gives an insider in {insider_share(base):.0%} of markets.",
             "", f"{'share':<7}{'policy':<32}{'return':>15}{'clean mkts':>15}"
             f"{'insider mkts':>15}{'adverse':>9}{'trades':>8}"]
    for s in SHARES:
        for name in POLICIES:
            m = results[s]["trading"][name]
            ins = (f"{m['mean_return_insider']:+.2f} ± {m['stderr_return_insider']:.2f}"
                   if np.isfinite(m["mean_return_insider"]) else "—")
            lines.append(f"{s:<7.0%}{name:<32}"
                         f"{m['mean_return']:+.2f} ± {m['stderr_return']:.2f}".rjust(0)
                         + f"{m['mean_return_clean']:+9.2f} ± {m['stderr_return_clean']:.2f}"
                         + f"{ins:>15}{m['adverse_selection_loss']:>9.2f}"
                         f"{m['trades_per_market']:>8.1f}")
        lines.append("")
    lines.append(f"{'share':<7}{'filter prior':<32}{'insider-free flagged':>22}"
                 f"{'detected':>10}{'median delay':>14}")
    for s in SHARES:
        for name in ("QMDP", MISSET):
            d = results[s]["detection"][name]
            lines.append(f"{s:<7.0%}{name:<32}{d['false_positive_rate_markets']:>22.0%}"
                         f"{d['detected_share']:>10.0%}{d['median_delay_steps']:>12.0f} h")
    text = "\n".join(lines)
    print(text)

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.txt").write_text(text + "\n")
    (args.out / "metrics.json").write_text(json.dumps(
        {"markets": args.markets, "threshold": args.threshold,
         "results": {f"{s}": r for s, r in results.items()}}, indent=2, default=float))
    plot(results, args.out / "base_rate.png")


if __name__ == "__main__":
    main()
