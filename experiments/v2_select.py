"""Choose the v2 warm-up and hold margin on the development markets only.

    python -m experiments.v2_select        # writes results/v2_selection/

Rule, fixed before running: over WARMUPS x MARGINS, keep the settings under which
every dev control market is flagged (aware v2 filter, P(insider) > 0.5) in at most
CONTROL_MAX_FLAGGED of its last 168 h, the rule the flow tempering was chosen
with. Among those, take the highest mean return of aware v2 QMDP over the 11 dev
markets and the three windows; ties go to the smaller warm-up, then the smaller
margin. HeldOutModel throughout (each market refit without itself), frozen
tempering. No held-out (step 6) market is used.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from agent.qmdp import QMDPSolver
from agent.belief import BeliefFilter
from experiments import replay as er
from polymarket import replay as rp

WARMUPS = (0, 72, 168, 336)
MARGINS = (0.0, 0.001, 0.002, 0.003, 0.005, 0.01, 0.02, 0.05)
OUT = Path("results/v2_selection")
_MODEL = None


def _init(markets):
    global _MODEL
    _MODEL = er.HeldOutModel(markets)


class _Replayed:
    """A filter that hands back beliefs computed once (the margin does not change
    them), so each margin only re-runs the trading."""

    def __init__(self, beliefs):
        self.beliefs, self.k = beliefs, 0

    def reset(self, obs):
        self.k = 0
        self.belief = self.beliefs[0]
        return self.belief

    def update(self, obs):
        self.k += 1
        self.belief = self.beliefs[self.k]
        return self.belief


def _one(market: rp.ReplayMarket) -> list[dict]:
    import time
    t0 = time.time()
    params = _MODEL.params(market.id)
    agent_p, filter_p = rp.agent_params(params), rp.filter_params(params)
    solvers = {a: QMDPSolver(agent_p, model_insiders=a) for a in (False, True)}
    context = rp.market_context(market, _MODEL.clock(market.id), params)
    longest = rp.episode(market, max(er.WINDOWS) + max(WARMUPS), context, agent_p)

    rows = []
    for window in er.WINDOWS:
        cold = rp.episode(market, window, context, agent_p)
        if len(cold) < 2:
            continue
        n = len(cold)
        for warmup in WARMUPS:
            if warmup == 0:
                warm, obs = [], cold
            else:   # same split as er.warm_episode, as a suffix of the longest episode
                tail = [o for o in longest if o.hour >= cold[0].hour - pd.Timedelta(hours=warmup)]
                warm, obs = tail[:-n], tail[-n:]
            seq = warm + obs
            beliefs = {}
            for aware in (False, True):
                f = BeliefFilter(filter_p, model_insiders=aware, flow_loglik=rp.clock_flow_loglik)
                b = [f.reset(seq[0])] + [f.update(o) for o in seq[1:]]
                beliefs[aware] = b
            for margin in MARGINS:
                rewards = {}
                for aware in (False, True):
                    pol = er.MarginQMDP(agent_p, solvers[aware], model_insiders=aware)
                    pol.margin = margin
                    pol.name = er.V2_POLICIES[int(aware)]
                    pol.filter = _Replayed(beliefs[aware])
                    rewards[aware] = er.run_policy(pol, obs, market, params, warm)
                prob = rewards[True].beliefs[:, :, 1].sum(axis=1)
                rows.append({"market": market.id, "role": market.role, "window": window,
                             "warmup": warmup, "margin": margin,
                             "aware": rewards[True].reward, "blind": rewards[False].reward,
                             "aware_trades": len(rewards[True].trades),
                             "flagged_share": float((prob > er.THRESHOLD).mean())})
    print(f"  {market.id}: {time.time() - t0:.0f} s", flush=True)
    return rows


def main() -> None:
    rp.LLR_CAP, rp.FLOW_WEIGHT = rp.LLR_CAP_FROZEN, rp.FLOW_WEIGHT_FROZEN
    markets = rp.load_local_markets()
    # Serial: forked workers deadlocked (duckdb opened in the parent); ~30 s per market.
    _init(markets)
    rows = [r for m in markets for r in _one(m)]
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "grid.csv", index=False)

    ctrl = df[(df["role"] != "incident") & (df["window"] == er.PRIMARY)]
    worst = ctrl.groupby(["warmup", "margin"])["flagged_share"].max()
    g = df.groupby(["warmup", "margin"]).agg(aware=("aware", "mean"), blind=("blind", "mean"),
                                             trades=("aware_trades", "mean"))
    g["incidents_aware"] = df[df["role"] == "incident"].groupby(["warmup", "margin"])["aware"].mean()
    g["controls_aware"] = df[df["role"] != "incident"].groupby(["warmup", "margin"])["aware"].mean()
    g["worst_control_flagged"] = worst
    g["eligible"] = g["worst_control_flagged"] <= er.CONTROL_MAX_FLAGGED
    ok = g[g["eligible"]].reset_index().sort_values(["aware", "warmup", "margin"],
                                                    ascending=[False, True, True])
    choice = ok.iloc[0]
    frozen = g.loc[(0, 0.0)]
    text = "\n".join([
        __doc__.strip(), "",
        g.round(3).to_string(), "",
        f"chosen: warm-up {int(choice['warmup'])} h, margin {choice['margin']}: mean aware "
        f"return {choice['aware']:+.3f} (blind {choice['blind']:+.3f}); worst control flagged "
        f"{choice['worst_control_flagged']:.0%}",
        f"frozen QMDP (warm-up 0, margin 0): aware {frozen['aware']:+.3f}, blind "
        f"{frozen['blind']:+.3f}"])
    print(text)
    (OUT / "summary.txt").write_text(text + "\n")
    (OUT / "choice.json").write_text(json.dumps(
        {"warmup": int(choice["warmup"]), "margin": float(choice["margin"])}, indent=2) + "\n")


if __name__ == "__main__":
    main()
