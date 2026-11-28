"""Tune POMCPOW against QMDP on the same seeds (results/calibrated_pomcpow/tuning.txt).

    python -m experiments.pomcpow_sweep calibrated 66 200,3,1,belief,0,value,0,4,0.5 ...

Each spec is iterations,depth,c,leaf,prior_visits,select,hold_z,k_obs,alpha_obs.
Tune on seeds 0..n-1; report final results on other seeds (evaluate --seed 1).
"""
import sys
import time

from agent.policies import QMDPPolicy
from agent.qmdp import QMDPSolver
from experiments.evaluate import run_episode, run_pomcpow, paired_difference, trading_metrics
from market.calibration import calibrated_params
from market.sim import MarketParams

which, n = sys.argv[1], int(sys.argv[2])
p = calibrated_params() if which == "calibrated" else MarketParams()
solver = QMDPSolver(p)
seeds = range(n)
q = [run_episode(QMDPPolicy(p, solver), p, s) for s in seeds]
m = trading_metrics(q)
print(f"QMDP: ret {m['mean_return']:+.3f}±{m['stderr_return']:.3f} ins {m['mean_return_insider']:+.2f} "
      f"clean {m['mean_return_clean']:+.2f} trades {m['trades_per_market']:.1f}", flush=True)
for spec in sys.argv[3:]:
    it, d, c, leaf, prior, select, z, k, alpha = spec.split(",")
    t = time.time()
    eps, sec = run_pomcpow(p, solver, seeds, int(it), int(d), float(c), 2000, 11, leaf, int(prior), select, float(z), float(k), float(alpha))
    m = trading_metrics(eps)
    diff = paired_difference(eps, q)
    print(f"it={it} d={d} c={c} leaf={leaf} prior={prior} sel={select} z={z} k={k} a={alpha}: ret {m['mean_return']:+.3f}±{m['stderr_return']:.3f} "
          f"ins {m['mean_return_insider']:+.2f} clean {m['mean_return_clean']:+.2f} "
          f"trades {m['trades_per_market']:.1f} | diff {diff['mean_all']:+.3f}±{diff['stderr_all']:.3f} "
          f"| {1000 * sec:.0f} ms/dec, wall {time.time() - t:.0f}s", flush=True)
