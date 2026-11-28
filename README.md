# Trading Against Insiders

A trading agent for binary prediction markets that keeps a belief over whether
an informed trader is active, and uses it to decide when to trade, follow, or
stay out. Final project for AA228/CS238 (Stanford, Fall 2026).

The trader's problem is a POMDP. The hidden state is the outcome and whether
an insider is trading; the agent observes the price, public news, other
participants' large trades with the wallet features behind them, and its own
fills. Actions are buy YES, buy NO (small or
large lot), hold, or exit, or an `Order` for an exact number of contracts. The
agent starts with a cash budget and its orders are shrunk to stay solvent.

## Layout

```
market/sim.py          shared interface (MarketParams, MarketState, Observation, Action,
                       reset, step) and the toy simulator
market/calibration.py  MarketParams fitted to Polymarket data (from market/calibrated.json)
market/flow.py         large trades from retail, insider, and copy-bot wallets; wallet
                       features; exact likelihood with trader type marginalized out
agent/belief.py        exact Bayes filter over (outcome, insider active); shared observation likelihood
agent/particle.py      particle filter over the same pair (the proposal's belief update)
agent/qmdp.py          QMDP solver: finite-horizon value iteration on the fully observed problem
agent/pomcpow.py       POMCPOW planner (tree search over actions and observations, QMDP leaves)
agent/policies.py      buy-and-hold, QMDP (exact or particle filter), insider-blind QMDP, oracle
polymarket/data.py     pulls markets and trades from the SII-WANGZJ/Polymarket_data
                       Hugging Face dataset, converted to the YES perspective
polymarket/selection.py  the markets we pull (calibration and incident)
polymarket/calibrate.py  estimates the simulator's parameters; writes market/calibrated.json
polymarket/history.py  each large trader's history across all markets (11 GB scan)
polymarket/categories.py  market categories from keyword rules
polymarket/observation.py  fits P(wallet features | trader type); writes market/wallet_profiles.json
polymarket/flagged_wallets.csv  publicly flagged wallets with sources (weak insider labels)
polymarket/replay.py   real trades -> hourly observations for the agent; activity clock,
                       price-noise model and insider jumps (market/flow_clock.json,
                       market/price_noise.json); leakage rules in its docstring
experiments/evaluate.py  runs all policies on the same markets, prints metrics, writes plots
experiments/pomcpow_sweep.py  POMCPOW tuning against QMDP on the same seeds
experiments/replay.py  replays the 8 incidents and 3 control markets (results/replay/)
results/               evaluation outputs (figures, metrics.json, summary.txt) and
                       status_update_notes.md: numbers, figures and caveats for the status update
tests/                 accounting, budget, filter calibration, particle vs exact filter, solver checks
```

## Running

```
pip install numpy matplotlib pytest
pytest
python -m experiments.evaluate --markets 1000 --out results/toy
python -m experiments.evaluate --markets 300 --params calibrated --out results/calibrated
# --particles N sets the particle filter's size (default 2000; 0 skips it)
python -m experiments.evaluate --markets 300 --seed 1 --params calibrated --pomcpow 500 \
    --out results/calibrated_pomcpow     # about 15 min on 11 cores
```

## Polymarket data

```
pip install duckdb pandas pyarrow huggingface_hub
python -m polymarket.download      # about 10 min the first time; writes data/ (gitignored)
```

The source is [SII-WANGZJ/Polymarket_data](https://huggingface.co/datasets/SII-WANGZJ/Polymarket_data)
(MIT licence): every Polymarket CLOB fill from 2022-11-21 to 2026-10-04. The download
fetches `markets.parquet` (0.5 GB), indexes where each market's rows sit in the 46 GB
`trades.parquet`, and reads only those row groups. Output:

- `data/polymarket/markets.json`: the selected markets, with `outcome` = 1 if answer1 won.
- `data/polymarket/trades/<id>.parquet`: one row per fill, with `time`, `maker`, `taker`,
  `token`, `taker_side` (+1 if the taker bought YES or sold NO), `yes_price`, `contracts`,
  and `taker_usd` / `maker_usd`, each party's stake on the side it took.
- `data/polymarket/prices/<id>.parquet`: hourly last price, VWAP, contracts, USD volume,
  fill count.

Caveats:
- Use `taker_usd` / `maker_usd` for trade sizes, not the raw `usd_amount`. When a YES
  buyer is matched with a NO buyer, the raw row records the NO buyer's cash, so one
  flagged wallet's $32.5k stake shows up as $329k.
- `end_date` in `markets.parquet` is not always the resolution time ("US strikes Iran
  by February 28, 2026?" says Jan 30). Use the last fill or the price path instead.
- The dataset has wallet addresses but no funding source, wallet creation date, market
  category, or insider labels.

### Flagged wallets

`polymarket/flagged_wallets.csv` lists 21 wallets that journalists or on-chain analysts
named as suspected insiders, each with its sources, how the address was obtained, and
a confidence label (`strong`, `multi_source`, `single_source`, `weak`). These are weak
labels: only one is tied to filed charges. The ACDC report's 152 wallets are not public.
`polymarket.flagged.flagged_activity()` summarizes each wallet's fills in the downloaded
markets.

## Interface for the simulator

- `reset(params, rng) -> (MarketState, Observation)` and
  `step(state, action, rng, params) -> (MarketState, Observation, reward)`.
- `step` must be a pure function of its arguments; planners call it on sampled states.
- Policies see only `Observation`. `Observation.trades` lists other participants'
  large trades (side, contracts, and wallet features: fresh wallet, age,
  category share, longshot record); the trader type stays hidden. `MarketState.flow_types` holds
  the true types for evaluation. `score` is the insider log-likelihood ratio of
  those trades, kept as a one-number summary.
- A learned wallet-feature model plugs into `BeliefFilter(flow_loglik=...)` (or
  `ParticleFilter`), a
  function `(obs, params) -> log P(trades | outcome, insider)` as a 2x2 array.
  The default, `market.flow.flow_loglik`, is exact for the simulator.
- Large trades are a sample of the flow, not an extra price driver: the price
  equation is unchanged, and `insider_drift` is the net impact of informed flow.
- Efficient price (`MarketParams.efficient_price`, default on): the price noise stands
  for public information the agent does not see, so it drifts toward the outcome by
  `noise_sd^2 / 2` per step. Without an insider the price is then the exact posterior
  and the filter's P(YES) equals it, so there is no edge from watching prices or news.
  With pure noise (`efficient_price=False`, the model before this change; also
  `--random-walk-noise` in `experiments.evaluate`), the price wandered away from the
  posterior given news and both QMDP agents earned +0.42 per calibrated market with no
  insider present, an artifact of the simulator.
- Fills happen at the post-impact price. Filling at the pre-impact price lets a
  policy profit from its own impact.
- The filters and QMDP use the stub's dynamics. If the simulator's dynamics change,
  `agent.belief.observation_loglik` and `QMDPSolver._expected_value` must change with them.
- Budget: `MarketParams.budget` (default 6, equal to `max_position`) is the starting
  cash. A trade is shrunk until we can pay out either way (`cash >= 0` and
  `cash + position >= 0`). `Observation.cash` reports it. QMDP plans without it; the
  budget only binds after losses.

## Policies and filters

- Buy-and-hold, as in the proposal: from the opening price p0, buy YES if p0 >= 0.5
  and NO otherwise, spending `fraction` (default 0.5) of the budget, and hold to
  resolution. At p0 = 0.7 with a budget of 6 that is 4 YES contracts.
- `ParticleFilter` is a bootstrap filter over (outcome, insider active) with the wallet
  type summed out inside the flow likelihood, resampled systematically when the effective
  sample size falls below half. Since the hidden pair has only four values,
  `BeliefFilter` computes the same posterior exactly; tests check that the two agree
  (mean gap under 0.02 with 4000 particles). The particle filter is the one to extend
  when the hidden state grows. Because the outcome never changes, resampling could lose
  one outcome entirely; a floor keeps at least 0.1% of particles on each.
- `QMDPPolicy(params, solver, particles=N)` uses the particle filter instead of the
  exact one.

## Current results (toy simulator, uncalibrated, 1000 markets)

| Policy | Mean return ($) | Sharpe | Adverse-sel. loss | Trades | Insider markets (625) | No insider (375) |
|---|---|---|---|---|---|---|
| buy-and-hold | -0.12 ± 0.06 | -0.06 | 0.00 | 1.0 | -0.19 ± 0.08 | +0.01 ± 0.10 |
| QMDP, insider-blind | +0.06 ± 0.01 | 0.25 | 0.04 | 7.6 | +0.09 ± 0.01 | +0.00 ± 0.01 |
| QMDP | +0.77 ± 0.04 | 0.60 | 0.05 | 13.7 | +1.20 ± 0.05 | +0.05 ± 0.06 |
| QMDP, particle filter (2000) | +0.78 ± 0.04 | 0.61 | 0.06 | 13.8 | +1.21 ± 0.05 | +0.05 ± 0.06 |
| oracle | +2.50 ± 0.03 | 2.56 | 0.00 | 5.6 | +2.54 ± 0.04 | +2.44 ± 0.05 |

The insider-aware filter flags 96% of insiders, with a median delay of 2 steps
and 28 steps of lead before resolution. 29% of insider-free markets are
flagged at least once (1.3% of steps) at a 0.5 threshold. The particle filter's
detection numbers match to within a percentage point.

These numbers come from a simulator whose dynamics and wallet profiles the
agent knows exactly, with placeholder parameters that have not yet been fit to
Polymarket data; they are an upper bound on what to expect from a calibrated
one.

## Calibration

`python -m polymarket.calibrate` fits the simulator to the 11 downloaded markets and writes
`market/calibrated.json` (committed; `market.calibration.calibrated_params()` loads it).
One step is one hour, one simulator contract is 1,000 real contracts, and a large trade is
a taker order of at least 2,000 contracts. The method is in the module docstring.

Efficient-price check: an efficient price must drift toward the outcome by half its
variance. Quiet hours imply 0.0017 / hour; we measure 0.0002 ± 0.0007, 2.2 standard
errors lower. We match the variance and accept the implied drift (`efficient_drift` in
calibrated.json).

| Parameter | Value | From |
|---|---|---|
| `noise_sd` | 0.054 / hour | quiet-hour log-odds variance, Roll-corrected, minus the news share |
| `news_mean`, `news_weight` | 0.010, 0.021 | drift toward the outcome in quiet hours (0.0002 ± 0.0007 / hour: not significant; `news_mean` < 0.028 at 95%) |
| `insider_drift` | 0.025 / hour | median over 8 incidents of drift from first flagged fill to reveal, minus the quiet-hour drift |
| `impact` | 0.00065 / sim contract | median OLS slope of hourly log-odds on net taker flow |
| uninformed large orders | 3.3 / hour | median over markets, last 72 h before the market's end |
| `insider_rate` | 0.79 / hour | flagged-wallet large orders on the winning side in the window |
| `copy_follow_rate` | 0.29 / hour | other wallets' winning-side minus losing-side large orders in the window |
| trade sizes | median ~5.6k (uninformed), ~7.7k (insider) contracts | lognormal fits |

Design choices, not estimates: a 72-hour horizon; `onset_rate` set so half of simulated
markets have an insider by the end; copy-bots as 1/7 of uninformed flow. Wallet
features come from the observation model below.

Findings that shaped the method:
- Use a contract threshold, not USD. $1k buys ten times more contracts on a longshot than
  on a favourite, so USD-large orders lean 90/10 toward the favourite; contract-large
  orders split about 50/50 at every price, as the simulator assumes.
- Activity surges near resolution with or without insiders (Mamdani: 9 to 49 large orders
  an hour; Super Bowl: 0.1 to 101). Inside insider windows both sides surge about 5x, so
  the follower rate is measured as same-side minus opposite-side flow. The simulator's
  uninformed rate is constant, so a filter replayed on real markets will need a
  time-varying rate to avoid reading the surge as an insider.
- In three incidents the price hit 0.95+ hours before the documented announcement, so the
  reveal is the earlier of the two.
- Many flagged wallets traded with limit orders (taker on 6-30% of fills for some), so
  insider orders are counted in either role.

## Wallet observation model

`python -m polymarket.history` scans each large trader's activity across every market
(about 11 GB of `trades.parquet` columns over HTTP; resumable). `python -m
polymarket.observation` then fits P(wallet features | retail / insider / copy-bot) and
writes `market/wallet_profiles.json`, which `calibrated_params()` picks up.

Features (`market/flow.py`), all computed from the wallet's trades in *other* markets
before the order, so an insider's winning bet never feeds its own features:

- **fresh**: no earlier trades anywhere else. The dataset has no funding source, so this
  stands in for the proposal's "funding source" feature.
- for wallets that are not fresh: **age** (days since first trade elsewhere),
  **category share** (smoothed share of earlier markets in this market's category, from
  keyword rules in `polymarket/categories.py`), and **longshot record** (resolved bets
  bought below 20c: whether any, how many, smoothed win rate).

Weak labels: flagged wallets' winning-side orders before the reveal are insiders,
weighted by flag confidence; wallets that place a same-side order within 60 s of the
same other wallet at least 3 times are copy-bots; everyone else is treated as retail.
Each wallet counts once per market. 35,073 large orders from 9,816 wallets; 195 insider
orders from 19 wallets; 146 copy-bot wallets.

| Type | Median size | Fresh | Median age | Category share | Has longshots | Win rate |
|---|---|---|---|---|---|---|
| retail | 6.2k | 10% | 63 d | 0.34 | 87% | 0.11 |
| insider | 14.0k | 48% | 4 d | 0.75 | 56% | 0.31 |
| copy-bot | 6.3k | 2% | 141 d | 0.31 | 93% | 0.11 |

Leave-one-incident-out AUC for telling flagged orders from other large orders in the same
market: median 0.94 (0.63 for Google/AlphaRaccoon, an established wallet; 0.84-0.98 for
the rest).

Semi-supervised EM was tried and dropped: on simulated data its likelihood fell as it
iterated and it put 2.6-4x too many orders in the insider type.

## Calibrated results (300 markets, fitted wallet profiles)

| Policy | Mean return ($) | Sharpe | Adverse-sel. loss | Trades | Insider markets (151) | No insider (149) |
|---|---|---|---|---|---|---|
| buy-and-hold | -0.06 ± 0.12 | -0.03 | 0.00 | 1.0 | -0.15 ± 0.17 | +0.04 ± 0.16 |
| QMDP, insider-blind | -0.07 ± 0.02 | -0.23 | 0.29 | 4.4 | -0.15 ± 0.03 | +0.01 ± 0.01 |
| QMDP | +1.29 ± 0.12 | 0.62 | 0.12 | 18.2 | +2.43 ± 0.09 | +0.13 ± 0.18 |
| QMDP, particle filter (2000) | +1.26 ± 0.13 | 0.55 | 0.15 | 18.1 | +2.33 ± 0.10 | +0.17 ± 0.21 |
| oracle | +2.65 ± 0.06 | 2.69 | 0.00 | 2.4 | +2.65 ± 0.08 | +2.64 ± 0.08 |

Nothing earns a significant return in markets without an insider, as it should with an
efficient price. In insider markets the insider-aware agent makes +2.43, 92% of the
oracle; the blind agent loses a little by trading against the insider's push.

The filter flags 95% of insiders with a median delay of 2 hours and 42.5 hours of lead;
12% of insider-free markets are flagged at least once (0.4% of hours); the particle
filter gives 95% and 11%. With trade size as the only wallet feature (measured before
the efficient-price change), false positives rose to 29% and the delay to 5 hours.

Caveats: the insider profile rests on 19 wallets from incidents notable enough to be
reported; one wallet's orders are treated as independent trades, so replaying real
markets will overcount repeat orders; and the uninformed rate should vary with time to
resolution before replay.

## POMCPOW

`agent/pomcpow.py` implements POMCPOW (Sunberg & Kochenderfer, 2018), the proposal's test
of whether planning ahead for uncertainty beats QMDP. The design is in the module
docstring:

- **Belief.** Each decision starts tree iterations from (outcome, insider) pairs drawn
  from the particle filter, plus the observed price, position and cash.
- **Generative model.** The tree uses `market.sim.step`, so our trades obey the position
  limit and budget.
- **Observations.** New observation nodes are added by progressive widening.
- **Particle weights.** Particles in a node are weighted by the filters' observation
  likelihood, a 2x2 table computed once per node. Since the hidden pair has only four
  values, a node's particle set is four weights.
- **Leaves.** Instead of random rollouts, each node carries an exact 2x2 belief and is
  valued at QMDP's value under that belief.

Settings: 500 iterations per decision, depth 3, UCB c = 1, widening k_o = 4 and
alpha_o = 0.5. They were tuned on seeds 0-65 (`results/calibrated_pomcpow/tuning.txt`) and
evaluated on fresh seeds 300-599, with QMDP run on the same seeds. A decision takes 0.3 s,
and the 300 markets run in parallel across processes.

| Calibrated, seeds 300-599 | Return | Sharpe | Adverse-sel. loss | Trades | Insider markets (153) | No insider (147) |
|---|---|---|---|---|---|---|
| QMDP | +1.33 ± 0.12 | 0.65 | 0.11 | 17.9 | +2.54 ± 0.09 | +0.07 ± 0.17 |
| QMDP, particle filter | +1.22 ± 0.14 | 0.52 | 0.11 | 18.2 | +2.54 ± 0.09 | -0.15 ± 0.21 |
| POMCPOW | +1.25 ± 0.12 | 0.58 | 0.57 | 39.6 | +2.43 ± 0.11 | +0.02 ± 0.18 |
| oracle | +2.64 ± 0.06 | 2.66 | 0.00 | 2.4 | +2.72 ± 0.08 | +2.55 ± 0.08 |

Paired difference in return on the same markets:

| POMCPOW minus | All markets | Insider markets | No insider |
|---|---|---|---|
| QMDP (calibrated) | -0.08 ± 0.10 | -0.10 ± 0.05 | -0.05 ± 0.21 |
| QMDP, particle filter (calibrated) | +0.03 ± 0.12 | -0.10 ± 0.05 | +0.16 ± 0.25 |
| QMDP (toy, seeds 300-599) | -0.26 ± 0.08 | -0.22 ± 0.09 | -0.34 ± 0.16 |

Detection is the same for all three, since they share the filter's belief. The full
tables are in `results/calibrated_pomcpow/` and `results/toy_pomcpow/`.

**POMCPOW does not beat QMDP here.** It roughly ties on the calibrated simulator and loses
on the toy one. Three reasons:

1. **There is nothing to learn by acting.** Our trades do not change what we observe,
   apart from our own price impact, which the filter subtracts. QMDP's known weakness is
   that it never takes an action just to gather information, but in this problem no
   action gathers information, so the weakness never bites. The extra lookahead mostly
   re-estimates by sampling what QMDP computes exactly.
2. **Sampling noise makes it trade at random.** With an efficient price most trades are
   worth about the same as holding, differing by cents. POMCPOW's sampled values are
   noisy at that scale, so it picks among near-ties at random: 40 trades per market
   against QMDP's 18.
   - In the toy simulator, impact is 30 times larger than in the calibrated one, so the
     extra trades cost money: -0.34 in insider-free markets.
   - In the calibrated simulator, impact is tiny and the extra trades are nearly free.
   - They also put POMCPOW on the wrong side of an active insider more often
     (adverse-selection loss 0.57 against 0.11).
3. **Fixes reduced the noise but did not overcome it** (`tuning.txt`).
   - Valuing leaves under the node's belief instead of the sampled outcome helped.
   - So did wider observation widening (about 20 children per action instead of 5).
     The common setting k_o = 2, alpha_o = 0.25 lost 0.4-0.5 per market to QMDP.
   - More iterations, deeper trees, QMDP-initialised action values, and requiring a
     trade to beat holding by 1-2 standard errors did not help.

What would make POMCPOW worth it: insiders who stop trading, information you can only
get by trading (e.g. probing liquidity), or a coarser action set where values separate.

## Real-trade replay

```
python -m polymarket.replay     # fits market/flow_clock.json and market/price_noise.json
python -m experiments.replay    # -> results/replay/{summary.txt, metrics.json, incidents.png}
```

The frozen agent (exact filter or particle filter, QMDP) is run hour by hour on the real
trades of the 8 incidents and 3 control markets (Mamdani, December Fed cut, Super Bowl),
over the last 24, 72 and 168 hours before the reveal. `polymarket/replay.py` turns trades
into observations: the hourly volume-weighted price (VWAP), and every taker order of at
least LARGE_CONTRACTS with point-in-time wallet features (history before the order,
longshot record only from markets already resolved). A wallet's repeat orders on the same
side in the same hour are merged. News is off. Our trades fill at the observed price plus
our impact and do not move later prices; positions settle at the outcome at the reveal.

Real markets differ from the simulator in ways the filter has to model:

- **Order flow is burstier than Poisson.** The uninformed rate is a point-in-time level
  (trailing 168 h, shrunk to the calibrated rate) times a multiplier by hours to the
  scheduled close (x0.04 a month out, x1 at 3-7 days, x2.7 at 1-3 days, x4.5 in the last
  day); the flow likelihood scores only each hour's side and wallet mix, not the count;
  retail's fresh-wallet share is the market's trailing share; and each order's
  wallet-feature log-likelihood ratio is capped at 1 and the hour's flow evidence weighted
  by 0.5 (the least tempering under which no control is flagged in more than 5% of its
  last 168 h; chosen on the controls only).
- **Price moves are heavy-tailed and bounce.** Hourly moves are Student-t with 1.2 degrees
  of freedom and a scale of 0.019 log-odds (fitted on traded hours without an insider;
  4-sd moves are 100-300x more common than a Gaussian allows), and the last fill bounces
  between bid and ask (lag-1 autocorrelation down to -0.37), hence the VWAP.
- **Insiders move prices in jumps, not a steady drift.** Under the heavy-tailed model the
  typical insider-window hour barely moves (median location +0.001 log-odds over the
  incidents, half negative); the calibrated steady drift (0.025 / hour) is the average of
  a few jumps. The filter therefore models an active insider as a mixture: each hour is a
  quiet move with probability 0.37 and otherwise a move ~ N(0.056, 0.20) toward the
  outcome (fitted on the other incidents' windows). The planner gets the expected move,
  0.035 / hour, as its insider drift.

The first version used the simulator's Gaussian price model with the steady drift. Under
the insider hypothesis a price move then counts 16x as evidence about the outcome, and at
longshot prices one tick is 2-7 model standard deviations, so every tick flipped which side
the agent thought the insider was on: it bought after up-ticks and sold after down-ticks
(adverse-selection loss 138 summed over incidents). Heavy tails alone left the whipsaw on
small moves; replacing the drift with its robust estimate (about 0) left the order flow to
do all the work, and it cannot: the Mamdani control was flagged 64% of the time. The jump
model fixes both.

Leakage rules (enforced in `polymarket/replay.py`, listed in its docstring): the clock
counts down to the scheduled close (`SCHEDULED_CLOSE` in `polymarket/selection.py`), never
the reveal; observations before the reveal do not depend on it (tested); the outcome is
used only to settle; wallet profiles, insider rates, the price-noise model, the insider
jumps and the clock are refit without the replayed market; the threshold stays at 0.5;
tempering is chosen on the controls. Not held out: the base parameters were fitted on
pre-onset hours of all markets, and the design above was settled while looking at these
markets, so they are a development set. Only step 6's markets are a clean test.

Detection, exact filter, last 168 h (flag: P(insider) > 0.5):

| Incident | Onset to reveal | Pre-onset hours | Flagged pre-onset | Onset to first flag | Flag to reveal |
|---|---|---|---|---|---|
| 916440 Maduro out by Jan 31 | 78 h | 90 | 1% | 0 h | 78 h |
| 560868 Machado Nobel | 10 h | 158 | 0% | not flagged | |
| 532742 Israel strikes Iran | 33 h | 135 | 33% | 0 h | 33 h |
| 554010 US strikes Iran (June) | 9 h | 37 | 84% | 0 h | 9 h |
| 635246 d4vd top search | 133 h | 35 | 0% | 46 h | 87 h |
| 1198423 US strikes Iran by Feb 28 | 57 h | 111 | 15% | 0 h | 57 h |
| 1419011 Axiom accused | 59 h | 9 | 33% | 0 h | 59 h |
| 1706788 US-Iran ceasefire | 12 h | 156 | 84% | 0 h | 12 h |

Controls are flagged in 0%, 1% and 0% of their last 168 hours (they chose the flow
tempering, so this is not an out-of-sample false-alarm rate). Seven of eight incidents are
flagged after the onset; Machado (a 10-hour window at 1c) is missed. Pre-onset flags are
ambiguous in incidents: the onset is the first trade by a publicly flagged wallet, and
earlier informed trading by unflagged wallets is possible, so only the controls measure
false alarms. Maduro and d4vd are the clean early flags (78 h and 87 h before the reveal).
The particle filter gives the same picture.

Returns, last 168 h (mean over incidents): QMDP +3.82, insider-blind QMDP +3.23,
buy-and-hold -2.07, and spending the budget on YES at the window start +5.03. All eight
incidents resolved YES from low prices, so backing YES wins by construction; the
comparison that means something is aware against blind on the same markets. QMDP's
adverse-selection loss fell from 138 to 66 (summed over incidents) and its trades roughly
halved. The remaining sells against the insider (Maduro, d4vd, Axiom) come from QMDP itself:
it assumes the outcome is revealed next step, so selling now looks nearly free in the YES
case ("rebuy later") and saves money in the NO case, and at a 1-5c price the NO side keeps
most of the prior even with an insider detected.

Caveats: eight incidents and three controls are case studies; the incident labels are
publicly flagged wallets; the module expects one row per fill with the taker's wallet
and side (as in the Hugging Face data), so the step 6 Data API loader must map its trades
onto that maker/taker convention before reusing it; and the held-out midterm and
Jensen Huang test must use the frozen settings (`LLR_CAP_FROZEN`, `FLOW_WEIGHT_FROZEN`,
`market/price_noise.json`, `market/flow_clock.json`) unchanged.
