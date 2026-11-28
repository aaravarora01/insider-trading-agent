# Held-out test protocol (step 6)

The headline test runs the frozen agent on markets it has never seen: the Jensen
Huang / NVIDIA markets and the 2026 midterms. Both happened after our training data
ends (the Hugging Face dataset stops on 2026-10-04), so the split is by time. Every
choice below is fixed at the git tag `frozen-v1`, before any test trades are
downloaded. Anything not written here is decided the way the development replay
decides it (`experiments/replay.py`).

## 1. What is frozen

Use `experiments.replay.FrozenModel` (not `HeldOutModel`). It reads only committed
files and refits nothing:

| Piece | File / constant |
|---|---|
| Price dynamics, rates, impact, trade sizes, insider rate | `market/calibrated.json` |
| Wallet-feature profiles per trader type | `market/wallet_profiles.json` |
| Price-noise model (Student-t) and insider jumps | `market/price_noise.json` |
| Activity clock (uninformed rate by hours to close) | `market/flow_clock.json` |
| Flow tempering | `LLR_CAP_FROZEN = 1.0`, `FLOW_WEIGHT_FROZEN = 0.5` (`polymarket/replay.py`) |
| Flag threshold | P(insider) > 0.5 |
| Execution | limit orders only, `maker_fill_share = 0.5` |
| Windows | last 24, 72 and 168 hours before the reveal (168 h is the headline) |
| Policies | everything in `make_policies` (buy-and-hold, YES reference, insider-blind QMDP, QMDP with the exact and the particle filter, hold-margin variants, POMCPOW at 500 iterations) |

Do not change any of these after looking at test data. If the loader has a bug, fix
the loader only, rerun everything, and say so in the report. Anything that changes the
model gets its own commit and is reported as a post-hoc variant, never as the headline.

## 2. Markets, reveal times and scheduled closes

Fill in this section and commit it **before** downloading any trades. Use only market
metadata (gamma-api `public-search`: question, condition id, end date, volume) and
news timestamps.

**Jensen Huang** (insider incident; labels exist)

| Market | Condition id | Scheduled close (question deadline) | Reveal |
|---|---|---|---|
| Will Jensen Huang rejoin NVIDIA by November 30, 2026? | `0x6368d1c0daed920fb7cb4444636b605e8b02d700dfdf70bba2758a7c0c4054cb` | 2026-12-01T05:00Z (end of Nov 30 ET) | TODO: first public report of the return (UTC, with source) |
| Jensen Huang resignation or removal from the NVIDIA board by November 13? | TODO | 2026-11-14T05:00Z (end of Nov 13 ET) | TODO: first public report (UTC, with source) |

- Reveal = the earliest public report of the event. If Trump's public statement came
  before NVIDIA's announcement, the statement is the reveal. Trading after it is not
  insider trading, and counting it would flatter the agent. Also record the
  announcement time and report detection against both.
- Labels: the 16 wallets flagged by Bubblemaps / WSJ (5 funded Nov 16, 11 funded
  Nov 23). Add them to `polymarket/flagged_wallets.csv` with sources, addresses only
  and no personal names. They are used **only** to score (onset = their first large
  trade on the winning side, as in `polymarket.calibrate.onset_wallets`). They are
  never used to fit anything.

**2026 midterms** (exploratory; no insider labels)

- Selection rule: every Polymarket market on (a) control of the Senate and of the House, and
  (b) individual Senate and governor races, with a binary question, created before
  2026-10-01, and with at least $1M volume in the gamma metadata. List the chosen ids
  here before downloading trades. Do not add or drop markets after seeing their trades.
- Scheduled close: the last poll closing in that race's state on Nov 3, 2026, from the
  published poll-closing schedule (national control markets: 2026-11-04T06:00Z, when
  Alaska and Hawaii close).
- Reveal: the first hour the price reaches 0.95 toward the eventual outcome
  (`polymarket.replay.price_reveal`, the rule the control markets use), or the AP call
  if that comes first.

## 3. Loader (the only new code)

`polymarket/api.py` (new). It pulls trades from Data API v2,
`https://data-api.polymarket.com/v2/trades?conditionId=...`, with cursor pagination
via `next_cursor`. It writes them in the schema `polymarket.data.load_trades` returns, so
`build_market` and everything downstream run unchanged:

`time, block_number, maker, taker, token, taker_side (+1 YES / -1 NO), yes_price, contracts, usd_amount, taker_usd, maker_usd`

- **Maker/taker.** The API returns one wallet per row (`proxyWallet`, `side`,
  `outcome`, `size`, `price`, `timestamp`, `transactionHash`) and, as far as we
  know, no maker field. Work out from the docs, or by comparison, whether rows are the
  taker's side only.
- **Validate on a development market first.** Pull 916440 (Maduro) through the API
  and compare with the Hugging Face copy: the count and timing of large taker
  orders (`LARGE_CONTRACTS`), the hourly VWAP, and the replay detection table. They
  should match closely before any test market is touched. This uses no test data.
- **Wallet history.** For each wallet with a large order, pull `?user=` activity.
  Keep only activity before each order (`point_in_time_features` already
  enforces this when `time` is correct). Count longshot wins only from markets that
  resolved before the order. Assign categories with `polymarket.categories`. Our
  11 GB history scan ends 2026-10-04, so the API is the only source after that.
- Hourly prices are the VWAP of all fills (already done by `build_market`).

## 4. Run

```python
from polymarket import replay as rp
from experiments import replay as er
rp.LLR_CAP, rp.FLOW_WEIGHT = rp.LLR_CAP_FROZEN, rp.FLOW_WEIGHT_FROZEN
er.POMCPOW_ITERATIONS = 500
er.POLICIES = er.POLICIES + ("POMCPOW",)
results = er.replay_all(test_markets, er.FrozenModel())
```

Write the output to `results/held_out/` (`summary.txt`, `metrics.json`, figure).

## 5. What to report

- **Jensen Huang** (headline):
  - Was an insider flagged before the reveal, and how many hours after the onset?
  - How many hours did the flag lead the reveal, measured against both the statement and the announcement?
  - How much of the pre-onset window was flagged?
  - Returns of QMDP vs insider-blind QMDP vs buy-and-hold vs the YES reference, and the adverse-selection loss.
- **Midterms** (exploratory):
  - The share of hours flagged per market. This is the false-alarm rate on markets with no known insider.
  - Returns of aware vs blind, which shows what false alarms cost.
  - Any market where a flag came before a large move toward the eventual winner. Report these as candidates, not as detections.
- **Caveats**: one incident; the labels are public reports; the Trump statement confound; the API's maker/taker mapping.
