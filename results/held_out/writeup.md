# Held-out test (step 6): results

The frozen agent (git tag `frozen-v1`, `experiments.replay.FrozenModel`, LLR cap 1.0, flow
weight 0.5, flag at P(insider) > 0.5, POMCPOW 500 iterations) was run on markets after the
training data ends (2026-10-04). Nothing was refit: `git diff frozen-v1` touches no model
file. Markets, reveals and scheduled closes were committed in `cb20401` ("Pre-register
held-out markets") before any test trade was downloaded. Full tables:
`results/held_out/summary.txt`; numbers: `metrics.json`; belief traces: `incidents.png`
(Jensen Huang; `er.figure` titles the unlabeled board market "control"), `midterms.png`
(pre-registered reveal) and `midterms_at_close.png`. Rerun: `python -m experiments.held_out run`.

Setup checks: `pytest` passes (83 tests, 82 + one for the API parser), and the dev replay
reproduces `results/replay/summary.txt` byte for byte. On the dev market 916440 (Maduro) the API
loader matches the Hugging Face copy: the same 794 large taker orders, total contracts within 1,
hourly VWAP within 2e-6, the same onset. The detection row also matches (78 h, 90, yes, 0, 78). The pre-onset share is 3% against 1%, because the
dev table refits without the market (`results/held_out/validation_maduro.txt`).

## Jensen Huang rejoins NVIDIA by Nov 30 (headline)

Timeline (UTC): the 5 Nov 16 wallets were funded and began buying YES at 1.5-4c from Nov 16
17:00. Trump's statement was at Nov 23 02:54. The 11 Nov 23 wallets were funded from 03:49 and
began buying at 05:17. NVIDIA announced at 13:55. The price was 0.02-0.08 all week.

**The pre-registered onset rule does not fit this incident.** It is copied from
`calibrate.prepare`: flagged wallets that *end up* net long the winner by at least 2,000
contracts. The Nov 16 wallets sold at about 0.99 right after the announcement (14:07-14:55),
so over the whole market they are flat, and the rule takes the Nov 23 cluster: onset Nov 23
05:00, *after* the statement. Reported both ways. The post-hoc variant counts the net
position at the reveal, which gives onset Nov 16 17:00. The agent's inputs are identical in every variant; only the scoring
(onset) and the episode end (reveal) differ.

Detection, exact filter, last 168 h (the particle filter agrees to within 2 points):

| Variant | Onset | Flag after onset, before reveal | Onset → first flag | Lead vs statement | Lead vs announcement | Pre-onset hours flagged |
|---|---|---|---|---|---|---|
| **Reveal = statement, pre-registered onset (headline)** | Nov 23 05:00 (after reveal) | n/a: no post-onset hour | n/a | n/a | n/a | 95% of 168 h |
| Reveal = announcement, pre-registered onset | Nov 23 05:00 | yes | 0 h | -2 h | 9 h | 81% of 160 h |
| Reveal = statement, post-hoc onset | Nov 16 17:00 | yes | 0 h | **154 h** | 165 h | 40% of 15 h |
| Reveal = announcement, post-hoc onset | Nov 16 17:00 | yes | 10 h | 144 h | 155 h | 0% of 4 h |

In plain words, the filter went above 0.5 within hours of the Nov 16 cluster's first buys and stayed
there (max P 1.00) for most of the week before the statement. Under the pre-registered rule those hours count as "pre-onset", i.e. false alarms,
because that rule only recognises the later cluster. In the 24 h and 72 h windows the filter
restarts from a blank belief closer to the reveal. There it first flags Nov 22 20:00, 7 h
before the statement, after an *unflagged* wallet sold about 94,000 YES contracts.
The short-window losses below do not come from that flag. Tracing the 24 h run hour by
hour (corrected after a first reading), aware QMDP buys NO from 03:00, when P(insider) is
about 0.01, and holds once the flag rises. Far from the close QMDP's action values are
nearly tied: the edge over holding is about $0.0001 when nothing is flagged, so plain
argmax trades on noise. The blank start and the near-tie trading are what the post-hoc
v2 policies address (`results/held_out_v2/`).

Returns ($; 1 contract = 1,000 real contracts), reveal = statement:

| Window | B&H | YES ref | QMDP blind | QMDP | QMDP (PF) | POMCPOW |
|---|---|---|---|---|---|---|
| 168 h | -2.80 | +5.60 | +5.55 | **+5.73** | +5.73 | +5.50 |
| 72 h | -2.96 | +5.93 | +5.93 | -5.91 | -5.91 | -0.03 |
| 24 h | -2.95 | +5.90 | +5.89 | -5.89 | -5.89 | -2.95 |

With reveal = announcement, the 168 h returns are QMDP +5.54, blind +5.66, POMCPOW +5.64; at 72 h QMDP
+2.81; at 24 h QMDP -0.05. The hold-margin variants never trade. Adverse-selection loss
(trading against the insider after the onset, 168 h) is 0 for every policy under the
pre-registered onset. Under the post-hoc onset with reveal = announcement it is 11.57 for QMDP and 20.52 for POMCPOW
(5.82 for POMCPOW with reveal = statement), from NO positions held after the onset.

The board market ("resignation or removal by Nov 13") has no labelled wallets. It has a 13 h window,
2 large orders, flagged 31% of hours (max P 0.91) and no trades by any policy.

## 2026 midterms (exploratory; no labels; never tuned on)

61 pre-registered markets. **False-alarm rate** (share of hours with P(insider) > 0.5, exact
filter, last 168 h):

| Reveal rule | Markets with a window | Market-hours | Flagged | Markets > 5% | Markets > 25% |
|---|---|---|---|---|---|
| Pre-registered (price reaches 0.95 toward the outcome) | 44 of 61 | 6,870 | **4.1%** | 9 | 2 |
| Post-hoc: scheduled close (last week before polls close) | 51 of 61 | 7,934 | **5.8%** | 8 | 4 |

The dev controls were flagged in 0-1% of hours, so on markets we never tuned on the rate is about
4-6 times higher. It is concentrated in a few markets: Balance of Power R/R (38% / 75%),
Republicans control the House (35% / 19%), Democrats control the House (5% / 35%), Florida
Senate R (51% at close), Minnesota Senate D (31% at close). The pre-registered rule fires
at launch for most California longshots, which then have little or no window, and it runs
past poll closing into election night for the competitive races. Hence the post-hoc
at-close variant, which is the cleaner false-alarm measure.

**What false alarms cost: aware vs insider-blind**, mean return per market:

| Window | Rule | B&H | QMDP blind | QMDP | QMDP (PF) | POMCPOW |
|---|---|---|---|---|---|---|
| 168 h | pre-registered (n=44) | -0.08 | -0.62 | -0.14 | -0.17 | -0.15 |
| 168 h | at close (n=51) | -0.01 | -0.56 | -0.27 | -0.24 | -0.20 |
| 72 h | pre-registered (n=44) | +0.07 | -0.07 | +0.32 | +0.38 | +0.31 |
| 24 h | pre-registered (n=44) | +0.26 | -0.48 | -0.17 | -0.20 | -0.21 |

The aware agent loses less than the blind one in every window: the false alarms did not cost money
against the blind baseline. Neither QMDP beats buy-and-hold over 168 h.

**Candidates** are flags followed within 24 h by a move of at least 0.15 toward the eventual
winner. Under the at-close rule there are 7. Every one falls within about 30 h of polls
closing, so the move came on election night, from public returns:
- Balance of Power D/D, Nov 3 01:00
- Florida governor R and D, Nov 3 21:00-22:00
- Iowa Senate D and R, Nov 4 00:00
- Texas Senate D, Nov 3 23:00
- Republicans control the Senate, Nov 4 00:00

Under the pre-registered rule, the only candidate well before election day is Eric Swalwell
(CA governor), Apr 10, p = 0.38. None should be called a detection.

## Caveats

- **One labelled incident**, and its result depends on how the onset is defined (above).
  The pre-registered headline gives no post-onset hour before the reveal. The post-hoc
  onset gives a flag in the onset hour, 154 h before the statement.
- **The labels are one analyst's.** All 16 wallets come from Bubblemaps' thread. The WSJ
  story cites Bubblemaps, so every label is `single_source`. Bubblemaps found no on-chain
  link between the wallets.
- **Trump's statement is a public-information confound.** The 11 Nov 23 wallets were
  funded after it. So were their trades, so as insiders they are counted only against the
  announcement.
- **Maker/taker.** Data API v2 `/v2/trades` serves each fill once, on its taker side
  (`taker_only=true`). The replay sees taker orders only, as in development. The onset
  uses the flagged wallets' own feeds (`taker_only=false`, both roles). The API rows merge
  one taker order's fills per transaction, so the API has fewer rows than the Hugging
  Face copy; orders and contracts are unchanged.
- **Wallet histories** combine the Hugging Face scan (before 2026-10-04) with the API
  (after it). 42 of 3,526 high-frequency wallets hit the 50,000-fill page cap after
  2026-10-03, so their later markets may be missing. No flagged wallet is affected.
- **Changes made after seeing test data.** None to the loader or the model. Added as
  reporting only, all labelled post-hoc:
  - the net-at-reveal onset;
  - the at-close midterm reveal;
  - splitting candidates by poll closing;
  - one figure filter fix.
- **No AP call times** were collected, so the pre-registered midterm reveal is the price
  rule alone.
- **Resolution times** for post-October markets come from gamma's `closedTime` rather
  than the last fill.
