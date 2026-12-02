# v2 policies: warm-up + hold margin (post-hoc)

**Not the headline result.** The frozen test (`results/held_out/`) is unchanged. v2 was
designed after we saw the held-out failures, so every number here is post-hoc.

## What failed and what v2 changes

The held-out test showed two failure points:

1. **Blank start.** The filter starts each window with no memory. In the Jensen Huang 24 h
   and 72 h windows it had forgotten the Nov 16 buying it had already flagged.
2. **Trading on near-ties.** Far from the close, QMDP's action values are nearly tied. The
   edge over holding is about $0.0001 when nothing is flagged and $0.003-0.016 when an
   insider is, and plain argmax trades on the noise. In the Jensen 24 h window, aware QMDP
   bought NO from the first hours with P(insider) about 0.01. The existing hold margin
   ($0.05) is so wide it never trades.

v2 makes two changes:

- **Warm-up.** The filter reads `V2_WARMUP` hours before the window without trading.
- **Hold margin.** The agent trades only when the best action beats holding by more than
  `V2_MARGIN`.

## How the settings were chosen

On the 11 dev markets only (`python -m experiments.v2_select`, `results/v2_selection/`), by a
rule fixed before running:

- The grid was warm-up {0, 72, 168, 336} h × margin {0, 0.001, 0.002, 0.003, 0.005, 0.01,
  0.02, 0.05}.
- A setting had to keep every dev control flagged in at most 5% of its last 168 h.
- Among those, the rule took the best mean aware return.

Chosen: **warm-up 72 h, margin $0.001**. Dev mean aware return went from +1.21 (frozen) to
+2.71.

- Almost all of the gain is the warm-up: +2.66 with no margin.
- The margin adds little and makes the dev controls slightly worse.

## Results

Dev replay (in-sample for v2: chosen on these markets), mean over the 8 incidents:

| Window | QMDP (frozen) | QMDP v2 |
|---|---|---|
| 24 h | +0.32 | +3.95 |
| 72 h | +1.24 | +3.90 |
| 168 h | +3.76 | +3.85 |

Held-out, post-hoc. Jensen Huang rejoin, reveal = statement / announcement:

| Window | QMDP (frozen) | QMDP v2 |
|---|---|---|
| 24 h | -5.89 / -0.05 | -2.96 / +2.91 |
| 72 h | -5.91 / +2.81 | -0.02 / +2.85 |
| 168 h | +5.73 / +5.54 | +5.55 / +5.66 |

- **Adverse-selection loss:** 0 for v2 in every Jensen variant. Frozen QMDP had 11.57, and
  POMCPOW up to 20.52.
- **Detection in the 72 h window:** with the post-hoc onset, v2 flags from the window's first
  hour, 73 h before the statement (frozen: 7 h).
- **Detection in the 24 h window:** unchanged. 72 h of warm-up does not reach back to the
  Nov 16 buying.

Midterms, mean return per market (pre-registered reveal; at-close reveal in brackets):

| Window | QMDP blind | QMDP (frozen) | QMDP v2 |
|---|---|---|---|
| 24 h | -0.48 (-0.49) | -0.17 (-0.10) | **+0.19 (+0.11)** |
| 72 h | -0.07 (-0.14) | **+0.32 (+0.10)** | -0.04 (-0.14) |
| 168 h | -0.62 (-0.56) | -0.14 (-0.27) | **-0.06 (-0.18)** |

The warm-up raises the midterm false-alarm rate slightly: 4.1% → 4.5% of market-hours, and
5.8% → 6.2% with the at-close reveal.

## Caveats

- **v2 blind never trades.** At this margin the insider-blind v2 agent never trades, so v2
  "aware vs blind" is aware vs doing nothing.
- **The midterms are mixed.** v2 is better at 24 h and 168 h and worse at 72 h.
- **A clean claim needs new markets.** It needs a test on markets not seen when v2 was
  designed: freeze v2 (`frozen-v2`), pre-register new incidents, run once.
