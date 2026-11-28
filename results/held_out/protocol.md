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
| Will Jensen Huang rejoin NVIDIA by November 30, 2026? | `0x6368d1c0daed920fb7cb4444636b605e8b02d700dfdf70bba2758a7c0c4054cb` | 2026-12-01T05:00Z (end of Nov 30 ET) | **2026-11-23T02:54Z**: Trump's Truth Social post urging reinstatement ([TrumpAlert archive via CryptoSlate](https://cryptoslate.com/16-polymarket-wallets-turn-20000-into-350000-before-jensen-huangs-shock-nvidia-return/), [WaPo](https://www.washingtonpost.com/technology/2026/11/23/trump-urges-nvidia-reinstate-jensen-huang-calling-him-best-thing-us/)). Announcement: 2026-11-23T13:55Z ([NVIDIA 8-K / press release](https://www.sec.gov/Archives/edgar/data/0001045810/000104581026000090/nov23pressrelease.htm)). Headline uses 02:54Z. |
| Jensen Huang announced resignation or removal from NVIDIA board by November 13, 2026? | `0x15ef3cd0bc668042080583d30495835413ed6fb1175bb7d820040152db496e9b` | 2026-11-14T05:00Z (end of Nov 13 ET) | TODO: exact time. NVIDIA release dated Nov 12, before 14:03Z ([AppleInsider, 09:03 ET](https://appleinsider.com/articles/26/11/12/nvidia-ceo-jensen-huang-resigns-in-disgrace), [NVIDIA](https://nvidianews.nvidia.com/news/nvidia-announces-ceo-transition)); a WSJ report that the board was preparing removal came earlier. Market created 2026-11-12T00:13Z, $14k volume. |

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

### Pre-registered choices (filled in 2026-11-28, before any test trade was downloaded)

**Jensen Huang labels.** All 16 wallets come from Bubblemaps' thread
(<https://x.com/bubblemaps/status/2124916787762311285> lists the 5 funded Nov 16,
<https://x.com/bubblemaps/status/2124916971544162472> the 11 funded Nov 23). They are in
`polymarket/flagged_wallets.csv` (incident `jensen_huang_2026`), addresses only. Every
one is `single_source`: the WSJ story cites Bubblemaps' data, so it is not an
independent report. `market_ids` lists the Nov 30 and Dec 31 rejoin markets (the
condition ids). From the public reports alone (no trades), the Nov 23 cluster was funded
03:49-10:44 UTC, *after* Trump's 02:54 UTC statement, so only the Nov 16 cluster can
trade before the headline reveal.

**Board market.** No wallet is flagged in it, so it is reported like a midterm (share of
hours flagged), not scored for detection. Reveal: NVIDIA's release, GlobeNewswire
08:48 ET = 2026-11-12T13:48Z (EDGAR 8-K accepted 08:52:41 ET), or the first hour the
price reaches 0.95 on the winning side if earlier. The WSJ report of late Nov 11 that the
board was *preparing* removal came before the market was created (00:13Z Nov 12).

**Midterms: the list is final** (61 markets, `results/held_out/midterm_markets.csv`,
which also records gamma ids, event, volume, creation time and outcome).

- Interpretation of the rule: every market (each is binary Yes/No) in a 2026
  general-election event on Senate control, House control or the combined Balance of
  Power outcomes, or on an individual Senate or governor race (party-winner and
  candidate-winner markets alike), created before 2026-10-01, gamma volume >= $1M.
  Included: "Balance of Power: Other"; "an independent wins Nebraska Senate"; the Ohio
  and Florida Senate specials (held Nov 3). Excluded: primaries, nominees, seat counts,
  margins, House districts, majority leader, combination "Build Your Map" and
  conditional markets (also created after the cutoff).
- Scheduled close: the last poll closing in the race's state on Nov 3 (ET = UTC-5),
  from <https://www.270towin.com/poll-closing-times>,
  <https://www.cbsnews.com/news/when-polls-open-close-2026-midterm-elections/> and
  <https://midtermresultslive.com/poll-closing-times/>; split-zone states use the later
  zone; national markets 2026-11-04T06:00Z.
- Reveal: AP call times were not collected, so the reveal is the price rule alone (first
  hour at 0.95 toward the eventual outcome; `polymarket.replay.price_reveal`).

| # | Question | Condition id | Volume ($M) | Scheduled close |
|---|---|---|---|---|
| 1 | Will Mary Peltola win the Alaska Senate race in 2026? | `0x19d2ff72e389d190c183e6b114817301d29eba651d67d75a38ee201a05188fd9` | 6.32 | 2026-11-04T06:00Z |
| 2 | Will Dan Sullivan win the Alaska Senate race in 2026? | `0x741bb46008b72234857c5118c8365ab3c2f69dbf28b30b59de04f173b8a778de` | 3.77 | 2026-11-04T06:00Z |
| 3 | 2026 Balance of Power: R Senate, R House | `0xc5eae79d1ffe716572353962eb926b1e3964c500a4880a7a94f58408218ee76b` | 26.23 | 2026-11-04T06:00Z |
| 4 | 2026 Balance of Power: D Senate, D House | `0x16c63b7cc37f012b9f59ee164ec03877914c701d06d48291ae8d6fc08a088b0d` | 20.26 | 2026-11-04T06:00Z |
| 5 | 2026 Balance of Power: D Senate, R House | `0x0808de4f0cfd47947f2d1be51f9a9c52ea0fec76f73a75cfbe79ddec98d8a908` | 11.88 | 2026-11-04T06:00Z |
| 6 | 2026 Balance of Power: R Senate, D House | `0x998bc71817b2d76921d1999ce0f3431cfd5945583667a371280ca2b430b0c06e` | 10.58 | 2026-11-04T06:00Z |
| 7 | 2026 Balance of Power: Other | `0x7987a821b8032824f1805ee39eb5dfb8f64603e4e9e673259eb76f82b439fd3d` | 6.80 | 2026-11-04T06:00Z |
| 8 | Will Steve Hilton win the California Governor Election in 2026? | `0x119b6b3b744ac3239c7a71100165d254234eaecea401abde5a3d303bef21d19e` | 4.94 | 2026-11-04T04:00Z |
| 9 | Will Tom Steyer win the California Governor Election in 2026? | `0x8d62f20324e9e7f1a3c663ab6aac9a2f6e7adb96c6a69ac2cea7e08a71a7f2ef` | 4.92 | 2026-11-04T04:00Z |
| 10 | Will Xavier Becerra win the California Governor Election in 2026? | `0xa5d79e71e66c9fe122f8b8b3ca6ab7a0e3048bd8508f130746944e92ed79ddf3` | 3.50 | 2026-11-04T04:00Z |
| 11 | Will Alex Padilla win the California Governor Election in 2026? | `0x433587daba653f972f1bf49d41712ff02a0e73196c3a498a1e9d8e80c6587861` | 2.00 | 2026-11-04T04:00Z |
| 12 | Will Chad Bianco win the California Governor Election in 2026? | `0x1a5b898bbfa1e697c19afeef356d9c1a6ecb95d2493c31524d3c75f16f782c3e` | 1.96 | 2026-11-04T04:00Z |
| 13 | Will Kyle Langford win the California Governor Election in 2026? | `0x0a46731134b06c151d4f939bec58e07d784ed50ed214141286fd8bc9561608a3` | 1.83 | 2026-11-04T04:00Z |
| 14 | Will Rick Caruso win the California Governor Election in 2026? | `0x046941ddc09a5420aae85108b94bec3e1d7a3290b4144346cfc37e125282f958` | 1.80 | 2026-11-04T04:00Z |
| 15 | Will Nicole Shanahan win the California Governor Election in 2026? | `0x5ff8465273252fdc32d12e91305d51133b87b5878464477141e2e6ca61b133e7` | 1.78 | 2026-11-04T04:00Z |
| 16 | Will Katie Porter win the California Governor Election in 2026? | `0x11375fe1cf6665bbdee0cba5c2d48be1dedafab87841bd2eb8bc778c0402f457` | 1.77 | 2026-11-04T04:00Z |
| 17 | Will Betty Yee win the California Governor Election in 2026? | `0x43cf1b93d1b5420b158346f0e6e2993432014c4c09a213a1240fa7426c1c5af8` | 1.75 | 2026-11-04T04:00Z |
| 18 | Will Antonio Villaraigosa win the California Governor Election in 2026? | `0x555d4228698fed95802ef627c79ca8a16ff13680a7eef759311827f2c355fcf0` | 1.62 | 2026-11-04T04:00Z |
| 19 | Will Stephen Cloobeck win the California Governor Election in 2026? | `0xa0a62ba83d66d748a4df1e36efffe85746d1e2b3a43167701f83826599fb51e8` | 1.57 | 2026-11-04T04:00Z |
| 20 | Will Kamala Harris win the California Governor Election in 2026? | `0x6d6b9d5f81726194e8e5969bc5fd9ad5aefcf9ebe836f44d734e3fe18c15a805` | 1.57 | 2026-11-04T04:00Z |
| 21 | Will Toni Atkins win the California Governor Election in 2026? | `0x394b2be88763473da1df0943c934cfdc06cd33dea1c883cb178bfc56eb3a5c52` | 1.56 | 2026-11-04T04:00Z |
| 22 | Will Michael Younger win the California Governor Election in 2026? | `0xc6564d7fc7bb20de273fd8383fa95322a1323c18bdd3b59e04ff1140e48d04a9` | 1.55 | 2026-11-04T04:00Z |
| 23 | Will Eric Swalwell win the California Governor Election in 2026? | `0x957ddc82dc11959c5e6940b0239aecc050230c5b6ce8673bff21c14fe74bcb6e` | 1.50 | 2026-11-04T04:00Z |
| 24 | Will Eleni Kounalakis win the California Governor Election in 2026? | `0x331cd65740d378b98427723b33b353c62241e7bdabfaa01daac48d9caf85b401` | 1.43 | 2026-11-04T04:00Z |
| 25 | Will Tony Thurmond win the California Governor Election in 2026? | `0xbaa911d1bdf7f43fafd9de773a43ec8ea00dd1c405a3c996e6f0f3ab365209e0` | 1.43 | 2026-11-04T04:00Z |
| 26 | Will Daniel Mercuri win the California Governor Election in 2026? | `0x44efa7a078d27c6bdec7ff1f82474adfdba4626a3fd4c3c668f3b81583020cae` | 1.40 | 2026-11-04T04:00Z |
| 27 | Will Matt Mahan win the California Governor Election in 2026? | `0x58b0474e74a03480c439d50e13dd0b75146c3596e5a475f95e70035c90cee4ca` | 1.37 | 2026-11-04T04:00Z |
| 28 | Will Butch Ware win the California Governor Election in 2026? | `0xad80f8a007ce2dad75754998cc72f162b2b2eef2c6b1017b47add4f01974a5e8` | 1.31 | 2026-11-04T04:00Z |
| 29 | Will Elaine Culotti win the California Governor Election in 2026? | `0x83d00d2378c0f5bb34a3a8e9b009bde54f0ab34668bf6a456aec1e66bf961481` | 1.26 | 2026-11-04T04:00Z |
| 30 | Will Leo Zacky win the California Governor Election in 2026? | `0x06345583ca9b85eafb51253f4346029771b3802ec2715457235ddc58ef0b19c4` | 1.09 | 2026-11-04T04:00Z |
| 31 | Will the Republicans win the Florida governor race in 2026? | `0xcceae66d81c60f90c9679ab531b865bd7e9f95cc54f7b0634a24095519b10d65` | 4.02 | 2026-11-04T01:00Z |
| 32 | Will the Democrats win the Florida governor race in 2026? | `0x22492ab0d5c936a0c8b24e241bcbe959ee4d7e52f227a8d128d38a025316eb85` | 2.53 | 2026-11-04T01:00Z |
| 33 | Will the Republicans win the Florida Senate race in 2026? | `0xe655180a65e17b6959aa722821312de23513cba6c6d2e3a55f47f198977316bf` | 1.14 | 2026-11-04T01:00Z |
| 34 | Will the Democrats win the Iowa Senate race in 2026? | `0xd50c016598c499fceea10a1a714e48d9b4953487fe215daeaf916068fae722f1` | 1.86 | 2026-11-04T02:00Z |
| 35 | Will the Republicans win the Iowa Senate race in 2026? | `0x38a1025bfc56539ed1ff8fdd468283d55cf9002412decd61aa8d6c578c7d01a2` | 1.65 | 2026-11-04T02:00Z |
| 36 | Will the Democrats win the Kansas Senate race in 2026? | `0x460d3942d385cdeda20519c0c5ad804ae48dc18efc9a82e1f1be87a29e69adb3` | 1.86 | 2026-11-04T02:00Z |
| 37 | Will the Republicans win the Kansas Senate race in 2026? | `0xb8b5349814450b8bba2ecdda2eeb9f48bd3c795bfb858bedf7a383712b877743` | 1.63 | 2026-11-04T02:00Z |
| 38 | Will the Democrats win the Maine Senate race in 2026? | `0x66bbf6d55e0296278858b3147689f3df9259374f158f9f028b608baa322a639c` | 3.50 | 2026-11-04T01:00Z |
| 39 | Will the Republicans win the Maine Senate race in 2026? | `0x2c00cb09722a0f0501c5e49131b898ed57bb5c075db4dc2bcbc14908f45b8c48` | 2.69 | 2026-11-04T01:00Z |
| 40 | Will the Democrats win the Michigan Senate race in 2026? | `0xbfeb6d4cf3eab6071e204219b0647c8224d63a12778df467311b5f2a4b3a5bd4` | 7.92 | 2026-11-04T02:00Z |
| 41 | Will the Republicans win the Michigan Senate race in 2026? | `0x3fd189cac9280dfc49a07115581e8d4c9e0b7e1c1e8580a44e9ff3d74e39cf2d` | 5.80 | 2026-11-04T02:00Z |
| 42 | Will the Democrats win the Minnesota Senate race in 2026? | `0x44b642636473fb07f0c2319a1d25729a36134969076ffdbb8979cbfdda612b14` | 1.15 | 2026-11-04T02:00Z |
| 43 | Will the Republicans win the Mississippi Senate race in 2026? | `0xc8c5760c26490b0cd0bedcf1c61aa86c5e09c8b2886b84ff4ea2db81d5f29388` | 3.64 | 2026-11-04T01:00Z |
| 44 | Will the Democrats win the Mississippi Senate race in 2026? | `0x8c9b8ad3a64088a06d45e0b296a9a836203bc7f3ef35d134c57abead446a8b72` | 3.05 | 2026-11-04T01:00Z |
| 45 | Will the Republicans win the Nebraska Senate race in 2026? | `0x71e9f5312aac62bdc9b87fa8d171fa929eca6243d815298c4c7d61303f7d53dd` | 2.32 | 2026-11-04T02:00Z |
| 46 | Will an independent win the Nebraska Senate race in 2026? | `0x5554740293afa7aafd5fed10fd2de43a898e2884c1f98bd65185e703f371b9db` | 1.79 | 2026-11-04T02:00Z |
| 47 | Will the Democrats win the Nevada governor race in 2026? | `0x707eb5c6df23e32e0b770dd0ccd1245abb7fac0dcfd24d8b68dd99e5ca737180` | 1.09 | 2026-11-04T03:00Z |
| 48 | Will the Democrats win the Ohio governor race in 2026? | `0x3babe91f8d2fac44027f9ba7f0f1a59e61b72419828e6e517f96bbcf4e132498` | 1.53 | 2026-11-04T00:30Z |
| 49 | Will the Republicans win the Ohio governor race in 2026? | `0x650e3ebc043ddbcfa1d1ffda0c5830f19da7389827889fb5db3474bde5b007fb` | 1.37 | 2026-11-04T00:30Z |
| 50 | Will the Democrats win the Ohio Senate race in 2026? | `0x968a1a79e001d49fa3ee1429e3b95eb01797587740f86d4e6becf3ab1b275bfb` | 2.56 | 2026-11-04T00:30Z |
| 51 | Will the Republicans win the Ohio Senate race in 2026? | `0x771873c365f87bffd990644e4b688aebc1be7f18396d2eab64b996ff66e88669` | 1.51 | 2026-11-04T00:30Z |
| 52 | Will the Democrats win the South Carolina Senate race in 2026? | `0x4de72138204727d2821bff847d8158819ab5b591db1b5b263676126cbb3a0430` | 2.22 | 2026-11-04T00:00Z |
| 53 | Will the Republicans win the South Carolina Senate race in 2026? | `0x1c017cbb38a9d0ab233ebb265b25c78290317e6a2470657ca18a73a112397b55` | 1.83 | 2026-11-04T00:00Z |
| 54 | Will the Republicans win the Texas governor race in 2026? | `0xcd953913ecd5bf5387092bf447fe13190871b2bc9436c85b0918b4767c3fa58a` | 4.86 | 2026-11-04T02:00Z |
| 55 | Will the Democrats win the Texas governor race in 2026? | `0x12b727031b38130d945b3e164386874360d9a32fdd7e3d00ed2adb13857e089b` | 2.55 | 2026-11-04T02:00Z |
| 56 | Will the Republicans win the Texas Senate race in 2026? | `0x94521176f57d2ce81dde01e0b7699ca4279423042d37ed53908f0c8bfefe7e14` | 11.75 | 2026-11-04T02:00Z |
| 57 | Will the Democrats win the Texas Senate race in 2026? | `0x34918035a590555ba1fb1d6a019d766ab6e557d63e7f3140b63b4550eee7f417` | 10.07 | 2026-11-04T02:00Z |
| 58 | Will the Democratic Party control the House after the 2026 Midterm elections? | `0xd5d9fc47718bd553592d126b1fa5e87183d27f3936975b0c04cc0f2dec1f1bb4` | 37.37 | 2026-11-04T06:00Z |
| 59 | Will the Republican Party control the House after the 2026 Midterm elections? | `0x4e4f77e7dbf4cab666e9a1943674d7ae66348e862df03ea6f44b11eb95731928` | 25.93 | 2026-11-04T06:00Z |
| 60 | Will the Democratic Party control the Senate after the 2026 Midterm elections? | `0x307a1ed89d60b61002dd5bbf00e1408c5ed2ab3fcdb056191ca7ef9bc34d38f3` | 17.13 | 2026-11-04T06:00Z |
| 61 | Will the Republican Party control the Senate after the 2026 Midterm elections? | `0x86bfb53af7250a40928975c551d12c185b762fa4ce0b40c6a64a50c946d72587` | 14.33 | 2026-11-04T06:00Z |

**Loader decisions (taken on the dev market 916440 only).** Market ids are condition
ids everywhere, including the Hugging Face history (mapped through `markets.parquet`).
Data API v2 `/v2/trades` defaults to `taker_only=true` ("each fill is served once, on
its taker side"), so market rows are taker fills, `proxy_wallet` is the taker and `maker`
is empty; the onset uses each flagged wallet's own feed with `taker_only=false` (both
roles). `block_number` is a per-transaction integer in time order. On 916440 the API
gives the same 794 large taker orders as the Hugging Face copy, the same total
contracts, hourly VWAP within 2e-6, and the same onset (2025-12-31 00:00Z).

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
