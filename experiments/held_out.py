"""Held-out test (step 6): the frozen agent on markets after the training data.

    python -m experiments.held_out validate    # 916440 (Maduro) through the API loader
    python -m experiments.held_out download    # test-market trades -> data/api/
    python -m experiments.held_out wallets     # writes the wallet list for the history scan
    python -m experiments.held_out run         # -> results/held_out/

Markets, reveals and scheduled closes are the ones pre-registered in
results/held_out/protocol.md (midterms: results/held_out/midterm_markets.csv).
The model is `experiments.replay.FrozenModel` with the frozen tempering;
nothing here is fitted. Flagged wallets are used only to score.
"""
from __future__ import annotations

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from experiments import replay as er
from polymarket import api
from polymarket import replay as rp
from polymarket.calibrate import LARGE_CONTRACTS, taker_orders
from polymarket.flagged import load_flagged
from polymarket.observation import point_in_time_features

OUT = Path("results/held_out")
OUT_V2 = Path("results/held_out_v2")   # post-hoc v2 policies next to the frozen ones
MIDTERMS_CSV = OUT / "midterm_markets.csv"
WALLETS_FILE = api.API_DIR / "test_wallets.parquet"

# Pre-registered (protocol.md section 2).
JENSEN = [
    {"id": "0x6368d1c0daed920fb7cb4444636b605e8b02d700dfdf70bba2758a7c0c4054cb",
     "question": "Will Jensen Huang rejoin NVIDIA by November 30, 2026?", "outcome": 1,
     "close": "2026-12-01T05:00Z", "role": "incident",
     "reveal": "2026-11-23T02:54Z",         # Trump's statement (first public report)
     "announcement": "2026-11-23T13:55Z"},  # NVIDIA's announcement
    {"id": "0x15ef3cd0bc668042080583d30495835413ed6fb1175bb7d820040152db496e9b",
     "question": "Jensen Huang announced resignation or removal from NVIDIA board by "
                 "November 13, 2026?", "outcome": 1,
     "close": "2026-11-14T05:00Z", "role": "unlabeled",   # no flagged wallets
     "reveal": "2026-11-12T13:48Z", "announcement": "2026-11-12T13:48Z"},
]
# Latest time any test market can matter: wallet activity after it is never needed.
DATA_END = pd.Timestamp("2026-12-01T05:00Z")


def midterms() -> list[dict]:
    df = pd.read_csv(MIDTERMS_CSV, dtype=str, keep_default_na=False)
    return [{"id": r.condition_id.lower(), "question": r.question,
             "outcome": int(float(r.outcome)), "close": r.scheduled_close_utc,
             "role": "midterm", "reveal": r.ap_call_utc or None, "announcement": None}
            for r in df.itertuples() if r.outcome in ("0", "1", "0.0", "1.0")]


def midterms_at_close() -> list[dict]:
    """Post-hoc variant: each midterm with the reveal at its scheduled close (polls
    closed), so the window is the last week of campaigning. The pre-registered price
    rule fires at launch for longshots and runs into election night for others."""
    return [{**s, "key": s["id"][:10] + "@close", "role": "midterm-close",
             "reveal": s["close"], "reveal_fixed": True} for s in midterms()]


def test_markets() -> list[dict]:
    return JENSEN + midterms()


def large_wallets(trades: pd.DataFrame) -> set[str]:
    o = taker_orders(trades)
    return set(o.loc[o["contracts"] >= LARGE_CONTRACTS, "wallet"])


def features_fn(wallets: set[str], market_ids: list[str]):
    history, categories = api.wallet_history(wallets, DATA_END)
    categories = pd.concat([categories, api.categories_for(market_ids)])
    categories = categories[~categories.index.duplicated()]
    return (lambda orders: point_in_time_features(orders, history, categories)), history


def build(spec: dict, trades: pd.DataFrame, features, flagged: pd.DataFrame
          ) -> rp.ReplayMarket:
    """One test market, with the pre-registered reveal rule and the onset rule of
    `calibrate.prepare` (flagged wallets' own fills from their API feeds)."""
    prices = rp.hourly_prices(trades)
    onset, insiders = None, frozenset()
    if spec["role"] == "incident":
        here = flagged[flagged["market_ids"].map(lambda ids: spec["id"] in ids)
                       & (flagged["label"] != "weak")]
        insiders = frozenset(here["address"])
        # as in calibrate.onset_wallets: strong / multi-source labels first
        for labels in (("strong", "multi_source"), ("single_source",)):
            fills = api.wallet_fills(set(here.loc[here["label"].isin(labels), "address"]),
                                     spec["id"], DATA_END)
            net_at = pd.Timestamp(spec["reveal"]) if spec.get("net_at_reveal") else None
            onset, winners = api.onset(fills, spec["outcome"], LARGE_CONTRACTS, net_at)
            if winners:
                break
    documented = pd.Timestamp(spec["reveal"]).floor("1h") if spec["reveal"] else None
    by_price = rp.price_reveal(prices, spec["outcome"], onset)
    reveal = min(t for t in (documented, by_price, prices.index[-1]) if t is not None)
    if spec.get("reveal_fixed"):
        reveal = documented
    market = rp.build_market(spec["id"], spec["role"], spec["question"], spec["outcome"],
                             pd.Timestamp(spec["close"]), trades, features,
                             reveal=reveal, onset=onset, insider_wallets=insiders)
    # Variants get their own key; features above used the real id (own market excluded).
    return replace(market, id=spec.get("key", spec["id"]))


def jensen_variants() -> list[dict]:
    """The rejoin market scored four ways. The agent's inputs are the same in all;
    the reveal ends the episode, the onset only scores it.
      statement      pre-registered headline: reveal = Trump's statement
      announcement   pre-registered: reveal = NVIDIA's announcement
      *-posthoc      onset from wallets net long AT the reveal (flagged wallets sold
                     at ~0.99 after the announcement, which the dev rule, net over
                     the whole market, reads as no position)"""
    base = JENSEN[0]
    out = []
    for name, reveal in (("statement", base["reveal"]), ("announcement", base["announcement"])):
        for posthoc in (False, True):
            key = f"JH-{name}" + ("-posthoc" if posthoc else "")
            out.append({**base, "key": key, "reveal": reveal, "net_at_reveal": posthoc})
    return out


def _replay_one(market: rp.ReplayMarket) -> dict:
    return er.replay_all([market], er.FrozenModel())


def run_frozen(markets: list[rp.ReplayMarket], workers: int, v2: bool = False) -> dict:
    """`er.replay_all` with FrozenModel, one process per market (fork keeps the
    frozen settings set below)."""
    rp.LLR_CAP, rp.FLOW_WEIGHT = rp.LLR_CAP_FROZEN, rp.FLOW_WEIGHT_FROZEN
    er.POMCPOW_ITERATIONS = 500
    if "POMCPOW" not in er.POLICIES:
        er.POLICIES = er.POLICIES + ("POMCPOW",)
    if v2 and not er.V2:
        er.V2 = True
        er.POLICIES = er.POLICIES + er.V2_POLICIES
    results = {}
    with ProcessPoolExecutor(workers) as pool:
        for r in pool.map(_replay_one, markets):
            results.update(r)
    return {m.id: results[m.id] for m in markets}


# ---------------------------------------------------------------- reporting

def _hours(a, b) -> float:
    return float((pd.Timestamp(a) - pd.Timestamp(b)) / pd.Timedelta(hours=1))


def jensen_detection(r: dict, spec: dict, policy: str, window: int = er.PRIMARY) -> dict:
    w = r["windows"].get(window)
    if w is None:
        return {}
    tr = w["_trace"]
    flagged = tr[policy] > er.THRESHOLD
    hours = tr["hours"]
    onset = pd.Timestamp(r["onset"]) if r["onset"] else None
    after = hours >= onset if onset is not None else np.ones(len(hours), bool)
    first = np.flatnonzero(flagged & after)
    first_t = hours[first[0]] if first.size else None
    before = ~after
    return {
        "flagged_before_reveal": bool(first.size),
        "first_flag": None if first_t is None else str(first_t),
        "hours_onset_to_flag": None if first_t is None or onset is None
        else _hours(first_t, max(onset, hours[0])),
        "lead_vs_statement_h": None if first_t is None else _hours(spec["reveal"], first_t),
        "lead_vs_announcement_h": None if first_t is None
        else _hours(spec["announcement"], first_t),
        "pre_onset_hours": int(before.sum()),
        "pre_onset_flag_share": float(flagged[before].mean()) if before.any() else None,
        "flagged_share_all": float(flagged.mean()),
        "max_prob": float(tr[policy].max()),
    }


def candidates(r: dict, policy: str = "QMDP", move: float = 0.15, horizon: int = 24) -> list:
    """Hours where a flag came before the price moved `move` toward the eventual
    winner within `horizon` hours. Candidates, not detections."""
    w = r["windows"].get(er.PRIMARY)
    if w is None:
        return []
    tr = w["_trace"]
    sign = 1 if r["outcome"] == 1 else -1
    p, flagged, out = tr["price"], tr[policy] > er.THRESHOLD, []
    for i in np.flatnonzero(flagged):
        later = p[i + 1:i + 1 + horizon]
        if later.size and sign * (later.max() if sign > 0 else later.min()) - sign * p[i] >= move:
            out.append({"hour": str(tr["hours"][i]), "price": float(p[i]),
                        "prob": float(tr[policy][i])})
    # one entry per run of consecutive flagged hours
    keep, last = [], None
    for c in out:
        t = pd.Timestamp(c["hour"])
        if last is None or t - last > pd.Timedelta(hours=1):
            keep.append(c)
        last = t
    return keep


def summary(results: dict, specs: dict) -> tuple[str, dict]:
    S = er.SHORT
    lines, extra = [], {}
    lines.append(f"Frozen model (git tag frozen-v1): per-order LLR cap {rp.LLR_CAP_FROZEN}, flow "
                 f"weight {rp.FLOW_WEIGHT_FROZEN}, flag P(insider) > {er.THRESHOLD}, "
                 f"POMCPOW {er.POMCPOW_ITERATIONS} iterations. Nothing refit.")
    if er.V2:
        lines.append(f"POST-HOC v2 columns (QMDP-v2, blind-v2): warm-up {er.V2_WARMUP} h, hold margin "
                     f"{er.V2_MARGIN}, chosen on the dev markets only (results/v2_selection/).")
    lines.append("")
    # Jensen Huang
    base = JENSEN[0]
    extra["jensen"] = {}
    for key in [k for k, r in results.items() if r["role"] == "incident"]:
        r = results[key]
        lines.append(f"JENSEN HUANG {key}: {r['question']}")
        lines.append(f"  onset: {r['onset']}; reveal used: {r['reveal']} (statement "
                     f"{base['reveal']}, announcement {base['announcement']}); flagged-wallet "
                     f"large taker orders observed: {r['flagged_wallet_orders_observed']}")
        extra["jensen"][key] = {"onset": r["onset"], "reveal": r["reveal"]}
        for window in er.WINDOWS:
            for pol in ("QMDP", "QMDP (particle filter)") + (("QMDP v2",) if er.V2 else ()):
                d = jensen_detection(r, base, pol, window)
                extra["jensen"][key][f"{pol}|{window}"] = d
                if not d:
                    continue
                lines.append(
                    f"  [{window:>3} h, {pol:<22}] flag after onset, before reveal: "
                    f"{'yes' if d['flagged_before_reveal'] else 'no'}; first {d['first_flag']}; "
                    f"onset→flag {er.fmt(d['hours_onset_to_flag'], '.0f')} h; lead vs statement "
                    f"{er.fmt(d['lead_vs_statement_h'], '.0f')} h, vs announcement "
                    f"{er.fmt(d['lead_vs_announcement_h'], '.0f')} h; pre-onset flagged "
                    f"{er.fmt(d['pre_onset_flag_share'], '.0%')} of {d['pre_onset_hours']} h; "
                    f"all hours {d['flagged_share_all']:.0%}; max P {d['max_prob']:.2f}")
        lines.append("")
    # returns table for all markets
    for window in er.WINDOWS:
        lines.append(f"Returns ($; 1 contract = 1,000 real), last {window} h before the reveal")
        head = f"{'market':<22}{'p0':>6}" + "".join(f"{S[p]:>9}" for p in er.POLICIES)
        lines += [head, "-" * len(head)]
        mids = {role: {p: [] for p in er.POLICIES} for role in ("midterm", "midterm-close")}
        for mid, r in results.items():
            w = r["windows"].get(window)
            if w is None:
                continue
            if r["role"] in mids:
                for p in er.POLICIES:
                    mids[r["role"]][p].append(w["returns"][p])
            tag = mid if r["role"] == "incident" else (
                "JH-board" if r["role"] == "unlabeled" else mid[:16])
            lines.append(f"{tag:<22}{r['price_at_window_start'][window]:>6.2f}"
                         + "".join(f"{w['returns'][p]:>+9.2f}" for p in er.POLICIES))
        for role, m in mids.items():
            if m[er.POLICIES[0]]:
                n = len(m[er.POLICIES[0]])
                for agg, f in (("mean", np.mean), ("total", np.sum)):
                    lines.append(f"{f'{role} {agg} (n={n})':<28}"
                                 + "".join(f"{f(m[p]):>+9.2f}" for p in er.POLICIES))
        lines.append("")
    lines.append(f"Adverse-selection loss, Jensen Huang rejoin, last {er.PRIMARY} h")
    lines.append(f"{'':<22}" + "".join(f"{S[p]:>9}" for p in er.POLICIES))
    for key, r in results.items():
        if r["role"] == "incident" and er.PRIMARY in r["windows"]:
            a = r["windows"][er.PRIMARY]["adverse_selection_loss"]
            lines.append(f"{key:<22}" + "".join(f"{a[p]:>9.2f}" for p in er.POLICIES))
    lines.append("")
    for role, title in (("midterm", "pre-registered reveal (price reaches 0.95 toward the "
                                       "outcome)"),
                        ("midterm-close", "POST-HOC: reveal = scheduled close (polls closed)")):
        lines += midterm_block(results, role, title, extra)
    return "\n".join(lines), extra


def midterm_block(results: dict, role: str, title: str, extra: dict) -> list[str]:
    lines = [f"MIDTERMS, {title}. Exploratory; no insider labels; never tuned on. Share of "
             f"the last {er.PRIMARY} h flagged"]
    head = (f"{'market':<12}{'question':<58}{'hours':>6}{'exact':>7}{'PF':>6}{'maxP':>6}"
            f"{'blind':>8}{'QMDP':>8}" + (f"{'v2':>6}{'bl-v2':>8}{'Q-v2':>8}" if er.V2 else ""))
    lines += [head, "-" * len(head)]
    v2_h = 0
    flagged_h = total_h = flagged_pf = 0
    shares, info = [], extra.setdefault(role, {})
    for mid, r in results.items():
        if r["role"] not in (role, "unlabeled") or er.PRIMARY not in r["windows"]:
            continue
        if r["role"] == "unlabeled" and role != "midterm":
            continue
        w = r["windows"][er.PRIMARY]
        d, dp = w["detection"]["QMDP"], w["detection"]["QMDP (particle filter)"]
        if r["role"] == role:
            flagged_h += d["flagged_share"] * d["hours"]
            flagged_pf += dp["flagged_share"] * dp["hours"]
            total_h += d["hours"]
            shares.append(d["flagged_share"])
            if er.V2:
                v2_h += w["detection"]["QMDP v2"]["flagged_share"] * d["hours"]
        close = pd.Timestamp(r["scheduled_close"])
        cand = [{**c, "after_polls_closed": pd.Timestamp(c["hour"]) >= close}
                for c in candidates(r)]
        info[mid] = {"flagged_share": d["flagged_share"], "flagged_share_pf": dp["flagged_share"],
                     "hours": d["hours"], "max_prob": d["max_prob"], "candidates": cand}
        q = r["question"] if len(r["question"]) <= 56 else r["question"][:55] + "…"
        lines.append(f"{mid[:10]:<12}{q:<58}{d['hours']:>6}{d['flagged_share']:>7.0%}"
                     f"{dp['flagged_share']:>6.0%}{d['max_prob']:>6.2f}"
                     f"{w['returns']['QMDP (insider-blind)']:>+8.2f}{w['returns']['QMDP']:>+8.2f}"
                     + (f"{w['detection']['QMDP v2']['flagged_share']:>6.0%}"
                        f"{w['returns']['QMDP v2 (insider-blind)']:>+8.2f}"
                        f"{w['returns']['QMDP v2']:>+8.2f}" if er.V2 else "")
                     + ("" if r["role"] == role else "  (JH board, unlabeled)"))
    n_all = sum(r["role"] == role for r in results.values())
    if total_h:
        lines.append(f"overall: {flagged_h / total_h:.1%} of {total_h:.0f} market-hours flagged "
                     f"(particle filter {flagged_pf / total_h:.1%}); {len(shares)} of {n_all} "
                     f"markets have a {er.PRIMARY} h window; flagged >5% of hours in "
                     f"{sum(x > 0.05 for x in shares)}, >25% in {sum(x > 0.25 for x in shares)}")
        extra[f"{role}_flagged_share_overall"] = flagged_h / total_h
        if er.V2:
            lines.append(f"overall, v2 filter (warm-up): {v2_h / total_h:.1%} flagged")
            extra[f"{role}_flagged_share_overall_v2"] = v2_h / total_h
    lines.append("Candidates (flag followed within 24 h by a >= 0.15 move toward the eventual "
                 "winner; not detections). After polls closed = public returns:")
    n = 0
    for mid, m in info.items():
        for c in m["candidates"]:
            n += 1
            lines.append(f"  {mid[:10]}  {results[mid]['question'][:58]:<58} {c['hour'][:16]}  "
                         f"p={c['price']:.2f}  P={c['prob']:.2f}"
                         + ("  after polls closed" if c["after_polls_closed"] else ""))
    lines += (["  none"] if not n else []) + [""]
    return lines


def clean(results: dict) -> dict:
    return {mid: {**r, "windows": {w: {k: v for k, v in d.items() if k != "_trace"}
                                   for w, d in r["windows"].items()}}
            for mid, r in results.items()}


# ---------------------------------------------------------------- commands

def cmd_download(_args) -> None:
    for spec in test_markets():
        t = api.load_trades(spec["id"])
        print(f"{spec['id'][:12]} {len(t):>9,} taker fills  {spec['question'][:60]}", flush=True)


def cmd_wallets(_args) -> None:
    """Large-order takers of the test markets plus flagged wallets, joined with the
    dev wallets, for `python -m polymarket.history`."""
    from polymarket.history import WALLETS, wallets_of_interest
    test = set(load_flagged()["address"])
    for spec in test_markets():
        test |= large_wallets(api.load_trades(spec["id"]))
    WALLETS_FILE.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"wallet": sorted(test)}).to_parquet(WALLETS_FILE, index=False)
    dev = set(wallets_of_interest())
    union = sorted(dev | test)
    pd.DataFrame({"wallet": union}).to_parquet(WALLETS, index=False)
    print(f"{len(test)} test wallets, {len(dev)} dev wallets, {len(union)} in {WALLETS}")


def cmd_validate(args) -> None:
    """916440 through the API loader, with FrozenModel, against results/replay."""
    cid = "0x580adc1327de9bf7c179ef5aaffa3377bb5cb252b7d6390b027172d43fd6f993"
    from polymarket.data import load_trades as hf_trades
    a, h = api.load_trades(cid), hf_trades("916440")
    oa, oh = taker_orders(a), taker_orders(h)
    la, lh = oa[oa["contracts"] >= LARGE_CONTRACTS], oh[oh["contracts"] >= LARGE_CONTRACTS]
    idx = rp.hourly_prices(h).index
    vwap_diff = (rp.hourly_vwap(a, idx) - rp.hourly_vwap(h, idx)).abs()
    lines = [f"916440 (Maduro) via Data API v2 vs Hugging Face",
             f"  fills: API {len(a):,} taker rows (one per taker order per tx), HF {len(h):,}",
             f"  contracts: API {a['contracts'].sum():,.0f}, HF {h['contracts'].sum():,.0f}",
             f"  large taker orders: API {len(la)}, HF {len(lh)}; per hour identical in "
             f"{(la.groupby(la['time'].dt.floor('1h')).size().reindex(idx, fill_value=0) == lh.groupby(lh['time'].dt.floor('1h')).size().reindex(idx, fill_value=0)).mean():.1%} of hours",
             f"  hourly VWAP |API - HF|: max {vwap_diff.max():.2e}, mean {vwap_diff.mean():.2e}"]

    flagged = load_flagged()
    maduro = flagged[flagged["market_ids"].map(lambda ids: "916440" in ids)
                     & (flagged["label"] != "weak")]
    features, _ = features_fn(large_wallets(a) | large_wallets(h), [cid])
    spec = {"id": cid, "question": "Maduro out by January 31, 2026?", "outcome": 1,
            "close": "2026-02-01T05:00Z", "role": "incident", "reveal": "2026-01-03T06:00Z",
            "announcement": "2026-01-03T06:00Z"}
    flagged_cid = flagged.assign(market_ids=flagged["market_ids"].map(
        lambda ids: [cid if i == "916440" else i for i in ids]))
    market = build(spec, a, features, flagged_cid)
    res = run_frozen([market], 1)[cid]
    d = res["windows"][er.PRIMARY]["detection"]["QMDP"]
    span = _hours(res["reveal"], res["onset"])
    lines += [f"  onset {res['onset']}, reveal {res['reveal']} ({len(maduro)} flagged wallets)",
              f"  detection (QMDP, 168 h): onset→reveal {span:.0f} h, pre-onset h "
              f"{d['pre_onset_hours']}, flag pre-onset {'yes' if d['pre_onset_flag'] else 'no'}, "
              f"share pre {d['pre_onset_flag_share']:.0%}, onset→flag "
              f"{er.fmt(d['hours_onset_to_flag'], '.0f')}, flag→reveal "
              f"{er.fmt(d['hours_flag_to_reveal'], '.0f')}",
              "  dev replay (results/replay/summary.txt, HeldOutModel): 78h  90  yes  1%  0  78",
              "  returns 168 h: " + "  ".join(f"{er.SHORT[p]} {v:+.2f}" for p, v in
                                              res["windows"][er.PRIMARY]["returns"].items())]
    text = "\n".join(lines)
    print(text)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "validation_maduro.txt").write_text(text + "\n")


def cmd_run(args) -> None:
    specs = {s.get("key", s["id"]): s for s in jensen_variants() + JENSEN[1:] + midterms()
             + midterms_at_close()}
    trades = {s["id"]: api.load_trades(s["id"]) for s in specs.values()}
    wallets = set().union(*(large_wallets(t) for t in trades.values()))
    print(f"{len(specs)} markets, {len(wallets)} large-order wallets", flush=True)
    features, history = features_fn(wallets, list(trades))
    flagged = load_flagged()
    markets = [build(s, trades[s["id"]], features, flagged) for s in specs.values()]
    for m in markets:
        print(f"  {m.id[:10]} {m.role:<9} orders {len(m.orders):>5}  onset {m.onset}  "
              f"reveal {m.reveal}  {m.question[:50]}", flush=True)
    results = run_frozen(markets, args.workers, args.v2)
    text, extra = summary(results, specs)
    print(text)
    out = OUT_V2 if args.v2 else OUT
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.txt").write_text(text + "\n")
    er.figure({mid: r for mid, r in results.items() if r["role"] in ("incident", "unlabeled")},
              out / "incidents.png")
    er.figure({mid: r for mid, r in results.items() if r["role"] == "midterm-close"},
              out / "midterms_at_close.png")
    report = {"markets": clean(results), "jensen": extra.get("jensen"),
              "midterms": extra.get("midterm"), "midterms_at_close": extra.get("midterm-close"),
              "midterm_flagged_share_overall": extra.get("midterm_flagged_share_overall"),
              "midterm_close_flagged_share_overall":
                  extra.get("midterm-close_flagged_share_overall"),
              "settings": {"model": "FrozenModel (frozen-v1)", "llr_cap": rp.LLR_CAP_FROZEN,
                           "flow_weight": rp.FLOW_WEIGHT_FROZEN, "windows": er.WINDOWS,
                           "primary": er.PRIMARY, "threshold": er.THRESHOLD,
                           "pomcpow_iterations": er.POMCPOW_ITERATIONS,
                           "v2": {"warmup": er.V2_WARMUP, "margin": er.V2_MARGIN} if er.V2 else None,
                           "history_wallets": int(history["wallet"].nunique()),
                           "history_rows": int(len(history))}}
    (out / "metrics.json").write_text(json.dumps(report, indent=2, default=str) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["validate", "download", "wallets", "run"])
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--v2", action="store_true",
                        help="also run the post-hoc v2 policies; writes results/held_out_v2/")
    args = parser.parse_args()
    {"validate": cmd_validate, "download": cmd_download, "wallets": cmd_wallets,
     "run": cmd_run}[args.command](args)


if __name__ == "__main__":
    main()
