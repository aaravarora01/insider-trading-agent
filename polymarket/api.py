"""Trades and wallet histories from the Polymarket Data API v2, for markets after
the Hugging Face dataset ends (2026-10-04). Step 6 (held-out test).

Market ids are condition ids (0x + 64 hex) throughout, including in the history
built from the Hugging Face scan, whose numeric ids are mapped through
`markets.parquet`.

Maker/taker (from https://data-api.polymarket.com/v2/openapi.json, and checked
on 916440): `/v2/trades` takes `taker_only`, default true, "each fill is served
once, on its taker side". So a market feed row is a taker fill and
`proxy_wallet` is the taker; with `taker_only=false` the maker rows come too,
each showing the maker's own side. Market trades are therefore taker-only with
`maker` empty. `maker` is used only to find when flagged wallets traded (the
onset); for that we read each flagged wallet's own feed with
`taker_only=false` (`wallet_fills`), which covers both roles.

    python -m polymarket.api 0x580a...f993    # pull one market into data/api/
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from polymarket.data import DATA_DIR, RAW_DIR, _outcome, markets_path
from polymarket.history import LONGSHOT_PRICE

DATA_API = "https://data-api.polymarket.com/v2"
GAMMA = "https://gamma-api.polymarket.com"
API_DIR = DATA_DIR / "api"
HF_END = pd.Timestamp("2026-10-04", tz="UTC")   # the Hugging Face dataset stops here
_session = requests.Session()


def _get(url: str, params: dict, tries: int = 8) -> dict | list:
    for attempt in range(tries):
        r = _session.get(url, params=params, timeout=60)
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(float(r.headers.get("retry-after") or 2 ** attempt))
            continue
        r.raise_for_status()
        return r.json()
    raise RuntimeError(f"{url} {params}: still failing after {tries} tries")


def _walk(path: str, params: dict, max_pages: int | None = None) -> tuple[list[dict], bool]:
    """Every row of a cursor-paged v2 feed (same filters on every page, as the docs
    require). Returns the rows and whether the walk stopped at `max_pages`."""
    rows, cursor = [], None
    for page in range(max_pages or 10**9):
        body = _get(f"{DATA_API}/{path}", {**params, "limit": 1000,
                                           **({"cursor": cursor} if cursor else {})})
        rows += body["data"]
        cursor = body["pagination"].get("next_cursor")
        if not body["pagination"].get("has_more") or not cursor:
            return rows, False
    return rows, True


# ---------------------------------------------------------------- market trades

def raw_market_trades(condition_id: str, refresh: bool = False) -> pd.DataFrame:
    """Every taker fill of one market, as the API returns it (cached)."""
    path = API_DIR / "trades" / f"{condition_id}.parquet"
    if path.exists() and not refresh:
        return pd.read_parquet(path)
    rows, _ = _walk("trades", {"condition": condition_id, "taker_only": "true",
                               "filter_amount": 0})
    cols = ["proxy_wallet", "side", "outcome", "outcome_index", "size", "price", "timestamp",
            "transaction_hash", "title", "event_slug"]
    df = pd.DataFrame(rows, columns=cols).drop_duplicates()
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return df


def to_trades(raw: pd.DataFrame) -> pd.DataFrame:
    """API taker fills -> the `polymarket.data.load_trades` schema (YES perspective).

    `block_number` is a per-transaction integer, increasing in time, so
    `taker_orders` (taker + block + side) merges the fills of one taker order.
    Outcome index 0 is YES (answer1), as in the Hugging Face loader.
    """
    if raw.empty:
        raise ValueError("no trades")
    is_yes = (raw["outcome_index"].astype(int) == 0).to_numpy()
    buys = (raw["side"] == "BUY").to_numpy()
    price = raw["price"].astype(float).to_numpy()
    tx = raw[["timestamp", "transaction_hash"]].drop_duplicates("transaction_hash")
    tx_id = pd.Series(np.arange(len(tx)), index=tx.sort_values(
        ["timestamp", "transaction_hash"])["transaction_hash"].to_numpy())
    df = pd.DataFrame({
        "time": pd.to_datetime(raw["timestamp"].astype("int64"), unit="s", utc=True)
                  .astype("datetime64[us, UTC]"),
        "block_number": raw["transaction_hash"].map(tx_id).astype("int64").to_numpy(),
        "maker": "",
        "taker": raw["proxy_wallet"].str.lower().to_numpy(),
        "token": np.where(is_yes, "YES", "NO"),
        "taker_side": np.where(buys == is_yes, 1, -1).astype("int8"),
        "yes_price": np.where(is_yes, price, 1.0 - price),
        "contracts": raw["size"].astype(float).to_numpy(),
        "usd_amount": raw["size"].astype(float).to_numpy() * price,
    })
    long_yes = df["taker_side"] > 0
    df["taker_usd"] = df["contracts"] * np.where(long_yes, df["yes_price"], 1 - df["yes_price"])
    df["maker_usd"] = df["contracts"] * np.where(long_yes, 1 - df["yes_price"], df["yes_price"])
    return df.sort_values(["block_number", "time"], kind="stable").reset_index(drop=True)


def load_trades(condition_id: str) -> pd.DataFrame:
    return to_trades(raw_market_trades(condition_id))


# ---------------------------------------------------------------- gamma metadata

def gamma_markets(condition_ids: list[str]) -> pd.DataFrame:
    """question, event title, closedTime and outcome per condition id (cached)."""
    path = API_DIR / "gamma_markets.parquet"
    have = pd.read_parquet(path) if path.exists() else pd.DataFrame(
        columns=["condition_id", "gamma_id", "question", "event_title", "closed_time",
                 "outcome"])
    todo = sorted(set(condition_ids) - set(have["condition_id"]))
    rows = []
    for i in range(0, len(todo), 20):
        chunk = todo[i:i + 20]
        found = []
        for closed in ("true", "false"):
            found += _get(f"{GAMMA}/markets", [("condition_ids", c) for c in chunk]
                          + [("closed", closed), ("limit", 100)])
        for m in found:
            events = m.get("events") or [{}]
            closed_time = pd.to_datetime(m.get("closedTime"), utc=True, format="mixed") \
                if m.get("closed") and m.get("closedTime") else pd.NaT
            rows.append({"condition_id": m["conditionId"].lower(), "gamma_id": str(m["id"]),
                         "question": m.get("question") or "",
                         "event_title": events[0].get("title") or "",
                         "closed_time": closed_time,
                         "outcome": _outcome(m.get("outcomePrices"))})
        missing = set(chunk) - {r["condition_id"] for r in rows}
        rows += [{"condition_id": c, "gamma_id": "", "question": "", "event_title": "",
                  "closed_time": pd.NaT, "outcome": np.nan} for c in missing]
    if rows:
        new = pd.DataFrame(rows).drop_duplicates("condition_id")
        new["closed_time"] = pd.to_datetime(new["closed_time"], utc=True)
        have = pd.concat([have, new], ignore_index=True) if len(have) else new
        path.parent.mkdir(parents=True, exist_ok=True)
        have.to_parquet(path, index=False)
    return have[have["condition_id"].isin(condition_ids)].reset_index(drop=True)


# ---------------------------------------------------------------- wallet histories

def raw_wallet_fills(wallet: str, start: pd.Timestamp, end: pd.Timestamp,
                     max_pages: int = 50) -> pd.DataFrame:
    """One wallet's fills in either role between `start` and `end` (cached).

    shortcut: at most `max_pages` x 1000 fills per wallet, oldest first, so a
    high-frequency bot's later markets can be missed (logged in `truncated`);
    raise max_pages if a flagged or borderline wallet hits it.
    """
    path = API_DIR / "wallets" / f"{wallet}_{int(start.timestamp())}_{int(end.timestamp())}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    rows, truncated = _walk("trades", {
        "user": wallet, "taker_only": "false", "filter_amount": 0,
        "start": int(start.timestamp()), "end": int(end.timestamp()),
        "sort_direction": "ASC"}, max_pages)
    cols = ["proxy_wallet", "side", "outcome_index", "size", "price", "timestamp",
            "condition_id", "transaction_hash", "title", "event_slug"]
    df = pd.DataFrame(rows, columns=cols).assign(wallet=wallet, truncated=truncated)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return df


def own_side(fills: pd.DataFrame) -> pd.DataFrame:
    """+1 if the fill left the wallet longer YES (bought YES or sold NO), its own
    price for that side, and YES-perspective contracts."""
    is_yes = fills["outcome_index"].astype(int) == 0
    buys = fills["side"] == "BUY"
    long_yes = buys == is_yes
    price = fills["price"].astype(float)
    yes_price = price.where(is_yes, 1 - price)
    return fills.assign(side_yes=np.where(long_yes, 1, -1),
                        own_price=yes_price.where(long_yes, 1 - yes_price),
                        time=pd.to_datetime(fills["timestamp"].astype("int64"), unit="s",
                                            utc=True))


def api_history(wallets: list[str], start: pd.Timestamp, end: pd.Timestamp,
                workers: int = 8) -> pd.DataFrame:
    """Per (wallet, market) rows like `polymarket.history`, from the API."""
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(workers) as pool:
        frames = list(pool.map(lambda w: raw_wallet_fills(w, start, end), wallets))
    fills = pd.concat([f for f in frames if len(f)], ignore_index=True)
    if fills.empty:
        return pd.DataFrame(columns=["wallet", "market_id", "first_fill", "longshot_yes",
                                     "longshot_no"])
    f = own_side(fills)
    t = f["timestamp"].astype("int64")
    longshot = f["own_price"] < LONGSHOT_PRICE
    f = f.assign(market_id=f["condition_id"].str.lower(), t=t,
                 ly=t.where(longshot & (f["side_yes"] > 0)),
                 ln=t.where(longshot & (f["side_yes"] < 0)))
    out = f.groupby(["wallet", "market_id"]).agg(
        first_fill=("t", "min"), longshot_yes=("ly", "min"), longshot_no=("ln", "min"),
        title=("title", "first"), truncated=("truncated", "max")).reset_index()
    print(f"API history: {fills['wallet'].nunique()} wallets with fills since {start.date()}, "
          f"{int(out.groupby('wallet')['truncated'].max().sum())} truncated at the page cap")
    return out


def hf_history(wallets: set[str]) -> pd.DataFrame:
    """The Hugging Face scan's rows for `wallets`, keyed by condition id."""
    import duckdb
    from polymarket.categories import market_categories
    from polymarket.history import MARKET_LAST_FILL, WALLET_MARKETS
    h = pd.read_parquet(WALLET_MARKETS)
    h = h[h["wallet"].isin(wallets)]
    meta = duckdb.execute(f"select id, condition_id, outcome_prices from '{markets_path()}'"
                          ).df().set_index("id")
    resolved = pd.read_parquet(MARKET_LAST_FILL).set_index("market_id")["last_fill"]
    cats = market_categories()
    return h.assign(
        market_id=h["market_id"].map(meta["condition_id"]).str.lower(),
        resolved=h["market_id"].map(resolved),
        outcome=h["market_id"].map(meta["outcome_prices"].map(_outcome)),
        category=h["market_id"].map(cats).fillna("other"),
    ).dropna(subset=["market_id"])


def wallet_history(wallets: set[str], end: pd.Timestamp
                   ) -> tuple[pd.DataFrame, pd.Series]:
    """History in the `point_in_time_features` format, plus categories by condition id.

    Before HF_END from the Hugging Face scan, from HF_END (minus a day of overlap)
    to `end` from the API; the earliest first fill and longshot time per
    (wallet, market) wins. Resolution time and outcome: the scan's last fill and
    `markets.parquet` for scanned markets, gamma's closedTime and outcomePrices
    for the rest.
    """
    from polymarket.categories import categorize_markets
    hf = hf_history(wallets)
    api = api_history(sorted(wallets), HF_END - pd.Timedelta(days=1), end)
    both = pd.concat([hf[["wallet", "market_id", "first_fill", "longshot_yes", "longshot_no"]],
                      api[["wallet", "market_id", "first_fill", "longshot_yes", "longshot_no"]]])
    history = both.groupby(["wallet", "market_id"]).min().reset_index()

    known = hf.drop_duplicates("market_id").set_index("market_id")
    new_ids = sorted(set(history["market_id"]) - set(known.index))
    g = gamma_markets(new_ids).set_index("condition_id")
    g_cat = categorize_markets(g.reset_index())
    g_cat.index = g.index
    categories = pd.concat([known["category"], g_cat])
    resolved = pd.concat([known["resolved"],
                          (g["closed_time"] - pd.Timestamp("1970-01-01", tz="UTC"))
                          // pd.Timedelta("1s")]).astype(float)
    outcome = pd.concat([known["outcome"], g["outcome"]]).astype(float)
    history = history.assign(category=history["market_id"].map(categories).fillna("other"),
                             resolved=history["market_id"].map(resolved),
                             outcome=history["market_id"].map(outcome))
    return history, categories


def categories_for(condition_ids: list[str]) -> pd.Series:
    """Category of each market from gamma's question and event title."""
    from polymarket.categories import categorize_markets
    g = gamma_markets(condition_ids).reset_index(drop=True)
    return pd.Series(categorize_markets(g).to_numpy(), index=g["condition_id"])


# ---------------------------------------------------------------- flagged wallets

def wallet_fills(wallets: set[str], condition_id: str, end: pd.Timestamp) -> pd.DataFrame:
    """The given wallets' own fills in one market, in either role, in the
    `wallet_orders` format (wallet, block_number, side, time, contracts, usd)."""
    if not wallets:
        return pd.DataFrame(columns=["wallet", "block_number", "side", "time", "contracts", "usd"])
    frames = [raw_wallet_fills(w, pd.Timestamp("2022-01-01", tz="UTC"), end, max_pages=500)
              for w in sorted(wallets)]
    fills = pd.concat(frames, ignore_index=True)
    fills = fills[fills["condition_id"].str.lower() == condition_id]
    if fills.empty:
        return pd.DataFrame(columns=["wallet", "block_number", "side", "time", "contracts", "usd"])
    f = own_side(fills)
    return pd.DataFrame({"wallet": f["wallet"], "block_number": f["transaction_hash"],
                         "side": f["side_yes"], "time": f["time"],
                         "contracts": f["size"].astype(float),
                         "usd": f["size"].astype(float) * f["price"].astype(float)}
                        ).reset_index(drop=True)


def onset(fills: pd.DataFrame, outcome: int, large: float,
          net_at: pd.Timestamp | None = None) -> tuple[pd.Timestamp | None, set]:
    """Mirror of `calibrate.prepare`: flagged wallets net long the winning side by
    at least `large` contracts; onset = their first winning-side fill, floored.
    `net_at` (post-hoc variant) counts the net position only from fills before it."""
    sign = 1 if outcome == 1 else -1
    held = fills if net_at is None else fills[fills["time"] < net_at]
    net = (held["side"] * held["contracts"]).groupby(held["wallet"]).sum() * sign
    winners = set(net.index[net >= large])
    if not winners:
        return None, winners
    t = fills.loc[fills["wallet"].isin(winners) & (fills["side"] == sign), "time"].min()
    return t.floor("1h"), winners


if __name__ == "__main__":
    for cid in sys.argv[1:]:
        t = load_trades(cid.lower())
        print(f"{cid}: {len(t):,} taker fills, {t['time'].min()} .. {t['time'].max()}")
