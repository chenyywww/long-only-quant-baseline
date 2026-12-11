"""Unified bars + data adapters.

A bar frame is a DataFrame indexed by bar END time (UTC, DatetimeIndex), columns:
  open high low close volume          raw traded prices (execution uses these)
  adj                                  multiply prices by adj for split/dividend-adjusted signals (1.0 if none)
  tradable                             False = halted / no session -> no orders on this bar
  limit_up limit_down                  NaN if the market has no price limits
"""
import glob
import json
import time
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
COLUMNS = ["open", "high", "low", "close", "volume", "adj", "tradable", "limit_up", "limit_down"]


def normalize(df):
    """Fill optional columns with defaults and check the contract."""
    df = df.copy()
    for c, v in (("adj", 1.0), ("tradable", True), ("limit_up", np.nan), ("limit_down", np.nan), ("volume", 0.0)):
        if c not in df:
            df[c] = v
    for c in ("open", "high", "low"):
        if c not in df:
            df[c] = df["close"]
    df = df[COLUMNS].sort_index()
    if not df.index.is_unique or df.index.tz is None:
        raise ValueError("bar index must be unique and timezone-aware")
    if (df.close <= 0).any():
        raise ValueError("non-positive close")
    df["tradable"] = df.tradable.astype(bool)
    return df


def align(bars):
    """{symbol: frame} -> {field: DataFrame(index x symbol)} on the union index.
    Missing bars are not tradable; prices carry forward for marking only."""
    idx = bars[next(iter(bars))].index
    for f in bars.values():
        idx = idx.union(f.index)
    out = {}
    for c in COLUMNS:
        out[c] = pd.DataFrame({s: f[c].reindex(idx) for s, f in bars.items()}, index=idx)
    for c in ("open", "high", "low", "close", "adj"):
        out[c] = out[c].ffill()
    out["tradable"] = out["tradable"].fillna(False).astype(bool)
    out["volume"] = out["volume"].fillna(0.0)
    return out


# ---------------------------------------------------------------- adapters

def from_csv(path, symbol_col="symbol", time_col="date", tz="UTC"):
    """Generic: one row per symbol per bar. time_col is the bar END time (or trading date for daily bars)."""
    d = pd.read_csv(path)
    t = pd.to_datetime(d.pop(time_col))
    d.index = t.dt.tz_localize(tz) if t.dt.tz is None else t
    return {s: normalize(g.drop(columns=symbol_col)) for s, g in d.groupby(symbol_col)}


def binance_x_fx(root=PROJECT / "BTC_JPY_5min_ML"):
    """Research history for BTC/JPY: Binance BTCUSDT 1h x previous-day USDJPY (identical to r05 load_jpy)."""
    d = pd.concat(pd.read_parquet(f) for f in sorted(glob.glob(str(Path(root) / "data_binance_1h" / "*.parquet"))))
    t = pd.to_datetime(d.open_time_ms // 3600000 * 3600000, unit="ms", utc=True)
    c = pd.Series(d.close.astype(float).to_numpy(), index=t)
    c = c[~c.index.duplicated(keep="last")]
    c = c.reindex(pd.date_range(c.index[0], c.index[-1], freq="1h")).ffill()
    fx = pd.read_parquet(Path(root) / "data_fx" / "USDJPY_daily.parquet").dropna()
    fx = pd.Series(fx.usdjpy.to_numpy(), index=pd.to_datetime(fx.date).dt.tz_localize("UTC") + pd.Timedelta(days=1))
    fx = fx.reindex(c.index.union(fx.index)).ffill().reindex(c.index)
    px = (c * fx).dropna()
    frame = pd.DataFrame({"close": px.to_numpy()}, index=px.index + pd.Timedelta(hours=1))  # index = bar end
    return {"BTC/JPY": normalize(frame)}


def _get(url, tries=3):
    for k in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=10) as r:
                body = json.loads(r.read())
            if body.get("success") != 1:
                raise ValueError(f"bitbank error {body}")
            return body["data"]
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(1 + k)


def bitbank_hourly(pair="btc_jpy", days=45, cache=PROJECT / "reports" / "baseline_live" / "cache"):
    """Closed 1-hour bars for the last `days` UTC days from bitbank's public API (finished days cached on disk)."""
    cache = Path(cache); cache.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc)
    rows = []
    for k in range(days, -1, -1):
        day = (now - timedelta(days=k)).strftime("%Y%m%d")
        f = cache / f"{pair}_1hour_{day}.json"
        if f.exists():
            ohlcv = json.loads(f.read_text())
        else:
            data = _get(f"https://public.bitbank.cc/{pair}/candlestick/1hour/{day}")
            ohlcv = data["candlestick"][0]["ohlcv"]
            if k >= 1 and len(ohlcv) == 24:  # only finished, complete days are cached
                f.write_text(json.dumps(ohlcv))
            time.sleep(0.2)
        rows += ohlcv
    d = pd.DataFrame(rows, columns=["open", "high", "low", "close", "volume", "ts"]).astype(float)
    d.index = pd.to_datetime(d.pop("ts").astype("int64") + 3600000, unit="ms", utc=True)  # open time -> bar end
    d = d[~d.index.duplicated(keep="last")]
    d = d[d.index <= now]  # closed bars only
    return {pair.replace("_", "/").upper(): normalize(d)}
