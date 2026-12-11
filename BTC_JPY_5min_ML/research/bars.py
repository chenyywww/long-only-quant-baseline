"""Build aligned 1-minute bars: bitbank trades + Binance BTCUSDT 1m. Cached to research/cache/bars_1m.parquet.

Row index = minute open time (UTC). Every column describes activity INSIDE [t, t+60s) and is
known at t+60s. Minutes without bitbank trades carry the last price forward with zero volume.
"""
import glob
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CACHE = Path(__file__).resolve().parent / "cache"


def bitbank_minutes():
    parts = []
    for f in sorted(glob.glob(str(ROOT / "data_trades" / "*.parquet"))):
        d = pd.read_parquet(f)
        px = d.price.astype(float).to_numpy()
        qty = d.amount.astype(float).to_numpy()
        buy = (d.side == "buy").to_numpy()
        m = d.executed_at_ms.to_numpy() // 60000
        g = pd.DataFrame({"m": m, "px": px, "q": qty, "pq": px * qty,
                          "bq": np.where(buy, qty, 0.), "sq": np.where(buy, 0., qty),
                          "bn": buy.astype(int), "big": (qty >= 0.1).astype(int) * np.where(buy, 1, -1)})
        a = g.groupby("m").agg(last=("px", "last"), hi=("px", "max"), lo=("px", "min"), q=("q", "sum"),
                               pq=("pq", "sum"), bq=("bq", "sum"), sq=("sq", "sum"), n=("px", "size"),
                               bn=("bn", "sum"), big=("big", "sum"))
        parts.append(a)
    b = pd.concat(parts)
    b = b[~b.index.duplicated()]
    full = np.arange(b.index.min(), b.index.max() + 1)
    b = b.reindex(full)
    b["last"] = b["last"].ffill()
    b["vwap"] = (b.pq / b.q).where(b.q > 0).fillna(b["last"])
    b["hi"] = b.hi.fillna(b["last"]); b["lo"] = b.lo.fillna(b["last"])
    b[["q", "pq", "bq", "sq", "n", "bn", "big"]] = b[["q", "pq", "bq", "sq", "n", "bn", "big"]].fillna(0)
    b.index = pd.to_datetime(b.index * 60000, unit="ms", utc=True)
    return b.drop(columns="pq")


def binance_minutes():
    d = pd.concat(pd.read_parquet(f) for f in sorted(glob.glob(str(ROOT / "data_binance" / "*.parquet"))))
    d = d.drop_duplicates("open_time_ms").set_index("open_time_ms").sort_index()
    d.index = pd.to_datetime(d.index, unit="ms", utc=True)
    d = d.astype(float)
    return pd.DataFrame({"bn_close": d.close, "bn_vol": d.volume,
                         "bn_tbr": (2 * d.taker_buy_volume / d.volume.where(d.volume > 0) - 1).fillna(0)})


def load(rebuild=False):
    path = CACHE / "bars_1m.parquet"
    if path.exists() and not rebuild:
        return pd.read_parquet(path)
    CACHE.mkdir(exist_ok=True)
    b = bitbank_minutes().join(binance_minutes(), how="inner")
    b["bn_close"] = b.bn_close.ffill()
    b.to_parquet(path)
    return b


if __name__ == "__main__":
    b = load(rebuild=True)
    print(b.shape, b.index.min(), b.index.max())
    print("zero-trade minutes:", round((b.n == 0).mean() * 100, 2), "%  median trades/min:", b.n.median())
