"""R04: swing horizons (4-24 h) on bitbank BTC/JPY. Hourly decisions.

Decision at the close of hour t; execution at the last trade price one minute later (latency + no look-ahead).
Costs: taker 10 bps per side + 1 bp spread/slippage per side.
Part A: rank IC of hourly features vs forward 4/12/24 h returns, per year.
Part B: long/flat trend rules, net of costs, per year, vs buy & hold.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bars import load

SIDE_COST = 11e-4
H = (4, 12, 24)


def hourly():
    m = load()
    m["flow"] = m.bq - m.sq
    m["bn_tb"] = m.bn_tbr * m.bn_vol
    h = m.resample("1h", label="left", closed="left").agg(
        close=("last", "last"), hi=("hi", "max"), lo=("lo", "min"), q=("q", "sum"), flow=("flow", "sum"),
        n=("n", "sum"), bn_close=("bn_close", "last"), bn_vol=("bn_vol", "sum"), bn_tb=("bn_tb", "sum"))
    # execution price: last trade at the end of the first minute of the next hour
    first_min = m["last"].resample("1h", label="left", closed="left").first()
    h["exec"] = first_min.shift(-1)  # first-minute last price of hour t+1 ~ 1 min after decision
    return h


def features(h):
    p, bn = np.log(h.close), np.log(h.bn_close)
    r1 = p.diff()
    x = pd.DataFrame(index=h.index)
    for k in (1, 4, 12, 24, 72, 168, 336):
        x[f"r{k}"] = p.diff(k)
    for k in (24, 168):
        x[f"vol{k}"] = r1.rolling(k).std()
    for k in (24, 72, 168, 336):
        x[f"sr{k}"] = x[f"r{k}"] / (x.vol168 * np.sqrt(k)).clip(lower=1e-6)
    x["vol_ratio"] = x.vol24 / x.vol168.clip(lower=1e-6)
    for k in (24, 168):
        hi, lo = h.close.rolling(k).max(), h.close.rolling(k).min()
        x[f"pos{k}"] = (h.close - lo) / (hi - lo).clip(lower=1)
    for k in (4, 24, 72):
        x[f"ofi{k}"] = h.flow.rolling(k).sum() / h.q.rolling(k).sum().clip(lower=1e-9)
        x[f"bn_tbr{k}"] = 2 * h.bn_tb.rolling(k).sum() / h.bn_vol.rolling(k).sum().clip(lower=1e-9) - 1
    basis = p - bn
    x["prem24"] = basis.rolling(24).mean() - basis.rolling(720).mean()
    x["prem_chg24"] = basis.rolling(24).mean().diff(24)
    x["act24"] = np.log1p(h.n.rolling(24).sum()) - np.log1p(h.n.rolling(720).mean() * 24)
    x["bnvol24"] = np.log(h.bn_vol.rolling(24).sum()) - np.log(h.bn_vol.rolling(720).mean() * 24)
    x["dow_weekend"] = (h.index.dayofweek >= 5).astype(float)
    x["hour_sin"] = np.sin(2 * np.pi * h.index.hour / 24)
    x["hour_cos"] = np.cos(2 * np.pi * h.index.hour / 24)
    return x


def fwd(h):
    e = np.log(h.exec)
    return pd.DataFrame({f"y{k}": e.shift(-k) - e for k in H}, index=h.index)


def backtest(pos, h):
    """pos[t] decided at close of hour t, held from exec[t] to exec[t+1]."""
    e = h.exec.to_numpy()
    ret = np.log(e[1:] / e[:-1])
    pos = np.nan_to_num(pos[:-1])
    turn = np.abs(np.diff(np.concatenate([[0], pos])))
    pnl = pos * ret - turn * SIDE_COST
    return pd.Series(pnl, index=h.index[:-1]), pd.Series(turn, index=h.index[:-1])


def main():
    h = hourly()
    x, y = features(h), fwd(h)
    ok = x.notna().all(axis=1) & y.notna().all(axis=1)
    yr = x.index.year
    print(f"hours usable={ok.sum()}  from {x.index[ok][0]}  fwd std bps: " +
          " ".join(f"y{k}={y[f'y{k}'][ok].std()*1e4:.0f}" for k in H))
    rows = []
    for c in x.columns:
        r = {"feat": c}
        for k in H:
            for Y in (2024, 2025, 2026):
                m = ok & (yr == Y)
                r[f"{k}h_{Y%100}"] = 100 * x.loc[m, c].rank().corr(y.loc[m, f"y{k}"].rank())
        rows.append(r)
    ic = pd.DataFrame(rows).set_index("feat")
    key = ic.filter(like="24h_")
    ic = ic.reindex((key.abs().min(axis=1) * (np.sign(key).nunique(axis=1) == 1)).sort_values(ascending=False).index)
    print("\nRank IC x100 (sorted by weakest-year |IC| at 24h with consistent sign):")
    print(ic.round(1).to_string())

    print("\nLong/flat rules, net of 22 bps round trip. Columns: net % per year | trades per year | time in market")
    bh = np.log(h.exec).diff().shift(-1)
    out = {"buy&hold": {Y: (bh[yr == Y].sum() * 100, 1, 1.0) for Y in (2024, 2025, 2026)}}
    for k in (24, 72, 168, 336):
        for band in (0, .5):
            s = x[f"sr{k}"]
            pos = np.zeros(len(s)); cur = 0
            for i, v in enumerate(s.to_numpy()):
                if np.isnan(v): pos[i] = 0; continue
                if v > band: cur = 1
                elif v < -band: cur = 0
                pos[i] = cur
            pnl, turn = backtest(pos, h)
            out[f"trend sr{k} band{band}"] = {Y: (pnl[pnl.index.year == Y].sum() * 100, turn[turn.index.year == Y].sum() / 2,
                                                  pos[(yr == Y)].mean()) for Y in (2024, 2025, 2026)}
    for k, v in out.items():
        print(f"{k:22s} " + "  ".join(f"{Y}: {a:7.1f}% {b:5.0f}tr {c:4.0%}" for Y, (a, b, c) in v.items()))


if __name__ == "__main__":
    main()
