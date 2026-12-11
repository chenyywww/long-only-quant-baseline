"""R01: which signals predict bitbank BTC/JPY over 1-60 minutes, and is the edge bigger than costs?

Decision at the close of minute t. Entry reference = VWAP of minute t+1, exit = VWAP of minute t+1+h.
Everything in X uses data up to the close of minute t only.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bars import load

H = (1, 5, 15, 60)


def features(b):
    p = np.log(b.vwap)
    bn = np.log(b.bn_close)
    r1bn = bn.diff()
    x = pd.DataFrame(index=b.index)
    for k in (1, 5, 15, 60):
        x[f"bb_r{k}"] = p.diff(k)
        x[f"bn_r{k}"] = bn.diff(k)
        x[f"gap{k}"] = x[f"bn_r{k}"] - x[f"bb_r{k}"]
        flow = (b.bq - b.sq).rolling(k).sum()
        x[f"ofi{k}"] = flow / b.q.rolling(k).sum().clip(lower=1e-9)
        x[f"bn_tbr{k}"] = (b.bn_tbr * b.bn_vol).rolling(k).sum() / b.bn_vol.rolling(k).sum().clip(lower=1e-9)
    basis = p - bn
    for hl in (30, 360):
        x[f"basis_dev{hl}"] = basis - basis.ewm(halflife=hl).mean()
    x["vol15"] = r1bn.rolling(15).std()
    x["vol60"] = r1bn.rolling(60).std()
    x["vol_ratio"] = x.vol15 / x.vol60.clip(lower=1e-9)
    x["act15"] = np.log1p(b.n.rolling(15).sum()) - np.log1p(b.n.rolling(1440).mean() * 15)
    x["big15"] = b.big.rolling(15).sum()
    clock = 2 * np.pi * (b.index.hour * 60 + b.index.minute) / 1440
    x["tod_sin"], x["tod_cos"] = np.sin(clock), np.cos(clock)
    return x


def targets(b):
    p = np.log(b.vwap)
    entry = p.shift(-1)
    return pd.DataFrame({f"y{h}": p.shift(-1 - h) - entry for h in H}, index=b.index)


def spread_estimate(b_year):
    # Placeholder hook: effective spread is estimated from raw trades in r01 main.
    return None


def eff_spread_bps(days=20):
    import glob
    root = Path(__file__).resolve().parents[1] / "data_trades"
    out = []
    for f in sorted(glob.glob(str(root / "*.parquet")))[-days:]:
        d = pd.read_parquet(f)
        px = d.price.astype(float).to_numpy(); s = (d.side == "buy").to_numpy(); t = d.executed_at_ms.to_numpy()
        flip = (s[1:] != s[:-1]) & (t[1:] - t[:-1] <= 2000)
        diff = np.where(s[1:], px[1:] - px[:-1], px[:-1] - px[1:])[flip]
        mid = px[1:][flip]
        out.append(diff / mid * 1e4)
    v = np.concatenate(out)
    return float(np.median(v)), float(np.mean(v))


def main():
    b = load()
    x, y = features(b), targets(b)
    ok = x.notna().all(axis=1) & y.notna().all(axis=1) & (b.index >= "2024-01-03")
    x, y = x[ok], y[ok]
    yr = x.index.year
    print(f"rows={len(x)}  target std (bps): " + "  ".join(f"y{h}={y[f'y{h}'].std()*1e4:.1f}" for h in H))
    med, mean = eff_spread_bps()
    print(f"effective spread from opposite-side trades within 2s, last 20 days: median {med:.1f} bps, mean {mean:.1f} bps")

    # Rank IC per feature, per year, per horizon (x10000 shown as IC*100)
    rx = x.groupby(yr).rank(pct=True); ry = y.groupby(yr).rank(pct=True)
    rows = []
    for c in x.columns:
        r = {"feat": c}
        for h in H:
            for Y in (2024, 2025, 2026):
                m = yr == Y
                r[f"{h}m_{Y % 100}"] = 100 * np.corrcoef(rx.loc[m, c], ry.loc[m, f"y{h}"])[0, 1]
        rows.append(r)
    ic = pd.DataFrame(rows).set_index("feat")
    ic["score"] = ic.filter(like="5m_").abs().min(axis=1) * np.sign(ic.filter(like="5m_").mean(axis=1))
    print("\nRank IC x100 (columns: horizon_year), sorted by weakest-year |IC| at 5 min:")
    print(ic.reindex(ic.score.abs().sort_values(ascending=False).index).round(1).drop(columns="score").to_string())


if __name__ == "__main__":
    main()
