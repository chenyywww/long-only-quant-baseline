"""R05: slow trend-following, long/flat, on synthetic BTC/JPY = Binance BTCUSDT 1h x USDJPY (prior day), 2017-2026.

Signal  sr_k = k-hour log return / (168h realized vol * sqrt(k)); go long above +band, flat below -band.
Timing  decided at hour close t, position earns from close t+1 onward (1 full hour of delay, conservative).
Costs   22 bps per round trip (bitbank taker 10 bps/side + 1 bp slippage/side).
Sizing  'full' = 0/1; 'voltgt' = min(1, target / annualized 168h vol) while long, rebalanced only on >25% change.
Validation: every year Y in 2019..2026 picks (k, band) with the best Sharpe on data before Y only.
"""
import glob
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
COST = 11e-4
YEARS = range(2019, 2027)
KS, BANDS = (72, 168, 336, 720), (0.0, 0.25, 0.5, 1.0)


def load_jpy():
    d = pd.concat(pd.read_parquet(f) for f in sorted(glob.glob(str(ROOT / "data_binance_1h" / "*.parquet"))))
    t = pd.to_datetime(d.open_time_ms // 3600000 * 3600000, unit="ms", utc=True)
    c = pd.Series(d.close.astype(float).to_numpy(), index=t)
    c = c[~c.index.duplicated(keep="last")]
    c = c.reindex(pd.date_range(c.index[0], c.index[-1], freq="1h")).ffill()
    fx = pd.read_parquet(ROOT / "data_fx" / "USDJPY_daily.parquet").dropna()
    fx = pd.Series(fx.usdjpy.to_numpy(), index=pd.to_datetime(fx.date).dt.tz_localize("UTC") + pd.Timedelta(days=1))
    fx = fx.reindex(c.index.union(fx.index)).ffill().reindex(c.index)  # yesterday's fix, known today
    return (c * fx).dropna()


def positions(sr, band, size):
    s = sr.to_numpy(); out = np.zeros(len(s)); on = 0
    for i, v in enumerate(s):
        if np.isnan(v):
            continue
        if v > band: on = 1
        elif v < -band: on = 0
        out[i] = on
    out = out * size
    # rebalance only when target moves >25% (relative) or goes to/from zero
    held = np.zeros(len(out)); cur = 0.
    for i, w in enumerate(out):
        if (w == 0) != (cur == 0) or (cur and abs(w / cur - 1) > .25):
            cur = w
        held[i] = cur
    return held


def run(r, pos):
    pos = np.concatenate([[0, 0], pos[:-2]])  # decided at t, earns r[t+2] = close t+1 -> close t+2
    turn = np.abs(np.diff(np.concatenate([[0], pos])))
    return pos * r - turn * COST, turn


def stats(pnl, turn=None):
    if len(pnl) == 0:
        return dict(ret=np.nan, sharpe=np.nan, mdd=np.nan)
    eq = np.cumsum(pnl)
    return dict(ret=(np.exp(eq[-1]) - 1) * 100,
                sharpe=pnl.mean() / pnl.std() * np.sqrt(8760) if pnl.std() else 0,
                mdd=(np.exp(eq - np.maximum.accumulate(eq)).min() - 1) * 100,
                trades=None if turn is None else turn.sum() / 2)


def main():
    px = load_jpy()
    r = np.log(px).diff().fillna(0).to_numpy()
    lp = np.log(px)
    vol = pd.Series(r, px.index).rolling(168).std()
    ann = vol * np.sqrt(8760)
    yr = px.index.year
    print(f"synthetic BTC/JPY {px.index[0]} -> {px.index[-1]}, {len(px)} hours")

    variants = {}
    for k in KS:
        sr = lp.diff(k) / (vol * np.sqrt(k))
        for b in BANDS:
            for sizing in ("full", "voltgt"):
                size = np.ones(len(px)) if sizing == "full" else np.nan_to_num((0.5 / ann).clip(upper=1).to_numpy())
                pnl, turn = run(r, positions(sr, b, size))
                variants[(k, b, sizing)] = (pnl, turn)

    bh = r.copy()
    print("\nFull-sample 2018-2026 (robustness grid). B&H:", {k: round(v, 2) for k, v in stats(bh[yr >= 2018]).items() if v is not None})
    rows = []
    for (k, b, s), (pnl, turn) in variants.items():
        m = yr >= 2018
        st = stats(pnl[m], turn[m]); rows.append(dict(k=k, band=b, sizing=s, **st))
    g = pd.DataFrame(rows)
    print(g.pivot_table(index=["sizing", "k"], columns="band", values="sharpe").round(2).to_string())
    print("max drawdown % (full sizing):")
    print(g[g.sizing == "full"].pivot_table(index="k", columns="band", values="mdd").round(0).to_string())

    for sizing in ("full", "voltgt"):
        print(f"\nWalk-forward ({sizing}): params chosen on all prior data by Sharpe")
        wf = np.zeros(len(r)); wft = np.zeros(len(r))
        for Y in YEARS:
            past = (yr < Y) & (yr >= 2018)
            best = max((key for key in variants if key[2] == sizing),
                       key=lambda key: stats(variants[key][0][past])["sharpe"])
            cur = yr == Y
            wf[cur], wft[cur] = variants[best][0][cur], variants[best][1][cur]
            a, bb = stats(wf[cur], wft[cur]), stats(bh[cur])
            print(f"  {Y}: k={best[0]:3d} band={best[1]:.2f}  strat {a['ret']:7.1f}% mdd {a['mdd']:6.1f}% trades {a['trades']:4.0f}"
                  f"   | B&H {bb['ret']:7.1f}% mdd {bb['mdd']:6.1f}%")
        m = (yr >= 2019)
        a, bb = stats(wf[m], wft[m]), stats(bh[m])
        print(f"  2019-2026 total: strat {a['ret']:.0f}% sharpe {a['sharpe']:.2f} mdd {a['mdd']:.0f}% trades {a['trades']:.0f}"
              f"  | B&H {bb['ret']:.0f}% sharpe {bb['sharpe']:.2f} mdd {bb['mdd']:.0f}%")


if __name__ == "__main__":
    main()
