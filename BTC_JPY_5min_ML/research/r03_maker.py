"""R03: conservative maker (post-only) long strategy on bitbank BTC/JPY, simulated on raw trades.

Signal: LightGBM 5-min forecast (R02 features), walk-forward (train 2024 -> 2025, train 2024-25 -> 2026).
Entry: at minute close + 1.5 s latency, post BUY limit at last trade * (1 - off_in), rounded down to 1 JPY.
       Filled ONLY if some trade prints strictly BELOW our price within L_in seconds (trade-through rule,
       so queue position never helps us; fills carry the full adverse selection).
Exit:  after `hold` minutes, post SELL limit at last trade * (1 + off_out); filled only if a trade prints strictly
       ABOVE it within 60 s; re-post each minute up to 10 times, then exit taker at last price - 1 bp, fee 10 bps.
Maker fee 0, taker fee 10 bps (bitbank BTC/JPY since 2026-02-02). One position at a time. Long only (spot).
Control: identical mechanics at random minutes with the same signal frequency.
"""
import glob
import math
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bars import load
from r01_scan import features, targets
from r02_wf import PARAMS

ROOT = Path(__file__).resolve().parents[1]
TAKER = 10e-4


def trades(year_from):
    fs = [f for f in sorted(glob.glob(str(ROOT / "data_trades" / "*.parquet"))) if Path(f).stem >= f"{year_from}0101"]
    d = pd.concat(pd.read_parquet(f, columns=["price", "executed_at_ms"]) for f in fs)
    return d.executed_at_ms.to_numpy(), d.price.astype(float).to_numpy()


def simulate(dec_ms, mask, T, P, off_in, L_in, hold, off_out):
    res = []
    busy = 0
    for d in dec_ms[mask]:
        if d < busy:
            continue
        e = d + 1500
        k = np.searchsorted(T, e, "right") - 1
        if k < 0:
            continue
        B = math.floor(P[k] * (1 - off_in))
        j0, j1 = np.searchsorted(T, e), np.searchsorted(T, e + L_in * 1000)
        hit = np.flatnonzero(P[j0:j1] < B)
        if not len(hit):
            busy = e + L_in * 1000
            continue
        start = T[j0 + hit[0]] + hold * 60000
        out = None
        for a in range(10):
            s = start + a * 60000
            r = P[np.searchsorted(T, s, "right") - 1]
            A = math.ceil(r * (1 + off_out))
            k0, k1 = np.searchsorted(T, s), np.searchsorted(T, s + 60000)
            up = np.flatnonzero(P[k0:k1] > A)
            if len(up):
                out = (A, 0., T[k0 + up[0]], 0)
                break
        if out is None:
            s = start + 600000
            r = P[np.searchsorted(T, s, "right") - 1] * (1 - 1e-4)
            out = (r, TAKER, s, 1)
        res.append((out[0] / B - 1 - out[1], out[3]))
        busy = out[2]
    return np.array(res).reshape(-1, 2)


def main():
    b = load()
    x, y = features(b), targets(b)
    ok = x.notna().all(axis=1) & y.notna().all(axis=1) & (b.index >= "2024-01-03")
    x, y = x[ok].astype(np.float32), y[ok]
    T, P = trades(2025)
    rng = np.random.default_rng(7)
    configs = [dict(q=q, off_in=oi, L_in=L, hold=h, off_out=oo)
               for q in (.90, .97, .99) for oi in (0, 2e-4) for L in (60,) for h in (1, 5) for oo in (0, 2e-4)]
    folds = [("2024-12-31", "2025-01-01", "2026-01-01"), ("2025-12-31", "2026-01-01", "2026-12-06")]
    table = []
    for tr_end, c, d in folds:
        tr = x.index < tr_end
        te = (x.index >= c) & (x.index < d)
        ytr = y.loc[tr, "y5"].clip(*y.loc[tr, "y5"].quantile([.001, .999])) * 1e4
        m = lgb.train(PARAMS, lgb.Dataset(x[tr], ytr), num_boost_round=300)
        p_tr, p_te = m.predict(x[tr]), m.predict(x[te])
        dec = x.index[te].as_unit("ms").asi8 + 60000
        days = te.sum() / 1440
        for cfg in configs:
            thr = np.quantile(p_tr, cfg["q"])
            sig = p_te >= thr
            rnd = rng.random(len(sig)) < sig.mean()
            args = (cfg["off_in"], cfg["L_in"], cfg["hold"], cfg["off_out"])
            s, r = simulate(dec, sig, T, P, *args), simulate(dec, rnd, T, P, *args)
            table.append(dict(year=c[:4], **cfg, trades_day=len(s) / days,
                              net_bps=s[:, 0].mean() * 1e4 if len(s) else np.nan,
                              taker_exit=s[:, 1].mean() if len(s) else np.nan,
                              year_pct=s[:, 0].sum() * 100 * 365 / days,
                              rand_bps=r[:, 0].mean() * 1e4 if len(r) else np.nan,
                              rand_trades_day=len(r) / days))
    t = pd.DataFrame(table)
    t["off_in"] *= 1e4; t["off_out"] *= 1e4
    t.to_csv(Path(__file__).resolve().parent / "cache" / "r03_table.csv", index=False)
    pd.set_option("display.width", 250)
    print(t.drop(columns="L_in").round(2).to_string(index=False))


if __name__ == "__main__":
    main()
