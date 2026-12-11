"""R02: walk-forward LightGBM on R01 features. Does the predicted edge clear taker costs anywhere?

Folds: train 2024 -> test 2025; train 2024-2025 -> test 2026 (to 2026-12-05).
A purge of 1 day separates train end from test start. Costs: taker 10 bps per side + ~1 bp spread.
"""
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bars import load
from r01_scan import features, targets

COST_RT = 21e-4  # taker round trip incl. ~1 bp spread
PARAMS = dict(objective="huber", alpha=1.5, learning_rate=0.03, num_leaves=31, min_data_in_leaf=2000,
              feature_fraction=0.7, bagging_fraction=0.5, bagging_freq=1, lambda_l2=10, verbose=-1, num_threads=12)


def cooldown_trades(sig, y, h):
    """Take a signal, then ignore new signals for h+1 minutes (no overlapping positions)."""
    idx = np.flatnonzero(sig)
    taken, nxt = [], -1
    for i in idx:
        if i >= nxt:
            taken.append(i); nxt = i + h + 1
    return y[taken]


def main():
    b = load()
    x, y = features(b), targets(b)
    ok = x.notna().all(axis=1) & y.notna().all(axis=1) & (b.index >= "2024-01-03")
    x, y = x[ok].astype(np.float32), y[ok]
    folds = [("2024-01-03", "2024-12-31", "2025-01-01", "2026-01-01"),
             ("2024-01-03", "2025-12-31", "2026-01-01", "2026-12-06")]
    for h in (1, 5, 15):
        ycol = f"y{h}"
        print(f"\n===== horizon {h} min =====")
        for a, b_end, c, d in folds:
            tr = (x.index >= a) & (x.index < b_end)
            te = (x.index >= c) & (x.index < d)
            ytr = y.loc[tr, ycol].clip(*y.loc[tr, ycol].quantile([.001, .999])) * 1e4
            m = lgb.train(PARAMS, lgb.Dataset(x[tr], ytr), num_boost_round=300)
            pred = m.predict(x[te]) / 1e4
            real = y.loc[te, ycol].to_numpy()
            ic = pd.Series(pred).rank().corr(pd.Series(real).rank())
            days = te.sum() / 1440
            print(f"test {c[:4]}: rankIC={ic:.3f}  pred std={pred.std()*1e4:.2f}bps  real std={real.std()*1e4:.1f}bps")
            line = []
            for q in (.999, .995, .99, .95, .9):
                thr = np.quantile(pred, q)
                sel = pred >= thr
                line.append(f"top{(1-q)*100:g}%: pred {pred[sel].mean()*1e4:5.1f} real {real[sel].mean()*1e4:5.1f}")
            print("  LONG  " + " | ".join(line))
            line = []
            for q in (.001, .005, .01):
                sel = pred <= np.quantile(pred, q)
                line.append(f"bot{q*100:g}%: real {real[sel].mean()*1e4:5.1f}")
            print("  SHORT " + " | ".join(line))
            for thr_bps in (5, 10, 15, 21, 30):
                r = cooldown_trades(pred >= thr_bps / 1e4, real, h)
                if len(r):
                    net = r - COST_RT
                    print(f"  long taker pred>={thr_bps:2d}bps: {len(r):6d} trades ({len(r)/days:5.1f}/day) "
                          f"gross {r.mean()*1e4:6.2f}  net {net.mean()*1e4:6.2f} bps/trade  hit {np.mean(r>COST_RT):.2f}")
            if h == 5 and c.startswith("2026"):
                imp = pd.Series(m.feature_importance("gain"), x.columns).sort_values(ascending=False)
                print("  top features:", ", ".join(f"{k}" for k in imp.index[:10]))


if __name__ == "__main__":
    main()
