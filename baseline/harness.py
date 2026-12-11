"""Validation harness: parameter grid, walk-forward selection, cost sensitivity, buy-and-hold benchmark.

Walk-forward: every configuration is run once over the full history; for each year Y the configuration with
the best Sharpe on [select_from, Y) is chosen and its returns in Y are used (stitched; a switch of
configuration at a year boundary is not charged an extra trade).
"""
import itertools

import numpy as np
import pandas as pd

from .engine import backtest
from .policy import Policy


def stats(lr, fills_in_period, bars_per_year):
    lr = np.asarray(lr, float)
    if len(lr) == 0:
        return dict(ret=np.nan, sharpe=np.nan, mdd=np.nan, trades=0)
    eq = np.cumsum(lr)
    sd = lr.std()
    return dict(ret=(np.exp(eq[-1]) - 1) * 100,
                sharpe=lr.mean() / sd * np.sqrt(bars_per_year) if sd else 0.0,
                mdd=(np.exp(eq - np.maximum.accumulate(np.concatenate([[0], eq]))[1:]).min() - 1) * 100,
                trades=fills_in_period / 2)


def run_grid(bars, spec, signal, grid, sizing="full", **kw):
    """grid: dict of lists, keys = signal params + 'band'. Returns {key_tuple: (log_returns Series, fill_times)}."""
    keys = list(grid)
    out = {}
    for combo in itertools.product(*(grid[k] for k in keys)):
        cfg = dict(zip(keys, combo))
        band = cfg.pop("band")
        res = backtest(bars, spec, signal, cfg, Policy(band=band, sizing=sizing), **kw)
        lr = np.log(res["equity"]).diff().fillna(0.0)
        ft = pd.DatetimeIndex(res["fills"]["time"]) if len(res["fills"]) else pd.DatetimeIndex([], tz="UTC")
        out[combo] = (lr, ft)
    return keys, out


def walk_forward(keys, runs, years, select_from, bars_per_year):
    rows, stitched, fills_total = [], [], 0
    for Y in years:
        def score(combo):
            lr, _ = runs[combo]
            m = (lr.index.year < Y) & (lr.index >= select_from)
            return stats(lr[m], 0, bars_per_year)["sharpe"]
        best = max(runs, key=score)
        lr, ft = runs[best]
        m = lr.index.year == Y
        nf = int((ft.year == Y).sum())
        fills_total += nf
        stitched.append(lr[m])
        rows.append(dict(year=Y, **dict(zip(keys, best)), **stats(lr[m], nf, bars_per_year)))
    s = pd.concat(stitched)
    return pd.DataFrame(rows), stats(s, fills_total, bars_per_year), s


def buy_and_hold(bars, start, end=None):
    """Equal initial weight, no rebalancing, no costs. Returns per-bar log returns."""
    px = pd.DataFrame({s: f.close * f.adj for s, f in bars.items()}).ffill()
    px = px[(px.index >= start) & ((px.index < end) if end is not None else True)]
    v = (px / px.iloc[0]).mean(axis=1)
    return np.log(v).diff().fillna(0.0)


def report(bars, spec, signal, grid, years, select_from, sizing="full", cost_multipliers=(1, 2), **kw):
    """Full validation report as printable text + the walk-forward table."""
    lines, wf_main = [], None
    for k in cost_multipliers:
        sp = spec if k == 1 else spec.scaled_costs(k)
        keys, runs = run_grid(bars, sp, signal, grid, sizing=sizing, **kw)
        start = pd.Timestamp(f"{years[0]}-01-01", tz="UTC")
        if k == cost_multipliers[0]:
            rob = []
            for combo, (lr, ft) in runs.items():
                m = lr.index >= select_from
                rob.append(dict(zip(keys, combo), **stats(lr[m], int((ft >= select_from).sum()), spec.bars_per_year)))
            rob = pd.DataFrame(rob)
            lines.append(f"Robustness grid from {select_from.date()} (cost x{k}):")
            lines.append(rob.round(2).to_string(index=False))
        wf, tot, _ = walk_forward(keys, runs, years, select_from, spec.bars_per_year)
        bh = buy_and_hold(bars, start)
        bhs = stats(bh, 0, spec.bars_per_year)
        lines.append(f"\nWalk-forward, cost x{k}:")
        lines.append(wf.round(2).to_string(index=False))
        lines.append(f"TOTAL {years[0]}-{years[-1]}: ret {tot['ret']:.1f}%  sharpe {tot['sharpe']:.3f}  "
                     f"mdd {tot['mdd']:.1f}%  trades {tot['trades']:.0f}   | buy&hold ret {bhs['ret']:.1f}%  "
                     f"sharpe {bhs['sharpe']:.3f}  mdd {bhs['mdd']:.1f}%")
        if wf_main is None:
            wf_main = (wf, tot)
    return "\n".join(lines), wf_main
