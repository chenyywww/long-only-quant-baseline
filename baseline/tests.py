"""Baseline acceptance tests. Run from the project root:  .venv\\Scripts\\python.exe -m baseline.tests"""
import math
from datetime import date

import numpy as np
import pandas as pd

from .constraints import plan_orders
from .data import binance_x_fx, normalize
from .engine import Account, backtest
from .harness import report, run_grid, walk_forward
from .policy import Policy
from .spec import load_spec

PASS = []


def check(name, cond, detail=""):
    if not cond:
        raise AssertionError(f"FAIL {name}: {detail}")
    PASS.append(name)


def bar(price, lu=np.nan, ld=np.nan, tradable=True):
    return dict(tradable=tradable, limit_up=lu, limit_down=ld, price=price)


def test_reproduce_research():
    """Must reproduce BTC_JPY_5min_ML/research/r05_trend_long.py walk-forward (full sizing)."""
    bars, spec = binance_x_fx(), load_spec("crypto_bitbank")
    grid = dict(lookback_days=[3, 7, 14, 30], vol_days=[7], band=[0.0, 0.25, 0.5, 1.0])
    keys, runs = run_grid(bars, spec, "trend_volnorm", grid)
    wf, tot, _ = walk_forward(keys, runs, range(2019, 2027), pd.Timestamp("2018-01-01", tz="UTC"), 8760)
    chosen = [(int(r.lookback_days * 24), r.band) for r in wf.itertuples()]
    expect = [(168, 1.0), (168, 1.0), (336, 0.25)] + [(720, 0.25)] * 5
    check("r05 yearly parameters", chosen == expect, chosen)
    check("r05 total return ~ +2571%", abs(tot["ret"] / 2571 - 1) < 0.03, tot)
    check("r05 sharpe ~ 0.96", abs(tot["sharpe"] - 0.96) < 0.01, tot)
    check("r05 max drawdown ~ -51%", abs(tot["mdd"] + 51) < 1.5, tot)
    check("r05 trades = 90", round(tot["trades"]) == 90, tot)
    return wf, tot


def test_ashare_rules():
    spec = load_spec("cn_ashare")
    d = date(2026, 1, 5)
    # T+1: bought today -> cannot sell today
    a = Account(1_000_000); a.qty["X"] = 1000; a.bought_on["X"][d] = 1000
    o, n = plan_orders({"X": 0.0}, a, {"X": 10.0}, {"X": 10.0}, {"X": 10.0}, {"X": bar(10.0)}, spec, d)
    check("T+1 blocks same-day sell", not o and any(c == "t_plus_1" for _, c, _ in n), (o, n))
    o, n = plan_orders({"X": 0.0}, a, {"X": 10.0}, {"X": 10.0}, {"X": 10.0}, {"X": bar(10.0)}, spec, date(2026, 1, 6))
    check("T+1 allows next-day sell", len(o) == 1 and o[0].qty == 1000, (o, n))
    # limit up blocks buys, limit down blocks sells
    a = Account(1_000_000)
    o, n = plan_orders({"X": 1.0}, a, {"X": 11.0}, {"X": 11.0}, {"X": 11.0}, {"X": bar(11.0, lu=11.0, ld=9.0)}, spec, d)
    check("limit-up blocks buy", not o and n[0][1] == "limit_up", (o, n))
    a.qty["X"] = 500
    o, n = plan_orders({"X": 0.0}, a, {"X": 9.0}, {"X": 9.0}, {"X": 9.0}, {"X": bar(9.0, lu=11.0, ld=9.0)}, spec, d)
    check("limit-down blocks sell", not o and n[0][1] == "limit_down", (o, n))
    # lots: buy in 100s, full exit may sell odd lot, partial sell in 100s
    a = Account(10_000)
    o, _ = plan_orders({"X": 1.0}, a, {"X": 33.0}, {"X": 33.0}, {"X": 33.0}, {"X": bar(33.0)}, spec, d)
    check("buy rounded to 100 shares", len(o) == 1 and o[0].qty == 300, o)
    a = Account(0); a.qty["X"] = 250
    o, _ = plan_orders({"X": 0.0}, a, {"X": 10.0}, {"X": 10.0}, {"X": 10.0}, {"X": bar(10.0)}, spec, d)
    check("full exit sells odd lot", o[0].qty == 250, o)
    a = Account(2500); a.qty["X"] = 250
    o, _ = plan_orders({"X": 0.2}, a, {"X": 10.0}, {"X": 10.0}, {"X": 10.0}, {"X": bar(10.0)}, spec, d)
    check("partial sell in 100-share lots", o and o[0].qty == 100, o)
    # fees: stamp duty only on sells; minimum commission 5 CNY
    buy, sell = spec.fee("buy", 10_000), spec.fee("sell", 10_000)
    check("min commission 5 CNY", math.isclose(buy, 5 + 10_000 * 0.1e-4), buy)
    check("stamp duty on sell only", math.isclose(sell - buy, 10_000 * 5e-4), (buy, sell))


def test_multi_symbol():
    spec = load_spec("us_stock")
    idx = pd.date_range("2020-01-01", periods=400, freq="D", tz="UTC")
    rng = np.random.default_rng(1)
    bars = {}
    for k, drift in enumerate((0.002, 0.001, -0.001)):
        px = 100 * np.exp(np.cumsum(drift + 0.01 * rng.standard_normal(len(idx))))
        bars[f"S{k}"] = normalize(pd.DataFrame({"open": px, "close": px}, index=idx))
    weights_seen = []
    res = backtest(bars, spec, "trend_volnorm", dict(lookback_days=20, vol_days=10),
                   Policy(band=0.25, max_weight=0.4), log=lambda t, s, w, r: weights_seen.append(sum(w.values())))
    check("weights sum <= 1", max(weights_seen) <= 1 + 1e-9, max(weights_seen))
    check("max weight cap 0.4", max(weights_seen) <= 3 * 0.4 + 1e-9)
    check("cash never negative", res["account"].cash >= -1e-6, res["account"].cash)
    check("multi-symbol trades happened", res["fills"].symbol.nunique() >= 2, res["fills"].symbol.unique())


def test_band_edges_and_history():
    p = Policy(band=0.25)
    w, r, _ = p.step({"A": 0.30}); check("enter above band", w["A"] == 1.0)
    w, r, _ = p.step({"A": -0.25}); check("exactly -band keeps long", w["A"] == 1.0 and r["A"] == "inside_band")
    w, r, _ = p.step({"A": -0.26}); check("exit below band", w["A"] == 0.0)
    w, r, _ = p.step({"A": 0.25}); check("exactly +band keeps flat", w["A"] == 0.0)
    w, r, ins = p.step({"A": float("nan")}); check("insufficient history -> no decision", ins == ["A"] and r["A"] == "insufficient_history")


def main():
    test_band_edges_and_history()
    test_ashare_rules()
    test_multi_symbol()
    wf, tot = test_reproduce_research()
    print(f"{len(PASS)} checks passed")
    print(wf.round(3).to_string(index=False))
    print({k: round(float(v), 3) for k, v in tot.items()})


if __name__ == "__main__":
    main()
