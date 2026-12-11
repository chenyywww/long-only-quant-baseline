"""Account, backtest broker and the event loop shared by research and (via Policy/plan_orders) paper trading.

Timing: the decision uses the score at the close of bar t; orders are sized and executed on bar
t + spec.exec_delay_bars at that bar's spec.exec_price, plus slippage, minus fees.
"""
from collections import defaultdict
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from . import signals
from .constraints import plan_orders
from .data import align
from .policy import Policy


class Account:
    def __init__(self, cash):
        self.cash = float(cash)
        self.qty = defaultdict(float)
        self.bought_on = defaultdict(lambda: defaultdict(float))  # symbol -> trading day -> qty bought
        self.fills = []

    def equity(self, px):
        return self.cash + sum(q * px[s] for s, q in self.qty.items() if q)

    def apply(self, order, spec, when, day):
        notional = order.qty * order.price
        fee = spec.fee(order.side, notional)
        if order.side == "buy":
            self.cash -= notional + fee
            self.qty[order.symbol] += order.qty
            self.bought_on[order.symbol][day] += order.qty
        else:
            self.cash += notional - fee
            self.qty[order.symbol] -= order.qty
            if self.qty[order.symbol] < 1e-12:
                self.qty[order.symbol] = 0.0
        if self.cash < -1e-6 or self.qty[order.symbol] < -1e-12:
            raise ArithmeticError("infeasible fill: negative cash or position")
        self.fills.append(dict(time=when, symbol=order.symbol, side=order.side, qty=order.qty,
                               price=order.price, fee=fee))


def backtest(bars, spec, signal="trend_volnorm", params=None, policy=None, initial_cash=1_000_000,
             threshold=0.25, vol_days=7, log=None):
    """Run one configuration over the full history. Returns dict(equity=Series, fills=DataFrame, notes=list)."""
    params = params or {}
    policy = policy or Policy()
    panel = align(bars)
    syms = list(bars)
    idx = panel["close"].index
    fn = signals.get(signal)
    score = np.column_stack([fn(panel_frame(panel, s), params, spec).to_numpy() for s in syms])
    vol = np.column_stack([signals.realized_vol(panel_frame(panel, s), vol_days, spec).to_numpy() for s in syms])
    close = panel["close"].to_numpy()
    ex = panel[spec.exec_price].to_numpy()
    trad = panel["tradable"].to_numpy()
    lu, ld = panel["limit_up"].to_numpy(), panel["limit_down"].to_numpy()
    tz = ZoneInfo(spec.timezone)
    days = [t.astimezone(tz).date() for t in idx] if spec.settlement_days else [None] * len(idx)
    slip = spec.slippage_bps / 1e4
    acct = Account(initial_cash)
    pending = {}
    eq = np.empty(len(idx))
    notes = []
    for i in range(len(idx)):
        job = pending.pop(i, None)
        if job is not None:
            targets, skip = job
            p = {s: ex[i, k] for k, s in enumerate(syms)}
            bar = {s: dict(tradable=trad[i, k], limit_up=lu[i, k], limit_down=ld[i, k], price=ex[i, k])
                   for k, s in enumerate(syms)}
            orders, n = plan_orders(targets, acct, {s: v * (1 + slip) for s, v in p.items()},
                                    {s: v * (1 - slip) for s, v in p.items()}, p, bar, spec, days[i],
                                    threshold=threshold, skip=skip)
            for o in orders:
                acct.apply(o, spec, idx[i], days[i])
            if n:
                notes += [(idx[i],) + x for x in n]
        eq[i] = acct.equity({s: close[i, k] for k, s in enumerate(syms)})
        targets, reasons, insufficient = policy.step({s: score[i, k] for k, s in enumerate(syms)},
                                                     {s: vol[i, k] for k, s in enumerate(syms)})
        j = i + spec.exec_delay_bars
        if j < len(idx):
            pending[j] = (targets, set(insufficient))
        if log:
            log(idx[i], {s: score[i, k] for k, s in enumerate(syms)}, targets, reasons)
    return dict(equity=pd.Series(eq, idx), fills=pd.DataFrame(acct.fills), notes=notes, account=acct)


def panel_frame(panel, symbol):
    return pd.DataFrame({c: panel[c][symbol] for c in ("open", "high", "low", "close", "adj")})
