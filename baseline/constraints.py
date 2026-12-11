"""Market rules: target weights -> executable orders (+ the reasons any order was blocked or trimmed).

Order of checks: halted -> price limit -> T+1 lock -> lot rounding -> min qty/notional -> cash incl. fees.
Sells are planned before buys so their proceeds fund the buys.
"""
import math
from dataclasses import dataclass


@dataclass
class Order:
    symbol: str
    side: str
    qty: float
    price: float          # expected execution price (incl. slippage in backtest; modelled quote in paper)
    reason: str = ""


def _affordable(spec, cash, px, lot):
    """Largest qty (multiple of lot) whose cost + fees fits in cash."""
    if cash <= 0 or px <= 0:
        return 0.0
    bps = sum(f.bps for f in spec.fees if f.side in ("buy", "both")) / 1e4
    q = spec.floor_qty(cash / (px * (1 + bps)), "buy")
    while q > 0 and q * px + spec.fee("buy", q * px) > cash + 1e-9:
        q = round(q - lot, 10)
    return max(q, 0.0)


def plan_orders(targets, acct, buy_px, sell_px, mark_px, bar, spec, day, threshold=0.25, skip=()):
    """
    targets  {symbol: weight}           acct   Account (cash, qty, bought_on)
    buy_px / sell_px / mark_px {symbol: price}
    bar      {symbol: dict(tradable=, limit_up=, limit_down=, price=)}   price = raw execution price
    day      trading day (date) of the execution bar, for T+1
    skip     symbols with no decision this bar (e.g. insufficient history)
    Returns (orders, notes) where notes = [(symbol, code, message)].
    """
    equity = acct.equity(mark_px)
    orders, notes = [], []
    if equity <= 0:
        return orders, notes
    want = {}
    for s, w in targets.items():
        if s in skip:
            continue
        held = acct.qty.get(s, 0.0)
        cur_w = held * mark_px[s] / equity
        flat_now, flat_target = held < max(spec.min_qty, 1e-12), w <= 0
        if flat_now and flat_target:
            continue
        if flat_now != flat_target or (cur_w > 0 and abs(w / cur_w - 1) > threshold):
            want[s] = w * equity / mark_px[s] - held
    cash = acct.cash
    for s, delta in sorted(want.items(), key=lambda kv: kv[1]):  # sells (negative) first
        b = bar[s]
        side = "sell" if delta < 0 else "buy"
        if not b["tradable"]:
            notes.append((s, "halted", "停牌/无成交，本根K线不下单"))
            continue
        if spec.price_limits:
            if side == "buy" and b["limit_up"] == b["limit_up"] and b["price"] >= b["limit_up"] - 1e-9:
                notes.append((s, "limit_up", "涨停，无法买入，下次决策重试")); continue
            if side == "sell" and b["limit_down"] == b["limit_down"] and b["price"] <= b["limit_down"] + 1e-9:
                notes.append((s, "limit_down", "跌停，无法卖出，下次决策重试")); continue
        if side == "sell":
            held = acct.qty.get(s, 0.0)
            locked = acct.bought_on.get(s, {}).get(day, 0.0) if spec.settlement_days >= 1 else 0.0
            sellable = held - locked
            if locked > 0 and -delta > sellable + 1e-12:
                notes.append((s, "t_plus_1", f"T+1：今日买入的 {locked:g} 不可卖出"))
            q = min(-delta, sellable)
            if not (q >= held - 1e-12 and spec.odd_lot_sell):  # odd lots only when exiting everything
                lot = spec.buy_lot or spec.qty_step
                q = math.floor(q / lot + 1e-9) * lot
            if q <= 0 or q < spec.min_qty or q * sell_px[s] < spec.min_notional:
                continue
            orders.append(Order(s, "sell", q, sell_px[s]))
            cash += q * sell_px[s] - spec.fee("sell", q * sell_px[s])
        else:
            q = spec.floor_qty(delta, "buy")
            q = min(q, _affordable(spec, cash, buy_px[s], spec.lot("buy")))
            if q <= 0 or q < spec.min_qty or q * buy_px[s] < spec.min_notional:
                if delta * buy_px[s] > max(spec.min_notional, 1e-9) and q <= 0:
                    notes.append((s, "cash_or_lot", "资金不足一手或低于最小数量，未买入"))
                continue
            orders.append(Order(s, "buy", q, buy_px[s]))
            cash -= q * buy_px[s] + spec.fee("buy", q * buy_px[s])
    return orders, notes
