"""Paper trading runner: the same signal -> Policy -> plan_orders path as the backtest, executed on trade_ops/desk.py.

Run from the project root:
  .venv\\Scripts\\python.exe -m baseline.paper                 # loop forever, decide every hour at :00:30 UTC
  .venv\\Scripts\\python.exe -m baseline.paper --once          # one decision now (for checks)
Restart-safe: the hysteresis state is taken from the paper account's actual holdings, so a restart never
re-sends an order; inside the band the account simply keeps what it holds.
"""
import argparse
import json
import sys
import time
import urllib.request
from datetime import datetime, timedelta, timezone
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal as D
from pathlib import Path
from uuid import uuid4

from . import signals
from .constraints import plan_orders
from .data import PROJECT, _get, bitbank_hourly
from .engine import Account
from .policy import Policy
from .spec import load_spec

sys.path.insert(0, str(PROJECT / "trade_ops"))
import desk  # noqa: E402

CONFIG = dict(market="crypto_bitbank", pair="btc_jpy", symbol="BTC/JPY", signal="trend_volnorm",
              params=dict(lookback_days=30, vol_days=7), band=0.25, sizing="full", account="baseline_btc_v1",
              folder=PROJECT / "reports" / "baseline_live")
REASON = {"above_band": "趋势强度 {s:.3f} 高于 +{b}，目标满仓",
          "below_band": "趋势强度 {s:.3f} 低于 -{b}，目标空仓",
          "inside_band": "趋势强度 {s:.3f} 在 ±{b} 之间，保持当前状态（{h}）",
          "insufficient_history": "历史K线不足（需要 {n} 根），本小时不决策"}


class Runner:
    def __init__(self, cfg=CONFIG):
        self.cfg = cfg
        self.spec = load_spec(cfg["market"])
        self.folder = Path(cfg["folder"]); self.folder.mkdir(parents=True, exist_ok=True)
        desk.ROOT = self.folder
        self.profile = self.folder / "desk_profile.json"
        if not self.profile.exists():
            p = json.loads((PROJECT / "trade_ops" / "profiles" / "spot.json").read_text(encoding="utf-8"))
            p["account"] = cfg["account"]
            self.profile.write_text(json.dumps(p, indent=2), encoding="utf-8")
        self.rule = json.loads(self.profile.read_text(encoding="utf-8"))["symbols"][cfg["symbol"]]
        self.state_file = self.folder / "runner_state.json"
        self.state = json.loads(self.state_file.read_text()) if self.state_file.exists() else {}

    def desk(self, cmd, **p):
        return desk.execute(self.profile, cmd, p)

    def book(self):
        """Live order book (full depth). The desk rejects a quote not newer than its last, so insist on a new one."""
        pair = self.cfg["pair"]
        status = _get(f"https://public.bitbank.cc/{pair}/circuit_break_info")
        for _ in range(10):
            depth = _get(f"https://public.bitbank.cc/{pair}/depth")
            if int(depth["timestamp"]) > self.state.get("last_quote_ms", 0):
                break
            time.sleep(1)
        ts = datetime.fromtimestamp(int(depth["timestamp"]) / 1000, timezone.utc)
        bids = [tuple(map(D, x)) for x in depth["bids"]]; asks = [tuple(map(D, x)) for x in depth["asks"]]
        if status["mode"] != "NONE" or not (0 < bids[0][0] < asks[0][0]) or \
                (datetime.now(timezone.utc) - ts).total_seconds() > 10:
            raise RuntimeError(f"market not tradable or stale quote (mode={status['mode']})")
        return dict(ts=ts, ms=int(depth["timestamp"]), bids=bids, asks=asks, bid=bids[0][0], ask=asks[0][0])

    def sweep(self, levels, qty):
        """A market order walks the book: return (worst level price, size available up to that level)."""
        cum = D(0)
        for px, sz in levels:
            cum += sz
            if cum >= qty:
                return px, cum
        return levels[-1][0], cum

    def push(self, b, side, qty):
        """Load a desk quote at which `qty` can be taken in one fill: worst swept level + slippage, rounded adversely."""
        slip, tick = D(str(self.spec.slippage_bps)) / 10000, D(self.rule["tick"])
        bpx, bsz = self.sweep(b["bids"], qty) if side == "sell" else (b["bid"], b["bids"][0][1])
        apx, asz = self.sweep(b["asks"], qty) if side == "buy" else (b["ask"], b["asks"][0][1])
        buy = (apx * (1 + slip) / tick).to_integral_value(ROUND_CEILING) * tick
        sell = (bpx * (1 - slip) / tick).to_integral_value(ROUND_FLOOR) * tick
        day, ts = b["ts"].date().isoformat(), b["ts"]
        self.desk("session", day=day)
        self.desk("quote", symbol=self.cfg["symbol"], day=day, time=ts.isoformat(),
                  valid_until=(ts + timedelta(seconds=12)).isoformat(), trading=True,
                  bid=str(sell), ask=str(buy), bid_size=str(bsz), ask_size=str(asz))
        self.state["last_quote_ms"] = b["ms"]
        return (buy, asz) if side == "buy" else (sell, bsz)

    def holdings(self):
        a = self.desk("account")
        return D(a["cash"]), sum((D(l["qty"]) for l in a["positions"] if l["symbol"] == self.cfg["symbol"]), D(0))

    def decide(self):
        cfg, spec, sym = self.cfg, self.spec, self.cfg["symbol"]
        need = spec.bars(cfg["params"]["lookback_days"]) + spec.bars(cfg["params"]["vol_days"]) + 1
        bars = bitbank_hourly(cfg["pair"], days=int(need / spec.bars_per_day) + 4, cache=self.folder / "cache")[sym]
        score_series = signals.get(cfg["signal"])(bars, cfg["params"], spec)
        score = float(score_series.iloc[-1])
        q = self.book()
        cash, held = self.holdings()
        policy = Policy(band=cfg["band"], sizing=cfg["sizing"])
        policy.on[sym] = held >= D(str(spec.min_qty))          # hysteresis state = what the account holds
        targets, reasons, insufficient = policy.step({sym: score})
        acct = Account(float(cash)); acct.qty[sym] = float(held)
        mark, slip = float(q["bid"]), spec.slippage_bps / 1e4
        orders, notes = plan_orders(targets, acct, {sym: float(q["ask"]) * (1 + slip)}, {sym: float(q["bid"]) * (1 - slip)},
                                    {sym: mark}, {sym: dict(tradable=True, limit_up=float("nan"),
                                                            limit_down=float("nan"), price=mark)},
                                    spec, None, skip=set(insufficient))
        fills, step = [], D(self.rule["step"])
        for o in orders:
            qty = min(D(str(o.qty)), D(self.rule["max_qty"]), held if o.side == "sell" else D(str(o.qty)))
            px, size = self.push(q, o.side, qty)
            if o.side == "buy":  # re-size against the swept (worse) price so cash + fee still fits
                rate = D(str(spec.fee("buy", 1e6) / 1e6))
                qty = min(qty, size, cash / (px * (1 + rate)))
            else:
                qty = min(qty, size)
            qty = (qty / step).to_integral_value(ROUND_FLOOR) * step
            if qty <= 0:
                continue
            oid = "bl-" + uuid4().hex[:12]
            self.desk("submit", id=oid, symbol=sym, side=o.side, qty=str(qty), limit=str(px), liquidity="taker")
            got = self.desk("match", symbol=sym)
            fills += got
            if sum((D(f["qty"]) for f in got), D(0)) < qty:
                self.desk("cancel", id=oid)  # never leave a working remainder behind
                notes.append((sym, "partial", "盘口深度不足，部分成交，剩余已撤单，下小时重试"))
        cash2, held2 = self.holdings()
        equity = cash2 + held2 * q["bid"]
        r = reasons[sym]
        text = REASON[r].format(s=score, b=cfg["band"], n=need, h="持仓" if held > 0 else "空仓")
        if fills:
            text += "；已成交 " + "，".join(f"{f['side']} {f['qty']} @ {f['price']}" for f in fills)
        for _, code, msg in notes:
            text += f"；{msg}"
        rec = dict(time_utc=datetime.now(timezone.utc).isoformat(), bar_end_utc=bars.index[-1].isoformat(),
                   close=float(bars.close.iloc[-1]), score=round(score, 4), band=cfg["band"],
                   params=cfg["params"], position_before=str(held), target_weight=targets[sym], reason_code=r,
                   fills=fills, cash=str(cash2), btc=str(held2), equity=str(equity), reason=text)
        with (self.folder / "decisions.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
        self.daily(rec, q)
        return rec

    def daily(self, rec, q):
        st = self.state
        if "start" not in st:
            st.update(start=rec["time_utc"], start_price=str(q["bid"]), start_equity=rec["equity"], trades=0)
        st["trades"] += len(rec["fills"])
        day = rec["time_utc"][:10]
        bh = D(st["start_equity"]) * q["bid"] / D(st["start_price"])
        summary = dict(date=day, asof=rec["time_utc"], equity=rec["equity"], btc=rec["btc"], last_score=rec["score"],
                       target_weight=rec["target_weight"], cumulative_fills=st["trades"],
                       buy_and_hold_equity=str(bh.quantize(D("1"))),
                       vs_buy_and_hold_pct=round(float(D(rec["equity"]) / bh - 1) * 100, 3))
        days = st.setdefault("days", {})
        d = days.setdefault(day, dict(score_min=rec["score"], score_max=rec["score"]))
        d.update(score_min=min(d["score_min"], rec["score"]), score_max=max(d["score_max"], rec["score"]), **summary)
        st["days"] = dict(list(days.items())[-400:])
        tmp = self.state_file.with_suffix(".tmp"); tmp.write_text(json.dumps(st, indent=1)); tmp.replace(self.state_file)
        (self.folder / "daily.json").write_text(json.dumps(list(st["days"].values()), indent=1, ensure_ascii=False),
                                                encoding="utf-8")

    def loop(self):
        import msvcrt, os
        self._lock = open(self.folder / "runner.lock", "a+")
        try:  # OS lock is released automatically if the process dies, so it never goes stale
            msvcrt.locking(self._lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            sys.exit("another baseline.paper runner is already active")
        (self.folder / "runner.pid").write_text(str(os.getpid()))
        while True:
            now = time.time()
            nxt = (int(now) // 3600 + 1) * 3600 + 30
            time.sleep(max(1, nxt - now))
            for attempt in range(5):
                try:
                    print(json.dumps(self.decide(), ensure_ascii=False, default=str)[:300], flush=True)
                    break
                except Exception as e:  # network / stale quote: retry a few times inside the hour
                    with (self.folder / "errors.jsonl").open("a", encoding="utf-8") as f:
                        f.write(json.dumps(dict(time=datetime.now(timezone.utc).isoformat(), error=repr(e))) + "\n")
                    time.sleep(20 * (attempt + 1))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args()
    r = Runner()
    if a.once:
        print(json.dumps(r.decide(), ensure_ascii=False, indent=1, default=str))
    else:
        r.loop()
