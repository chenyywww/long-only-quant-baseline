"""MarketSpec: everything that differs between markets lives here (loaded from baseline/markets/*.json)."""
import json
import math
from dataclasses import dataclass, field, replace
from pathlib import Path

MARKETS = Path(__file__).resolve().parent / "markets"


@dataclass(frozen=True)
class Fee:
    name: str
    side: str = "both"      # buy | sell | both
    bps: float = 0.0        # proportional, in basis points of notional
    min: float = 0.0        # minimum charge per order for this component
    fixed: float = 0.0      # fixed charge per order

    def charge(self, side, notional):
        if self.side not in (side, "both") or notional <= 0:
            return 0.0
        return max(self.min, notional * self.bps / 1e4) + self.fixed


@dataclass(frozen=True)
class MarketSpec:
    name: str
    currency: str
    timezone: str                 # trading-day boundary for T+1 (IANA name)
    bars_per_day: float           # converts "days" parameters into bars
    bars_per_year: float          # annualization of per-bar returns
    exec_delay_bars: int = 1      # decision at close of bar t, execution on bar t+delay
    exec_price: str = "open"      # price field of the execution bar
    qty_step: float = 1.0         # smallest quantity increment
    min_qty: float = 0.0
    buy_lot: float = 0.0          # buys must be a multiple of this (0 -> qty_step)
    odd_lot_sell: bool = True     # a full exit may sell a non-lot remainder
    settlement_days: int = 0      # 1 = T+1: shares bought today cannot be sold today
    price_limits: bool = False    # honour per-bar limit_up / limit_down columns
    min_notional: float = 0.0
    slippage_bps: float = 0.0     # per side, applied to the execution price
    fees: tuple = field(default_factory=tuple)

    def bars(self, days):
        return max(1, int(round(days * self.bars_per_day)))

    def fee(self, side, notional):
        return sum(f.charge(side, notional) for f in self.fees)

    def lot(self, side):
        return (self.buy_lot or self.qty_step) if side == "buy" else self.qty_step

    def floor_qty(self, qty, side):
        step = self.lot(side)
        return math.floor(qty / step + 1e-9) * step

    def scaled_costs(self, k):
        """Same market with every fee and slippage multiplied by k (cost sensitivity)."""
        fees = tuple(replace(f, bps=f.bps * k, min=f.min * k, fixed=f.fixed * k) for f in self.fees)
        return replace(self, fees=fees, slippage_bps=self.slippage_bps * k)


def load_spec(name_or_path, **overrides):
    p = Path(name_or_path)
    if not p.suffix:
        p = MARKETS / f"{name_or_path}.json"
    raw = json.loads(p.read_text(encoding="utf-8"))
    raw.pop("_notes", None)
    raw["fees"] = tuple(Fee(**f) for f in raw.get("fees", []))
    raw.update(overrides)
    return MarketSpec(**raw)
