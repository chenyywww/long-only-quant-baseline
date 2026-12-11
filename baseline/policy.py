"""Policy: scores -> long-only target weights (each in [0,1], sum <= 1, rest is cash)."""
import math


class Policy:
    def __init__(self, band=0.25, sizing="full", target_vol=0.5, max_weight=1.0, top_n=None):
        if sizing not in ("full", "voltgt"):
            raise ValueError("sizing must be full or voltgt")
        self.band, self.sizing, self.target_vol = band, sizing, target_vol
        self.max_weight, self.top_n = max_weight, top_n
        self.on = {}

    def switch(self, symbol, score):
        """Hysteresis. Returns (on, reason). Exactly +band / -band keeps the current state."""
        was = self.on.get(symbol, False)
        if score is None or (isinstance(score, float) and math.isnan(score)):
            return was, "insufficient_history"
        if score > self.band:
            self.on[symbol] = True
            return True, "above_band"
        if score < -self.band:
            self.on[symbol] = False
            return False, "below_band"
        return was, "inside_band"

    def step(self, scores, vols=None):
        """scores/vols: {symbol: float}. Returns ({symbol: weight}, {symbol: reason})."""
        reasons, active = {}, []
        for s, v in scores.items():
            on, reasons[s] = self.switch(s, v)
            if on and reasons[s] != "insufficient_history":
                active.append(s)
            elif reasons[s] == "insufficient_history":
                pass  # no orders on insufficient history; state unchanged
        if self.top_n:
            active = sorted(active, key=lambda s: -scores[s])[: self.top_n]
        weights = {s: 0.0 for s in scores}
        n = len(active)
        for s in active:
            size = 1.0
            if self.sizing == "voltgt":
                v = (vols or {}).get(s)
                size = 0.0 if not v or math.isnan(v) else min(1.0, self.target_vol / v)
            weights[s] = min(self.max_weight, size / n)
        insufficient = [s for s in scores if reasons[s] == "insufficient_history"]
        return weights, reasons, insufficient
