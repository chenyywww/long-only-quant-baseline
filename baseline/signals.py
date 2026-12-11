"""Signals: pure functions (bar frame of ONE symbol, params, spec) -> score Series aligned to the frame.
The value at bar t may only use data up to the close of bar t. Parameters are in DAYS; spec converts to bars.
New models (e.g. a pooled LightGBM) register here and plug into everything else unchanged."""
import numpy as np

REGISTRY = {}


def register(name):
    def wrap(fn):
        REGISTRY[name] = fn
        return fn
    return wrap


def get(name):
    if name not in REGISTRY:
        raise KeyError(f"unknown signal {name!r}; known: {sorted(REGISTRY)}")
    return REGISTRY[name]


@register("trend_volnorm")
def trend_volnorm(bars, params, spec):
    """sr = (ln c_t - ln c_{t-L}) / (sigma * sqrt(L)); sigma = sample std (ddof=1) of the last V bar log returns."""
    c = np.log(bars.close * bars.adj)
    L, V = spec.bars(params["lookback_days"]), spec.bars(params["vol_days"])
    vol = c.diff().rolling(V).std()
    return (c - c.shift(L)) / (vol * np.sqrt(L))


def realized_vol(bars, days, spec):
    """Annualized volatility of bar log returns over `days` (for vol-target sizing)."""
    c = np.log(bars.close * bars.adj)
    return c.diff().rolling(spec.bars(days)).std() * np.sqrt(spec.bars_per_year)
