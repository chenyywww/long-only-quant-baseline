"""Download FRED DEXJPUS daily noon buying rates (JPY per USD) from August 2017."""
import io
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import requests

from fetch_binance import get


URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DEXJPUS&cosd=2017-08-01"
DEST = Path(__file__).resolve().parent / "data_fx" / "USDJPY_daily.parquet"


def main():
    with requests.Session() as http:
        raw = get(http, URL)
    rates = pd.read_csv(io.BytesIO(raw), na_values=["."], keep_default_na=False,
                        dtype=str)
    if list(rates.columns) not in (["observation_date", "DEXJPUS"], ["DATE", "DEXJPUS"]):
        raise ValueError("Unexpected FRED CSV columns")
    rates.columns = ["date", "usdjpy"]
    dates = pd.to_datetime(rates["date"], format="%Y-%m-%d", errors="raise")
    if dates.isna().any() or dates.duplicated().any() or not dates.is_monotonic_increasing:
        raise ValueError("Missing, duplicate or unordered FRED dates")
    rates["date"] = dates.dt.date
    rates = rates.loc[dates >= "2017-08-01"].reset_index(drop=True)
    rates["usdjpy"] = pd.to_numeric(rates["usdjpy"].replace("", np.nan), errors="raise").astype(float)
    observed = rates["usdjpy"].dropna()
    if (rates.empty or str(rates.date.iloc[0]) != "2017-08-01" or observed.empty or
            not np.isfinite(observed).all() or (observed <= 0).any()):
        raise ValueError("Incomplete or invalid FRED history")
    DEST.parent.mkdir(exist_ok=True)
    if DEST.exists() and not pd.read_parquet(DEST, columns=["date"]).date.isin(rates.date).all():
        raise ValueError("New FRED response would remove stored dates")
    with TemporaryDirectory(dir=DEST.parent) as folder:
        pending = Path(folder) / DEST.name
        rates.to_parquet(pending, index=False, compression="zstd")
        pd.testing.assert_frame_equal(rates, pd.read_parquet(pending))
        pending.replace(DEST)
    print(f"{rates.date.iloc[0]} through {rates.date.iloc[-1]}, {len(rates)} rows, "
          f"{rates.usdjpy.isna().sum()} missing, last rate on {rates.date.loc[observed.index[-1]]}")


if __name__ == "__main__":
    main()
