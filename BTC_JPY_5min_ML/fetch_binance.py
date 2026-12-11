"""Verified Binance Vision BTCUSDT spot candles, grouped by UTC calendar month."""
import argparse
import calendar
import hashlib
import io
import json
import re
import time
from tempfile import TemporaryDirectory
import zipfile
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

DEST=Path(__file__).resolve().parent/"data_binance"
STEPS={"1m": 60_000, "1h": 3_600_000}
BASE="https://data.binance.vision/data/spot"
COLUMNS=["open_time_ms","open","high","low","close","volume","trades","taker_buy_volume"]


def get(http,url,optional=False):
    for attempt in range(4):
        try:
            r=http.get(url,timeout=(10,60))
            if optional and r.status_code==404: return None
            r.raise_for_status()
            return r.content
        except requests.RequestException:
            if attempt==3: raise
            time.sleep(2**attempt)


def archive(http,stage,key,optional=False,interval="1m"):
    name=f"BTCUSDT-{interval}-{key}.zip"
    url=f"{BASE}/{stage}/klines/BTCUSDT/{interval}/{name}"
    checksum=get(http,url+".CHECKSUM",optional)
    if checksum is None: return None
    digest,filename=checksum.decode("ascii").strip().split()
    if filename.lstrip("*")!=name or not re.fullmatch(r"[0-9a-fA-F]{64}",digest):
        raise ValueError("Invalid official checksum for "+name)
    raw=get(http,url)
    if hashlib.sha256(raw).hexdigest()!=digest.lower(): raise ValueError("SHA256 mismatch for "+name)
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        with z.open(name[:-4]+".csv") as src:
            f=pd.read_csv(src,header=None,usecols=[0,1,2,3,4,5,8,9],names=None)
    f.columns=COLUMNS
    if key[:4]>="2025":
        if (f.open_time_ms%1000!=0).any(): raise ValueError("Nonintegral millisecond open")
        f["open_time_ms"]=f.open_time_ms//1000
    return f,dict(source=url,zip_sha256=digest)


def validate(f,start,end,interval="1m"):
    epoch=date(1970,1,1)
    first=(start-epoch).days*86400000
    stop=(end-epoch).days*86400000
    step=STEPS[interval]
    if list(f.columns)!=COLUMNS or f.empty:
        raise ValueError(f"Empty or malformed archive for {start}")
    times=f.open_time_ms.to_numpy()
    if (times.dtype.kind not in "iu" or times[0]<first or times[-1]>=stop or
        (interval=="1m" and (times%step!=0).any()) or (np.diff(times)<=0).any()):
        raise ValueError(f"Invalid {interval} timestamps from {start} to {end}")
    # Historical hourly outages are retained as gaps. Keep the original strict minute check.
    if interval=="1m" and len(times)!=(stop-first)//step:
        raise ValueError(f"Incomplete minute coverage from {start} to {end}")
    if (not np.isfinite(f.to_numpy()).all() or not ((f.low>0)&(f.high>=f[["open","close"]].max(axis=1))&
        (f.low<=f[["open","close"]].min(axis=1))&(f.volume>=0)&(f.trades>=0)&(f.taker_buy_volume>=0)&
        (f.taker_buy_volume<=f.volume+1e-9)).all()):
        raise ValueError("Invalid Binance bars")


def month(http,start,end,next_month,interval="1m"):
    folder=DEST if interval=="1m" else DEST.with_name("data_binance_"+interval)
    folder.mkdir(exist_ok=True)
    dest=folder/f"BTCUSDT_{interval}_{start:%Y%m}.parquet"
    meta=dest.with_suffix(".sources.json")
    prior=None
    if dest.exists():
        prior=pd.read_parquet(dest)
        if meta.exists():
            manifest=json.loads(meta.read_bytes())
            prior_end=date.fromisoformat(manifest["end_exclusive"])
            if (manifest["start"]!=str(start) or not start<prior_end<=next_month or
                manifest["rows"]!=len(prior) or
                hashlib.sha256(dest.read_bytes()).hexdigest()!=manifest["parquet_sha256"]):
                raise ValueError("Stored parquet digest mismatch: "+dest.name)
            validate(prior,start,prior_end,interval)
            if prior_end>=end: return len(prior)
    data=archive(http,"monthly",start.strftime("%Y-%m"),optional=True,interval=interval) if end==next_month else None
    if data is not None:
        f,source=data
        sources=[source]
    else:
        frames,sources=[],[]
        for i in range((end-start).days):
            day=start+timedelta(days=i)
            f,source=archive(http,"daily",day.isoformat(),interval=interval)
            validate(f,day,day+timedelta(days=1),interval)
            frames.append(f)
            sources.append(source)
        f=pd.concat(frames,ignore_index=True)
    validate(f,start,end,interval)
    if prior is not None:
        pd.testing.assert_frame_equal(prior,f.iloc[:len(prior)].reset_index(drop=True))
    with TemporaryDirectory(dir=folder) as stage:
        tmp=Path(stage)/dest.name
        f.to_parquet(tmp,index=False,compression="zstd")
        pd.testing.assert_frame_equal(f,pd.read_parquet(tmp))
        receipt=dict(start=str(start),end_exclusive=str(end),rows=len(f),sources=sources,
                     parquet_sha256=hashlib.sha256(tmp.read_bytes()).hexdigest())
        mtmp=Path(stage)/meta.name
        mtmp.write_text(json.dumps(receipt,indent=2),encoding="utf-8")
        tmp.replace(dest)
        mtmp.replace(meta)
    return len(f)


def parse_month(value):
    if not re.fullmatch(r"[0-9]{4}-[0-9]{2}",value):
        raise argparse.ArgumentTypeError("Use YYYY-MM")
    return date.fromisoformat(value+"-01")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interval",choices=STEPS,default="1m")
    parser.add_argument("--start-month",type=parse_month,help="First month, YYYY-MM (inclusive)")
    parser.add_argument("--end-month",type=parse_month,help="Last month, YYYY-MM (inclusive)")
    args=parser.parse_args()
    today=datetime.now(timezone.utc).date()
    start=args.start_month or (date(2024,1,1) if args.interval=="1m" else date(2017,8,1))
    last=args.end_month or today.replace(day=1)
    if not date(2017,8,1)<=start<=last<=today.replace(day=1):
        parser.error("Expected 2017-08 <= start month <= end month <= current UTC month")
    end=min(today,last+timedelta(days=calendar.monthrange(last.year,last.month)[1]))
    with requests.Session() as http:
        while start<end:
            following=start+timedelta(days=calendar.monthrange(start.year,start.month)[1])
            count=month(http,start,min(following,end),following,args.interval)
            print(start,count,flush=True)
            start=following
