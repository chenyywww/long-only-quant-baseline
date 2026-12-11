"""Download and validate bitbank BTC/JPY UTC trade partitions."""
import argparse
import os
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests

try:
    import pyarrow
except ImportError:
    pyarrow = None

DEST = Path(__file__).resolve().parent / "data_trades"
COLS = ["transaction_id","side","price","amount","executed_at_ms"]
gate = threading.Lock()
local = threading.local()
last_request = 0.


def read(path):
    return pd.read_parquet(path) if path.suffix==".parquet" else pd.read_csv(
        path, dtype={"price":"string","amount":"string","transaction_id":"int64","executed_at_ms":"int64"})


def validate(frame, day):
    start=(day-date(1970,1,1)).days*86400000
    if list(frame.columns)!=COLS or frame.isna().any().any():
        raise ValueError(f"{day}: bad trade schema")
    ids,ts=frame.transaction_id,frame.executed_at_ms
    if (not pd.api.types.is_integer_dtype(ids) or not pd.api.types.is_integer_dtype(ts)
        or ids.duplicated().any() or not ts.is_monotonic_increasing
        or not ts.between(start,start+86400000-1).all() or not frame.side.isin(["buy","sell"]).all()
        or not (pd.to_numeric(frame.price)>0).all() or not (pd.to_numeric(frame.amount)>0).all()):
        raise ValueError(f"{day}: invalid ID, time, side, price or amount")
    return len(ids),int(ids.min()) if len(ids) else None,int(ids.max()) if len(ids) else None


def partition(day):
    global last_request
    stem=day.strftime("%Y%m%d")
    files=[p for p in (DEST/(stem+".parquet"),DEST/(stem+".csv.gz")) if p.exists()]
    if files:
        if len(files)!=1:
            raise ValueError(f"Ambiguous partition {stem}")
        try:
            return validate(read(files[0]),day)
        except (OSError,ValueError,EOFError) as exc:
            print(f"{stem}: invalid cached file; preserving original before replacement: {exc}",flush=True)
    if not hasattr(local,"http"):
        local.http=requests.Session()
    for attempt in range(4):
        with gate:
            time.sleep(max(0,last_request+.52-time.monotonic()))
            last_request=time.monotonic()
        try:
            res=local.http.get("https://public.bitbank.cc/btc_jpy/transactions/"+stem,timeout=(10,35))
            res.raise_for_status()
            body=res.json()
            if body["success"]!=1:
                raise ValueError(body.get("data"))
            records=body["data"]["transactions"]
            frame=pd.DataFrame(records,columns=["transaction_id","side","price","amount","executed_at"])
            frame.columns=COLS
            if not len(frame):
                frame=frame.astype({"transaction_id":"int64","executed_at_ms":"int64"})
            frame=frame.sort_values(["executed_at_ms","transaction_id"],ignore_index=True)
            validate(frame,day)
            break
        except (requests.RequestException,ValueError,KeyError):
            if attempt==3: raise
            time.sleep(2**attempt)
    path=files[0] if files else DEST/(stem+(".parquet" if pyarrow else ".csv.gz"))
    suffix="".join(path.suffixes)
    tmp=path.with_name(stem+f".{os.getpid()}.part"+suffix)
    if path.suffix==".parquet":
        frame.to_parquet(tmp,index=False,compression="zstd")
    else:
        frame.to_csv(tmp,index=False,compression="gzip")
    info=validate(read(tmp),day)
    if files:
        backup=path.with_name(path.name+f".invalid.{time.time_ns()}")
        shutil.copyfile(path,backup)
    tmp.replace(path)
    return info


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start",type=date.fromisoformat,default=date(2024,1,1))
    parser.add_argument("--end",type=date.fromisoformat,default=datetime.now(timezone.utc).date()-timedelta(days=1))
    args=parser.parse_args()
    if not args.start<=args.end<datetime.now(timezone.utc).date():
        raise ValueError("Expected closed UTC dates")
    DEST.mkdir(exist_ok=True)
    days=[args.start+timedelta(days=i) for i in range((args.end-args.start).days+1)]
    total=0
    highest=None
    with ThreadPoolExecutor(max_workers=3) as pool:
        for i,(n,lo,hi) in enumerate(pool.map(partition,days),1):
            if n:
                if highest is not None and lo<=highest:
                    raise ValueError(f"Overlapping day ID ranges: {days[i-1]}")
                highest=hi
            total+=n
            if i%100==0 or i==len(days):
                print(f"{i}/{len(days)} validated days, {total} trades through {days[i-1]}",flush=True)


if __name__=="__main__":
    main()
