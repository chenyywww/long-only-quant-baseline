"""Foreground public bitbank Socket.IO recorder. No order or authentication endpoints."""
import gzip
import json
import msvcrt
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import websocket

DEST=Path(__file__).resolve().parent/"data_live"
ROOMS=("depth_whole_btc_jpy","depth_diff_btc_jpy","transactions_btc_jpy")
URL="wss://stream.bitbank.cc/socket.io/?EIO=4&transport=websocket"


def ms():
    return time.time_ns()//1_000_000


def log(event, **fields):
    with (DEST/"connections.jsonl").open("a",encoding="utf-8") as f:
        f.write(json.dumps(dict(event=event,local_ms=ms(),pid=os.getpid(),**fields))+"\n")


class Hourly:
    def __init__(self):
        self.hour=None
        self.chunk=bytearray()
        self.flushed=time.monotonic()

    def flush(self):
        if self.chunk:
            # Complete gzip members permit validation while recording and after a restart.
            data=gzip.compress(self.chunk,compresslevel=3,mtime=0)
            with (DEST/(self.hour+".jsonl.gz")).open("ab") as out:
                out.write(data)
            self.chunk.clear()
        self.flushed=time.monotonic()

    def append(self, stamp, frame):
        hour=datetime.fromtimestamp(stamp/1000,timezone.utc).strftime("%Y%m%d_%H")
        if hour!=self.hour:
            self.flush()
            self.hour=hour
        self.chunk.extend((json.dumps(dict(received_at_ms=stamp,raw=frame),
                                      separators=(",",":"))+"\n").encode())
        if time.monotonic()-self.flushed>=2 or len(self.chunk)>=1024*1024:
            self.flush()


def record():
    DEST.mkdir(exist_ok=True)
    start=ms()
    stop=DEST/"stop.request"
    def stopping():
        return stop.exists() and stop.stat().st_mtime_ns//1_000_000>=start
    with (DEST/"recorder.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        (DEST/"recorder.pid").write_text(str(os.getpid()),encoding="ascii")
        sink=Hourly()
        gap=start
        delay=1
        log("started",rooms=ROOMS)
        try:
            while not stopping():
                ws=None
                try:
                    ws=websocket.create_connection(URL,timeout=10)
                    hello=ws.recv()
                    if not hello.startswith("0"): raise ValueError("Missing Engine.IO open")
                    h=json.loads(hello[1:])
                    heartbeat=(h["pingInterval"]+h["pingTimeout"])/1000
                    ws.send("40")
                    if not ws.recv().startswith("40"): raise ValueError("Missing Socket.IO connect")
                    for room in ROOMS:
                        ws.send("42"+json.dumps(["join-room",room],separators=(",",":")))
                    ws.settimeout(2)
                    ping=time.monotonic()
                    while not stopping():
                        try:
                            frame=ws.recv()
                            received=ms()
                        except websocket.WebSocketTimeoutException:
                            if time.monotonic()-ping>heartbeat: raise TimeoutError("Engine.IO heartbeat expired")
                            sink.flush()
                            continue
                        if frame.startswith("42"):
                            sink.append(received,frame)
                            if gap is not None:
                                log("receiving",gap_start_ms=gap,gap_end_ms=received)
                                gap=None
                                delay=1
                        elif frame.startswith("2"):
                            ws.send("3"+frame[1:])
                            ping=time.monotonic()
                        elif not frame or frame.startswith(("1","41","44")):
                            raise ConnectionError("Remote closed or rejected connection")
                        if time.monotonic()-ping>heartbeat: raise TimeoutError("Engine.IO heartbeat expired")
                except (websocket.WebSocketException,OSError,ValueError) as exc:
                    if gap is None: gap=ms()
                    log("disconnected",gap_start_ms=gap,reason=str(exc))
                finally:
                    sink.flush()
                    if ws is not None: ws.close(timeout=1)
                if not stopping():
                    for _ in range(delay):
                        if stopping(): break
                        time.sleep(1)
                    delay=min(30,delay*2)
        finally:
            sink.flush()
            log("stopped")


if __name__=="__main__":
    try:
        record()
    except KeyboardInterrupt:
        pass
