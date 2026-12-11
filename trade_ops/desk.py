"""Local paper order desk. CLI and Python share the same transactional API."""
import argparse
import hashlib
import json
import sqlite3
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from zoneinfo import ZoneInfo

if __package__:
    from .us_etf_calendar import next_settlement
else:
    from us_etf_calendar import next_settlement

ROOT = Path(__file__).resolve().parent
ZERO = Decimal(0)


def number(value, positive=False):
    n = Decimal(str(value))
    if not n.is_finite() or n < 0 or (positive and not n):
        raise ValueError("Invalid numeric input")
    return n


def timestamp(value):
    dt = datetime.fromisoformat(value)
    if dt.tzinfo is None:
        raise ValueError("Include UTC offset in timestamps")
    return dt


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def initial(cfg):
    return dict(cash=cfg["capital"], day="", settled=False, halted=False, positions=[],
                orders={}, fills=[], receivables=[], books={}, events=[])


def remaining(order):
    return number(order["qty"])-number(order["filled"])


def active(state):
    return [o for o in state["orders"].values() if o["status"] in ("working","partial")]


def fee(rule, qty, px, effect, liquidity="taker"):
    rates=rule["fee_bps"]
    key=liquidity if "taker" in rates else effect
    return qty*(px*number(rule["multiplier"])*number(rates[key])/10000+
                number(rule.get("fee_per_unit",{}).get(effect,0)))


def collateral(state,cfg):
    total=ZERO
    for lot in state["positions"]:
        rule=cfg["symbols"][lot["symbol"]]
        if cfg["model"]=="futures":
            total+=number(lot["qty"])*number(lot["basis"])*number(rule["multiplier"])*number(rule["margin"])
    return total


def reserve(order,cfg):
    rule=cfg["symbols"][order["symbol"]]
    q,p=remaining(order),number(order["limit"])
    if cfg["model"]=="futures":
        if order["effect"]!="open":
            return ZERO
        # A sell limit can execute higher than its limit. Reserve at the session ceiling.
        ceiling=number(order["ceiling"])
        return q*ceiling*number(rule["multiplier"])*number(rule["margin"])+fee(rule,q,ceiling,"open")
    return q*p+fee(rule,q,p,"buy",order.get("liquidity","taker")) if order["side"]=="buy" else ZERO


def available(state,cfg):
    return Decimal(state["cash"])-collateral(state,cfg)-sum((reserve(o,cfg) for o in active(state)),ZERO)


def eligible(lot,order,day,model):
    if lot["symbol"]!=order["symbol"]:
        return False
    if model!="futures":
        return order["side"]=="sell"
    return (order["effect"]!="open" and lot["side"]!=order["side"] and
            ((lot["day"]==day)==(order["effect"]=="close_today")))


def closing(order,cfg):
    return order["effect"]!="open" if cfg["model"]=="futures" else order["side"]=="sell"


def inventory(state,cfg,order):
    lots=sum((number(l["qty"]) for l in state["positions"] if eligible(l,order,state["day"],cfg["model"])),ZERO)
    frozen=sum((remaining(o) for o in active(state) if
                (o["symbol"],o["side"],o["effect"])==(order["symbol"],order["side"],order["effect"])),ZERO)
    return lots-frozen


def fresh_book(state,symbol,now):
    b=state["books"].get(symbol)
    require(b and b["day"]==state["day"] and not state["settled"],"Open a session and import a current quote")
    require(b["trading"] is True and 0<=(now-timestamp(b["time"])).total_seconds()<=60
            and now<timestamp(b["valid_until"]),"Market closed, halted or quote stale")
    if state.get("windows"):
        require(any(timestamp(a)<=now<timestamp(z) for a,z in state["windows"]),"Outside configured trading session")
    else:
        require(now.date().isoformat()==state["day"],"Advance the UTC spot session")
    return b


def quote(state,cfg,p,now):
    sym=p["symbol"]
    rule=cfg["symbols"][sym]
    require(p["day"]==state["day"] and not state["settled"],"Quote/session mismatch")
    when,until=timestamp(p["time"]),timestamp(p["valid_until"])
    require(0<=(now-when).total_seconds()<=60 and when<until,"Stale or future quote")
    old=state["books"].get(sym)
    require(not old or when>timestamp(old["time"]),"Duplicate/out-of-order quote")
    require(isinstance(p["trading"],bool),"trading must be boolean")
    bid,ask=number(p["bid"],True),number(p["ask"],True)
    require(bid<=ask and (bid<ask or not p["trading"]),"Invalid spread")
    for k in ("bid_size","ask_size"):
        number(p[k])
    if cfg["model"]=="futures":
        lo,hi=number(p["floor"],True),number(p["ceiling"],True)
        require(lo<=bid<=ask<=hi,"Quote outside exchange limits")
        require(lo%number(rule["tick"],True)==0 and hi%number(rule["tick"],True)==0,"Invalid price band")
    require(bid%number(rule["tick"],True)==0 and ask%number(rule["tick"],True)==0,"Off-tick quote")
    state["books"][sym]=dict(p)
    return {"symbol":sym,"time":p["time"],"bid":str(bid),"ask":str(ask)}


def order_request(state,cfg,p,now,commit):
    client=p["id"]
    require(isinstance(client,str) and 0<len(client)<=100,"Invalid client order ID")
    symbol,side=p["symbol"],p["side"]
    rule=cfg["symbols"][symbol]
    effect=p.get("effect",side)
    qty,px=number(p["qty"],True),number(p["limit"],True)
    after=p.get("after",[])
    require(isinstance(after,list) and all(isinstance(x,str) for x in after),"after must be an order ID list")
    intent=dict(id=client,symbol=symbol,side=side,effect=effect,qty=str(qty.normalize()),limit=str(px.normalize()),after=after)
    if cfg["model"]=="spot":
        liquidity=p.get("liquidity","taker")
        require(liquidity in ("maker","taker"),"Expected maker or taker liquidity")
        intent["liquidity"]=liquidity
    prev=state["orders"].get(client)
    if prev:
        require(all(prev.get(k,"taker" if k=="liquidity" else None)==v for k,v in intent.items()),
                "Client ID already used for another order")
        return prev
    require(not state["halted"],"Order entry paused")
    require(all(state["orders"].get(x,{}).get("status")=="filled" for x in after),"Prior legs must be fully filled")
    b=fresh_book(state,symbol,now)
    require(side in ("buy","sell"),"Invalid side")
    require(qty%number(rule["step"],True)==0 and px%number(rule["tick"],True)==0,"Invalid quantity step or price tick")
    require(number(rule["min_qty"],True)<=qty<=number(rule["max_qty"],True),"Outside quantity limits")
    require(abs(px/((number(b["bid"])+number(b["ask"]))/2)-1)<=number(cfg["price_collar"]),
            "Limit price outside local risk collar")
    if cfg["model"]=="futures":
        require(effect in ("open","close_today","close_yesterday"),"Explicit futures offset required")
        require(number(b["floor"])<=px<=number(b["ceiling"]),"Outside exchange price limits")
        if effect=="open":
            require(state["day"]<rule["exit_by"],"Contract is close-only")
            exposure=sum((number(l["qty"]) for l in state["positions"]),ZERO)
            pending_qty=sum((remaining(o) for o in active(state) if o["effect"]=="open"),ZERO)
            require(exposure+pending_qty+qty<=number(cfg["max_lots"]),"Portfolio lot cap exceeded")
            opposite=any(l["symbol"]==symbol and l["side"]!=side for l in state["positions"])
            pending=any(o["symbol"]==symbol and o["side"]!=side and o["effect"]=="open" for o in active(state))
            require(not opposite and not pending,"Close opposite exposure before reversing")
    else:
        require(effect==side,"Cash products only support buy and sell")
    order=dict(intent,day=state["day"],filled="0",status="working",time=now.isoformat(),
               ceiling=b.get("ceiling",str(px)))
    if closing(order,cfg):
        require(inventory(state,cfg,order)>=qty,"Insufficient unreserved position in selected bucket")
    else:
        require(available(state,cfg)>=reserve(order,cfg),"Insufficient free settled funds")
    if commit:
        state["orders"][client]=order
    return order


def consume(state,cfg,o,qty,px):
    """Consume FIFO lots and return gross price movement for a futures close."""
    left,pnl=qty,ZERO
    for lot in state["positions"]:
        if eligible(lot,o,state["day"],cfg["model"]):
            n=min(left,number(lot["qty"]))
            sign=1 if lot["side"]=="buy" else -1
            pnl+=n*(px-number(lot["basis"]))*sign*number(cfg["symbols"][o["symbol"]]["multiplier"])
            lot["qty"]=str(number(lot["qty"])-n)
            left-=n
        if not left: break
    require(not left,"Position reconciliation failed")
    state["positions"]=[x for x in state["positions"] if number(x["qty"])]
    return pnl


def match(state,cfg,p,now):
    symbol=p["symbol"]
    require(not state["halted"],"Matching paused")
    b=fresh_book(state,symbol,now)
    result=[]
    for side in ("buy","sell"):
        level="ask" if side=="buy" else "bid"
        px=number(b[level],True)
        pending=[o for o in active(state) if o["symbol"]==symbol and o["side"]==side]
        pending.sort(key=lambda o:(number(o["limit"])*(-1 if side=="buy" else 1),o["time"]))
        for o in pending:
            if (side=="buy" and px>number(o["limit"])) or (side=="sell" and px<number(o["limit"])):
                break
            rule=cfg["symbols"][symbol]
            step=number(rule["step"],True)
            qty=min(remaining(o),number(b[level+"_size"])//step*step)
            if not qty: break
            cost=fee(rule,qty,px,o["effect"],o.get("liquidity","taker"))
            cash=Decimal(state["cash"])-cost
            if closing(o,cfg):
                profit=consume(state,cfg,o,qty,px)
                if cfg["model"]=="futures":
                    cash+=profit
                elif cfg["model"]=="etf":
                    state["receivables"].append(dict(date=state["settlement_date"],amount=str(qty*px-cost)))
                    cash+=cost
                else: cash+=qty*px
            else:
                if cfg["model"]!="futures": cash-=qty*px
                state["positions"].append(dict(symbol=symbol,side=side,qty=str(qty),day=state["day"],basis=str(px)))
            state["cash"]=str(cash)
            o["filled"]=str(number(o["filled"])+qty)
            o["status"]="partial" if remaining(o) else "filled"
            if not closing(o,cfg):
                require(available(state,cfg)>=0,"Updated fill would exceed available funds")
            b[level+"_size"]=str(number(b[level+"_size"])-qty)
            fill=dict(fill_id=len(state["fills"])+1,order=o["id"],symbol=symbol,side=side,effect=o["effect"],
                      qty=str(qty),price=str(px),fee=str(cost),time=now.isoformat(),quote_time=b["time"])
            if cfg["model"]=="spot":
                fill["liquidity"]=o.get("liquidity","taker")
            state["fills"].append(fill)
            result.append(fill)
    return result


def stop_orders(state,status):
    for order in active(state): order["status"]=status


def roll_plan(state,cfg,p):
    require(cfg["model"]=="futures","Futures only")
    old,new=p["old"],p["new"]
    require(old!=new and new in cfg["symbols"] and state["day"]<cfg["symbols"][new]["exit_by"],"Invalid roll target")
    require(not any(o["symbol"] in (old,new) for o in active(state)),"Resolve existing orders first")
    require(not any(l["symbol"]==new for l in state["positions"]),"New contract already has exposure")
    lots=[l for l in state["positions"] if l["symbol"]==old]
    require(lots,"No old contract position")
    close_side="sell" if lots[0]["side"]=="buy" else "buy"
    legs=[]
    for today,offset in ((True,"close_today"),(False,"close_yesterday")):
        n=sum((number(l["qty"]) for l in lots if (l["day"]==state["day"])==today),ZERO)
        if n: legs.append(dict(id=p["id"]+"-"+offset,symbol=old,side=close_side,effect=offset,qty=str(n),limit=p["old_limit"]))
    deps=[l["id"] for l in legs]
    legs.append(dict(id=p["id"]+"-new",symbol=new,side=lots[0]["side"],effect="open",
                     qty=str(sum(number(l["qty"]) for l in lots)),limit=p["new_limit"],after=deps))
    return {"draft_only":True,"legs":legs}


def holdings(state):
    totals={}
    for lot in state["positions"]:
        key=lot["symbol"]
        totals[key]=totals.get(key,ZERO)+number(lot["qty"])*(1 if lot["side"]=="buy" else -1)
    return totals


def target_plan(state,cfg,p,now):
    """Return the next executable stage; re-plan after fills or settlement."""
    direction=int(p["direction"])
    require(direction in (-1,0,1),"Expected -1, 0, or 1")
    require(not active(state),"Cancel or finish outstanding orders before a signal transition")
    futures=cfg["model"]=="futures"
    target=(p["symbol"] if futures else cfg.get("long")) if direction else None
    if direction<0 and not futures: target=cfg.get("inverse")
    desired_side="sell" if futures and direction<0 else "buy"
    legs=[]
    def leg(sym,side,effect,n):
        book=fresh_book(state,sym,now)
        rule=cfg["symbols"][sym]
        qty=min(n,number(rule["max_qty"]))
        item=dict(id=p["id"]+"-"+str(len(legs)+1),symbol=sym,side=side,effect=effect,
                  qty=str(qty),limit=book["ask"] if side=="buy" else book["bid"])
        order_request(state,cfg,item,now,False)
        legs.append(item)
    buckets={}
    for l in state["positions"]:
        if l["symbol"]==target and l["side"]==desired_side: continue
        offset=("close_today" if l["day"]==state["day"] else "close_yesterday") if futures else "sell"
        key=(l["symbol"],"sell" if l["side"]=="buy" else "buy",offset)
        buckets[key]=buckets.get(key,ZERO)+number(l["qty"])
    for key,n in buckets.items(): leg(*key,n)
    if legs: return dict(stage="close_then_replan",legs=legs)
    if target and not state["positions"]:
        rule=cfg["symbols"][target]
        book=fresh_book(state,target,now)
        if futures: qty=number(p.get("qty","1"),True)
        else:
            step=number(rule["step"],True)
            ask=number(book["ask"],True)
            qty=(available(state,cfg)/(ask+fee(rule,Decimal(1),ask,"buy"))//step)*step
        if qty<number(rule["min_qty"]): return dict(stage="wait_for_funds",legs=[])
        leg(target,desired_side,"open" if futures else "buy",qty)
    return dict(stage="open" if legs else "hold",legs=legs)


def action(state,cfg,cmd,p,now):
    if cmd=="session":
        day=date.fromisoformat(p["day"])
        if day.isoformat()==state["day"]:
            if cfg["model"]=="etf" and "settlement_date" in p:
                require(p["settlement_date"]==state["settlement_date"]==next_settlement(day).isoformat(),
                        "Expected the next US equity settlement business day")
            return {"day":state["day"],"settled":state["settled"]}
        require(day.isoformat()>state["day"],"Trading day must advance")
        require(cfg["model"]!="futures" or not state["day"] or state["settled"],"Settle prior futures session first")
        windows=p.get("windows",[])
        if cfg["model"]!="spot":
            require(isinstance(windows,list) and windows,"Supply this trading day's exchange session windows")
            for a,z in windows:
                start,end=timestamp(a),timestamp(z)
                require(start<end and end-start<=timedelta(hours=24)
                        and abs((start.date()-day).days)<=5 and abs((end.date()-day).days)<=5,
                        "Invalid trading session window")
        else:
            require(not windows and day==now.date(),"Use current UTC date for spot")
        if cfg["model"]=="etf":
            market_zone=ZoneInfo("America/New_York")
            require(day<=now.astimezone(market_zone).date(),"Cannot advance to a future ETF session")
            require(all(timestamp(a).astimezone(market_zone).date()==day
                        and timestamp(z).astimezone(market_zone).date()==day for a,z in windows),
                    "ETF session windows must match New York trading date")
            settle=date.fromisoformat(p["settlement_date"])
            require(settle==next_settlement(day),"Expected the next US equity settlement business day")
            state["settlement_date"]=settle.isoformat()
        stop_orders(state,"expired")
        for item in state["receivables"][:]:
            if item["date"]<=day.isoformat():
                state["cash"]=str(Decimal(state["cash"])+Decimal(item["amount"]))
                state["receivables"].remove(item)
        state.update(day=day.isoformat(),settled=False,books={},windows=windows)
        return {"day":state["day"]}
    if cmd=="quote": return quote(state,cfg,p,now)
    if cmd in ("preview","submit"): return order_request(state,cfg,p,now,cmd=="submit")
    if cmd=="match": return match(state,cfg,p,now)
    if cmd=="roll-plan": return roll_plan(state,cfg,p)
    if cmd=="target-plan": return target_plan(state,cfg,p,now)
    if cmd=="corporate-action":
        require(cfg["model"]=="etf" and p["ex_date"]==state["day"],"Set the ETF ex-date session first")
        symbol=p["symbol"]
        require(symbol in cfg["symbols"],"Unknown ETF")
        done=state.setdefault("corporate_actions",{})
        key=symbol+"@"+state["day"]
        if key in done:
            require(done[key]==p,"Different terms already applied")
            return {"already_applied":key}
        require(not any(o["day"]==state["day"] and o["symbol"]==symbol for o in state["orders"].values()),
                "Apply action before placing orders for this ETF on ex-date")
        split=number(p.get("split","1"),True)
        dividend=number(p.get("dividend","0"))
        pay=date.fromisoformat(p["pay_date"])
        require(pay.isoformat()>=state["day"],"Invalid payable date")
        lots=[l for l in state["positions"] if l["symbol"]==symbol]
        if lots:
            shares=sum((number(l["qty"]) for l in lots),ZERO)
            basis=sum(number(l["basis"])*number(l["qty"]) for l in lots)/(shares*split)
            new=shares*split
            step=number(cfg["symbols"][symbol]["step"],True)
            fraction=new%step
            credit=new*dividend
            if fraction: credit+=fraction*number(p["cash_in_lieu_price"],True)
            state["positions"]=[l for l in state["positions"] if l["symbol"]!=symbol]
            if new>fraction:
                state["positions"].append(dict(symbol=symbol,side="buy",day=state["day"],qty=str(new-fraction),basis=str(basis)))
            if credit:
                if pay.isoformat()==state["day"]: state["cash"]=str(Decimal(state["cash"])+credit)
                else: state["receivables"].append(dict(date=pay.isoformat(),amount=str(credit)))
        done[key]=p
        return {"applied":key}
    if cmd=="reconcile":
        expected={s:Decimal(str(q)) for s,q in p["net_positions"].items()}
        actual=holdings(state)
        diffs={s:str(actual.get(s,ZERO)-expected.get(s,ZERO)) for s in actual.keys()|expected.keys()
               if actual.get(s,ZERO)!=expected.get(s,ZERO)}
        cash_diff=Decimal(state["cash"])-Decimal(str(p["cash"]))
        amounts={"free":available(state,cfg),"margin":collateral(state,cfg),
                 "reserved":sum((reserve(o,cfg) for o in active(state)),ZERO)}
        amount_diffs={k:str(v-Decimal(str(p[k]))) for k,v in amounts.items()
                      if k in p and v!=Decimal(str(p[k]))}
        pending_diffs={}
        if "pending_by_date" in p:
            by_date={}
            for item in state["receivables"]:
                due=item["date"]
                by_date[due]=by_date.get(due,ZERO)+Decimal(item["amount"])
            expected_pending=p["pending_by_date"]
            for due in by_date.keys()|expected_pending.keys():
                diff=by_date.get(due,ZERO)-Decimal(str(expected_pending.get(due,0)))
                if diff: pending_diffs[due]=str(diff)
        return dict(matches=not any((diffs,cash_diff,amount_diffs,pending_diffs)),
                    net_position_differences=diffs,cash_difference=str(cash_diff),
                    amount_differences=amount_diffs,pending_differences=pending_diffs)
    if cmd=="cancel":
        order=state["orders"][p["id"]]
        if order["status"] in ("working","partial"): order["status"]="cancelled"
        return order
    if cmd in ("halt","resume"):
        if cmd=="halt": stop_orders(state,"cancelled")
        state["halted"]=cmd=="halt"
        return {"halted":state["halted"]}
    if cmd=="settle":
        require(cfg["model"]=="futures" and p["day"]==state["day"] and not state["settled"],"Invalid settlement day")
        require(now>=max(timestamp(z) for _,z in state["windows"]),"Wait for the final futures session close")
        stop_orders(state,"expired")
        for lot in state["positions"]:
            rule=cfg["symbols"][lot["symbol"]]
            require(state["day"]<rule["exit_by"],"Exit deadline missed; inspect outstanding position")
            px=number(p["prices"][lot["symbol"]],True)
            sign=1 if lot["side"]=="buy" else -1
            pnl=sign*(px-number(lot["basis"]))*number(lot["qty"])*number(rule["multiplier"])
            state["cash"]=str(Decimal(state["cash"])+pnl)
            lot["basis"]=str(px)
        state["settled"]=True
        return {"settled_cash":state["cash"],"free":str(available(state,cfg))}
    if cmd in ("orders","fills","events"): return state[cmd]
    if cmd=="account":
        marked=Decimal(state["cash"])+sum((Decimal(x["amount"]) for x in state["receivables"]),ZERO)
        marks={}
        for lot in state["positions"]:
            symbol=lot["symbol"]
            book=state["books"].get(symbol)
            if not book:
                marked=None
                break
            price=number(book["bid" if lot["side"]=="buy" else "ask"])
            marks[symbol]={"price":str(price),"asof":book["time"]}
            if cfg["model"]=="futures":
                marked+=(price-number(lot["basis"]))*number(lot["qty"])*number(cfg["symbols"][symbol]["multiplier"])*(1 if lot["side"]=="buy" else -1)
            else: marked+=price*number(lot["qty"])
        return dict(model=cfg["model"],currency=cfg["currency"],day=state["day"],settled=state["settled"],
                    cash=state["cash"],free=str(available(state,cfg)),margin=str(collateral(state,cfg)),
                    reserved=str(sum((reserve(o,cfg) for o in active(state)),ZERO)),positions=state["positions"],
                    marked_equity=str(marked) if marked is not None else None,marks=marks,
                    pending_cash=state["receivables"],halted=state["halted"])
    raise ValueError("Unknown command")


def execute(profile,cmd,p=None):
    """One explicit foreground action, serialized across CLI/Python callers."""
    path=Path(profile).resolve()
    raw=path.read_bytes()
    cfg=json.loads(raw)
    account=cfg["account"]
    require(account.isascii() and account.replace("_","").isalnum(),"Invalid account name")
    folder=ROOT/"paper_accounts"
    folder.mkdir(exist_ok=True)
    db=sqlite3.connect(folder/(account+".sqlite"),timeout=10)
    try:
        db.execute("BEGIN IMMEDIATE")
        db.execute("CREATE TABLE IF NOT EXISTS ledger(id INTEGER PRIMARY KEY,profile TEXT,state TEXT)")
        record=db.execute("SELECT profile,state FROM ledger WHERE id=1").fetchone()
        digest=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()
        if record: require(record[0]==digest,"Profile changed; choose a new paper account name")
        state=json.loads(record[1]) if record else initial(cfg)
        now=datetime.now(timezone.utc)
        result=action(state,cfg,cmd,p or {},now)
        if cmd not in ("account","events","orders","fills","preview","roll-plan","target-plan","reconcile"):
            state["events"].append(dict(time=now.isoformat(),command=cmd,input=p or {}))
            db.execute("INSERT OR REPLACE INTO ledger VALUES(1,?,?)",(digest,json.dumps(state)))
        db.commit()
        return result
    finally: db.close()


def public_spot():
    from adapters import bitbank_book
    return bitbank_book()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile",help="futures, spot, etf or profile JSON path")
    parser.add_argument("command",choices="account orders fills events session quote refresh preview submit cancel match halt resume settle corporate-action broker-draft cancel-draft roll-plan target-plan reconcile".split())
    parser.add_argument("fields",nargs="*",help="key=value fields; or @input.json")
    args=parser.parse_args()
    cfg=(ROOT/"profiles"/(args.profile+".json") if args.profile in ("futures","spot","etf") else Path(args.profile))
    payload={}
    for field in args.fields:
        if field.startswith("@"): payload.update(json.loads(Path(field[1:]).read_text(encoding="utf-8-sig")))
        else:
            k,v=field.split("=",1)
            payload[k]=v
    cmd=args.command
    if cmd=="cancel-draft":
        from adapters import cancel_draft
        print(json.dumps(cancel_draft(json.loads(cfg.read_text()),payload),indent=2))
        return
    if cmd=="refresh":
        require(json.loads(cfg.read_text())["model"]=="spot","refresh is for bitbank BTC/JPY")
        payload=public_spot()
        cmd="quote"
    result=execute(cfg,"preview" if cmd=="broker-draft" else cmd,payload)
    if cmd=="broker-draft":
        from adapters import broker_draft
        result=broker_draft(json.loads(cfg.read_text()),result)
    print(json.dumps(result,indent=2,ensure_ascii=False))


if __name__=="__main__":
    try: main()
    except (ValueError,KeyError,InvalidOperation,OSError,sqlite3.Error) as e:
        raise SystemExit(f"Rejected: {e}")
