"""Independently replay every order and reconcile the published scorecard."""
from pathlib import Path
from statistics import mean
from collections import defaultdict
import argparse
import math
import sys
import csv
import json

def read(fp):
    with fp.open(encoding='utf-8-sig',newline='') as f:
        yield from csv.DictReader(f)

def one(directory,prediction,promised,policy_class):
    initial=list(read(directory/"train.csv"))
    key=next(k[7:] for k in initial[0] if k.startswith("demand_"))
    orders=list(read(prediction))
    deliveries=defaultdict(int)
    bad=last_arrival=q=balance=last_demand=0
    profit=holding=total_sales=total_units=0
    for k,(info,order) in enumerate(zip(read(directory/"test.csv"),orders,strict=True)):
        price=float(info["profit_"+key])
        cost=float(info["holding_cost_"+key])
        if k==0:
            series=[(x["exact_dates_"+key],float(x["demand_"+key])) for x in initial]
            policy=policy_class("anonymous",series,promised,price,cost,info.get("description_"+key))
            first_price=price
        assert k+1==int(order["period"])
        q=policy.get_order(k+1,info.get("exact_dates_"+key,""),balance,
                           sum(deliveries.values())+bad,last_demand,q,last_arrival,price,cost)
        assert isinstance(q,int) and q>=0
        assert q==int(order['order_quantity']), f"action mismatch in {prediction} at {k+1}"
        lead=float(info["lead_time_"+key])
        if math.isfinite(lead):
            deliveries[k+int(lead)]+=q
        else:
            bad+=q
        last_arrival=deliveries.pop(k,0)
        balance+=last_arrival
        last_demand=float(info["demand_"+key])
        sold=min(balance,last_demand)
        balance-=sold
        holding+=cost*balance
        profit+=price*sold
        total_sales+=sold
        total_units+=last_demand
    return max((profit-holding)/(total_units*first_price),0),total_sales/total_units,len(orders)

def replay(args):
    sys.path.insert(0,str(args.eval.resolve()))
    from policy import WindowStock
    official=json.loads((args.out/"scores.json").read_text())
    results=args.out/"results"
    by_group=defaultdict(list)
    n=0
    for path in sorted(results.rglob("results.csv")):
        rel=path.parent.relative_to(results)
        name="/".join(rel.parts[:2])
        lead={"lead_time_0":0,"lead_time_4":4,"lead_time_stochastic":2}[rel.parts[1]]
        value,fill,periods=one(args.benchmark/rel,path,lead,WindowStock)
        by_group[name].append((value,fill))
        n+=periods
    assert set(by_group)==set(official["batches"]) and len(by_group)==6 and n==64200
    scores=[]
    for g,entries in by_group.items():
        vals,fill=zip(*entries)
        scores.extend(vals)
        rows=official["batches"][g]
        assert len(vals)==rows["num_instances"]
        assert abs(mean(vals)-rows["score"])<1e-12
        assert abs(mean(fill)-rows["service_level_mean"])<1e-12
        print(g,len(vals),mean(vals),flush=True)
    assert len(scores)==1320 and abs(mean(scores)-official["overall_score"])<1e-12
    print(f"Verified {n:,} decisions on {len(scores):,} instances. Mean normalized reward {mean(scores):.15f}.")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--eval",type=Path,default=Path("eval"))
    p.add_argument("--benchmark",type=Path,default=Path("benchmark"))
    p.add_argument("--out",type=Path,default=Path("WindowStock"))
    replay(p.parse_args())
