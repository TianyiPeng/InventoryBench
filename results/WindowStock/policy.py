"""Causal, deterministic InventoryBench inference. Yihao WANG."""
from functools import lru_cache
from itertools import product
from pathlib import Path
import math
import numpy as np

from policy_template import InventoryPolicy
from signals import Retail, Synthetic, category

class Transit:
    """Posterior over unresolved units by age, conditioned on aggregate receipts."""
    def __init__(self):
        self.prob={(0,0,0):1.}
    def advance(self,order,receipt):
        post={}
        for (a,b,c),w in self.prob.items():
            for x,y,z in product((False,True),repeat=3):
                if a*x+b*y+c*z!=receipt:
                    continue
                key=(int(order),a*(not x),b*(not y))
                # Multipliers proportional to the appropriate conditional hazards.
                post[key]=post.get(key,0.)+w*(1 if x else 3)*(1 if y else 2)
        total=sum(post.values())
        if total<=0:
            raise ValueError("Receipts contradict public supply assumptions")
        self.prob={key:v/total for key,v in post.items()}
        return sum(np.array(k)*v for k,v in self.prob.items())

@lru_cache(maxsize=6)
def weights(domain,lead):
    root=Path(__file__).with_name("controllers")
    paths=sorted(root.glob(f"{domain}_{lead}_*.npz"))
    if not paths:raise FileNotFoundError(f"No controllers for {domain} {lead}")
    result=[]
    for path in paths:
        with np.load(path, allow_pickle=False) as z:
            result.append([z[k].astype(float) for k in
                           ["static.0.weight","static.0.bias","static.2.weight","static.2.bias",
                            "state.weight","head.weight","head.bias"]])
    return result

def decision(static,inv,pipe,lead,cost,index,domain):
    row=static.astype(float)
    t=50 if domain=="synthetic" else 47
    left=t-1-index
    if (left<lead and lead==4) or (left==0 and lead==2):return 0
    # Features available at the start of this period.
    scale=row[0]
    v=row[1:].copy()
    v[:7]-=1.
    v[7:14]-=.25
    if domain=="synthetic":v[14:21]-=.25
    x=np.r_[v,[math.exp(-left/3),math.exp(-left/12),math.exp(-index/4)],np.eye(3)[cost]]
    z=[-.04,.74,1.42][cost]
    ci=inv/scale
    ip=np.asarray(pipe,dtype=float)/scale
    if lead==4:
        estimated=ci
        for lag,known in enumerate(ip):
            estimated=max(0,estimated+known-row[1+lag])
        prior=row[5]+z*row[12]*.8-estimated
    elif lead==2:
        prior=(row[2]+row[3]+row[4])/2.25
        prior=prior-.58*(ci+.75*ip[0]+2/3*ip[1]+.5*ip[2]-1.25)+z*.24
    else:
        prior=row[1]+z*row[8]-ci
    context=np.r_[ci,ip]
    qs=[]
    for w0,b0,w1,b1,ws,w2,b2 in weights(domain,lead):
        hidden=w1@np.tanh(w0@x+b0)+b1+ws@context
        correction=(w2@np.tanh(hidden)+b2).item()
        qs.append(np.logaddexp(0,8*(prior+correction))*scale/8)
    return int(round(float(np.mean(qs))))

class WindowStock(InventoryPolicy):
    def reset(self):
        self.domain="retail" if self.product_description is not None else "synthetic"
        self.signal=(Retail([self.historical_demands],[category(self.product_description)])
                     if self.domain=="retail" else Synthetic([self.historical_demands]))
        self.pipe=np.zeros(4)
        self.transit=Transit()
    def get_order(self,period,current_date,on_hand_inventory,in_transit_total,
                  previous_demand,previous_order,previous_arrivals,
                  profit_per_unit,holding_cost_per_unit):
        if period>1:
            self.signal.observe(period-2,[previous_demand])
        lead=self.promised_lead_time
        if lead==4:
            self.pipe=np.r_[self.pipe[1:],previous_order]
        if lead==2:
            self.pipe[:3]=self.transit.advance(previous_order,previous_arrivals)
        cost=int(np.argmin(abs(np.array([1,4,19])-profit_per_unit/holding_cost_per_unit)))
        return decision(self.signal.signal(period-1)[0],on_hand_inventory,self.pipe,
                        lead,cost,period-1,self.domain)
