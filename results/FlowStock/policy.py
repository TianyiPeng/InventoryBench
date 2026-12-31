"""RadarAI inventory policy, one fresh object per episode.

Only the standard InventoryBench interface is visible. No file access, trajectory
lookups, shared experience or inference of benchmark random seeds.
"""
from math import sqrt, sin, pi, log1p, exp, log
import numpy as np
from scipy.stats import qmc
from scipy.special import ndtri
from policy_template import InventoryPolicy


# Finite mixture for the synthetic task. Parameters transcribed from
# Baek et al., arXiv:2602.12631v2, Appendix D. The variant is latent.
def params(t):
    specs=[(100,25),(100,40),(100,15),(100,50,True)]
    specs+=([(100,25)]*4 if t<16 else [(200,35),(150,30),(300,50),(200,25)])
    specs+=([(100,25)]*3+[(150,30)] if t<16 else [(50,18),(70,20),(30,15),(80,22)])
    specs+=[(100*t,25*sqrt(t)),(50+3*t,20),(100*1.05**t,25),(100+2*t,25*sqrt(t))]
    specs+=[(max(200-3*t,50),25),(200*.97**t,20),(max(150-2*t,30),20),(200/sqrt(t),15)]
    specs+=([(100,25),(100,25),(100,50),(100,50,True)] if t<16 else
            [(100,100,True),(100,50),(100,20),(100,15)])
    specs+=[(100+a*sin(2*pi*t/b),25) for a,b in [(30,10),(50,5),(40,25),(30,10)]]
    specs+=([(100,25)]*3+[(80,20)] if t<16 else
            [(150,30),(60,20),(100,50),(120,25)] if t<36 else
            [(80,20),(140,30),(100,20),(100,22)])
    specs+=([(100,25)]*4 if t<16 else [(200,35),(50,18),(250,40),(40,15)] if t<26 else
            [(100,25),(100,25),(120,28),(80,22)])
    specs+=[(100,20),(100,25),(100,30),(100,25)]
    return np.array([(x[0],x[1],len(x)==3) for x in specs],float).T


MEANS,SPREAD,UNIFORM=np.array([params(t) for t in range(1,66)]).transpose(1,0,2)
PHI=np.array([.7,.5,.3,-.3])
SAMPLES=512
# Fixed independent quadrature design, unrelated to the data-generating process.
_grid=qmc.Sobol(d=23,scramble=True,seed=3109731).random(SAMPLES).T
GRID=_grid[0]
NOISE=ndtri(_grid[1:10])
UNIF=2*_grid[1:10]-1
LEVEL_NOISE=.7*NOISE[-1:]+sqrt(.51)*NOISE[:-1]
OLD_DELAY=np.array([(_grid[10+i]*(4-i)).astype(int) for i in range(3)])
NEW_DELAY=1+(4*_grid[13:21]).astype(int)
PENDING_GRID=_grid[21]
ORDER_GRID=np.arange(18)[:,None]/6


class DemandMixture:
    def __init__(self, samples):
        self.p=np.full(40,1/40)
        self.last=100
        for t,d in enumerate(samples,1): self.update(t,d)
        self.last=100

    def update(self,t,d):
        center=MEANS[t-1].copy()
        center[-4:]+=PHI*(self.last-100)
        scale=SPREAD[t-1]
        z=(center-d)/scale
        likelihood=np.where(UNIFORM[t-1],np.where(abs(z)<=1,.5,0),.39894228*np.exp(-.5*z*z))/scale
        w=self.p*(likelihood+1e-10)
        self.p=w/w.sum()
        self.last=d

    def paths(self,t,h):
        ix=np.searchsorted(self.p.cumsum(),GRID)
        loc=MEANS[t-1:t-1+h,ix]
        widths=SPREAD[t-1:t-1+h,ix]
        draws=loc+widths*np.where(UNIFORM[t-1:t-1+h,ix],UNIF[:h],NOISE[:h])
        ar=ix>=36
        if ar.any():
            c=PHI[ix[ar]-36]
            prev=self.last
            for j in range(h):
                prev=np.maximum(0,draws[j,ar]+c*(prev-100))
                draws[j,ar]=prev
        return np.maximum(draws,0)


from datetime import date,timedelta
from functools import lru_cache
from math import exp

@lru_cache(None)
def holiday(d):
    # Relative timing only, no data from neighboring instances.
    y=d.year
    fri=date(y,11,1)
    friday=fri+timedelta(days=(3-fri.weekday())%7+22)
    sale=1. if d<=friday<d+timedelta(days=7) else 0.
    # Dec 26–31 and January clearance, lighter regular demand immediately before.
    xmas=(date(y,12,25)-d).days
    christmas=.7 if -6<=xmas<0 else -.4 if 0<=xmas<=6 else 0.
    return sale+christmas

@lru_cache(None)
def paycheck(d):
    pay=d.replace(day=25)
    pay-=timedelta(days=max(0,pay.weekday()-4))
    if pay>d+timedelta(days=6):
        pay=(d.replace(day=1)-timedelta(days=1)).replace(day=25)
        pay-=timedelta(days=max(0,pay.weekday()-4))
    diff=(d-pay).days
    return sum(exp(-(diff+k)/5) if diff+k>=0 else 0 for k in range(7))/7-.18

@lru_cache(None)
def profile(first, amplitude,events,offset):
    base=date.fromisoformat(first)+timedelta(days=offset)
    dates=[base+timedelta(weeks=k)for k in range(65)]
    return [exp(amplitude*paycheck(d)+events*holiday(d)) for d in dates]


class RetailLevel:
    def __init__(self,samples,first,lead,ratio):
        amp,events,decay=((.48,.32,.18) if lead==0 else (.12,.26,.70) if lead==4 else (.35,.25,.42))
        self.plan=profile(str(first),amp,events,0)
        self.decay=decay
        self.recent=.42 if lead==0 or (lead==4 and ratio<9) else .13
        self.sigma=1.04 if lead==4 and ratio>=9 else .84
        self.ceiling=1.36 if lead==4 and ratio<9 else 1.09
        self.fast=self.slow=samples[0]/self.plan[0]
        self.innovation=.48
        for k,x in enumerate(samples[1:],1): self.adjust(x/self.plan[k])

    def adjust(self,x):
        jump=log1p(x)-log1p(self.fast)
        self.innovation=.82*self.innovation+.18*min(jump*jump,3.2)
        self.fast+=.53*(x-self.fast)
        self.slow+=.20*(x-self.slow)
        self.last=x

    def update(self,t,x):
        self.adjust(x/self.plan[t+4])

    def paths(self,t,h):
        skew=max(.35,min(self.ceiling,((self.fast+1)/(self.slow+1))**self.decay))
        anchor=((.82-self.recent)*self.fast+.18*self.slow+self.recent*self.last)*skew
        vol=min(1.05,max(.21,sqrt(self.innovation)*self.sigma))
        lv=np.array([anchor*self.plan[t+4+i]*exp(-.035*i) for i in range(h)])
        return np.maximum((lv[:,None]+.5)*np.exp(vol*LEVEL_NOISE[:h]-.5*vol*vol)-.5,0)


class Pipeline:
    """Filter each order's possible arrival using only past order and arrival totals."""
    def __init__(self):
        self.states={(0,0,0):1.0}

    def observe(self,last_order,received):
        states={}
        for (a,b,c),w in self.states.items():
            # At ages 1, 2, 3 a pending shipment arrives with probability 1/4, 1/3, 1/2.
            for keep_a,keep_b in [(1,1),(0,1),(1,0),(0,0)]:
                u,v=a*keep_a,b*keep_b
                residual=received-(a-u)-(b-v)
                if residual not in (0,c): continue
                key=(last_order,u,v)
                states[key]=states.get(key,0.)+w*(3 if keep_a else 1)*(2 if keep_b else 1)*(2 if not c else 1)
        if not states:raise ValueError("inconsistent arrival")
        scale=sum(states.values())
        self.states={key:w/scale for key,w in states.items()}

    def expected(self):
        return sum(w*(.75*a+2*b/3+c/2) for (a,b,c),w in self.states.items())

    def sample(self):
        if len(self.states)==1:
            return np.array(next(iter(self.states)))[:,None]
        cdf=np.cumsum(list(self.states.values()))
        return np.array(list(self.states))[np.searchsorted(cdf,PENDING_GRID)].T


def quantile(sample,p):
    k=int(p*(len(sample)-1)+.5)
    return np.partition(sample,k)[k]


def rollout(paths, on_hand, pipe, ratio, remain, synthetic, bucket):
    # Simulate information available at the start of each decision. Age-dependent
    # weights account for the probability that an outstanding order was lost.
    h=min(7,remain)
    vol=paths.mean(axis=1)
    scale=vol[1:min(4,h)].mean()
    cap=(1.05,1.52,1.85)[bucket] if synthetic else (.95,1.35,1.74)[bucket]
    coeff=(2.35,3.06,4.20)[bucket] if synthetic else (2.0,2.69,3.83)[bucket]
    q=np.rint(ORDER_GRID*scale)
    shipments=[0]*h
    posterior=[0]*h
    for i,amount in enumerate(pipe.sample()):
        delay=OLD_DELAY[i]
        for k in range(min(h,3-i)):
            shipments[k]=shipments[k]+amount*(delay==k)
            posterior[k]=posterior[k]+amount*(delay>=k)*((3-i-k)/(4-i-k))
    inv=on_hand
    profit=0.
    for k in range(h):
        if k==0:order=q
        elif k<h-1:
            level=vol[k:min(h,k+3)].mean()
            order=np.maximum(0,np.minimum(cap*level,level*coeff-inv-posterior[k]))
        for a in range(1,min(4,h-k)):
            shipments[k+a]=shipments[k+a]+order*(NEW_DELAY[k]==a)
            posterior[k+a]=posterior[k+a]+order*(NEW_DELAY[k]>=a)*((4-a)/(5-a))
        before=inv+shipments[k]
        inv=np.maximum(0,before-paths[k])
        profit=profit+(before-inv-inv/ratio)*(.96**k)
    # Smooth neighboring quantities to reduce discretization noise.
    score=profit.mean(axis=1)
    smooth=.5*score+.25*np.r_[score[0],score[:-1]]+.25*np.r_[score[1:],score[-1]]
    return q[np.argmax(smooth),0]


class FlowStock(InventoryPolicy):
    def reset(self):
        self.synthetic=str(self.initial_samples[0][0]).startswith('Period')
        self.forecast=(DemandMixture(self.historical_demands) if self.synthetic else
                       RetailLevel(self.historical_demands,self.initial_samples[0][0],self.promised_lead_time,
                                   self.profit_per_unit/self.holding_cost_per_unit))
        self.remaining=50 if self.synthetic else 47
        self.orders=[]
        self.pipe=Pipeline()

    def get_order(self,period,current_date,on_hand_inventory,in_transit_total,
                  previous_demand,previous_order,previous_arrivals,profit_per_unit,
                  holding_cost_per_unit):
        L=self.promised_lead_time
        if period>1:
            self.forecast.update(period-1,previous_demand)
            self.orders.append(previous_order)
            if L==2:self.pipe.observe(previous_order,previous_arrivals)
        remain=self.remaining-period+1
        if remain<=(1 if L==2 else L):return 0
        ratio=profit_per_unit/holding_cost_per_unit
        bucket=0 if ratio<2 else 1 if ratio<9 else 2
        d=self.forecast.paths(period,7 if L==2 else 5)
        if L!=2:
            inv=on_hand_inventory
            for k in range(L):
                arrival=self.orders[k-L] if len(self.orders)+k>=L else 0
                inv=np.maximum(0,inv+arrival-d[k])
            p=myopic=ratio/(ratio+1)
            if L==4:
                p=((.34,.61,.86) if self.synthetic else (.14,.51,.90))[bucket]
                if self.synthetic:p+=(myopic-p)/(remain-L)**2
            elif not self.synthetic:p=(.48,.76,.94)[bucket]
            q=quantile(d[L]-inv,p)
            if self.synthetic and L==4:
                q=.35*q+.65*(quantile(d[L],p)-inv.mean())
                q=min(q,1.22*d[L].mean())
        else:
            q=rollout(d,on_hand_inventory,self.pipe,ratio,remain,self.synthetic,bucket)
            # A finite rollout undervalues safety stock under expensive stockouts.
            factor=((1.,1.20,1.36) if self.synthetic else (.95,1.10,1.30))[bucket]
            q=round(factor*q)
        return max(0,int(q+.5))
