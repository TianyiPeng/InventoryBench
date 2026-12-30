"""Sequential demand features for InventoryBench. Yihao WANG.

The public prior follows Baek et al., Appendix D, arXiv:2602.12631.
The 40 candidate processes receive equal prior mass. Their identity is unknown.
"""
from datetime import date, timedelta
import numpy as np
from scipy.special import ndtr

HORIZON = 7
PHI = np.array([0.] * 36 + [.7, .5, .3, -.3])

def laws(t):
    # Each pair gives a mean and standard deviation. Negative second elements
    # encode half-widths of continuous uniform distributions.
    a = (100, 25)
    b = (100, -50)
    regimes = [
        a,(100,40),(100,15),b,
        *([a]*4 if t<=15 else [(200,35),(150,30),(300,50),(200,25)]),
        *([a,a,a,(150,30)] if t<=15 else [(50,18),(70,20),(30,15),(80,22)]),
        (100*t,25*np.sqrt(t)),(50+3*t,20),(100*1.05**t,25),(100+2*t,25*np.sqrt(t)),
        (max(50,200-3*t),25),(200*.97**t,20),(max(30,150-2*t),20),(200/np.sqrt(t),15),
        *([a,a,(100,50),b] if t<=15 else [(100,-100),(100,50),(100,20),(100,15)]),
        *((100+amp*np.sin(2*np.pi*t/k),25) for amp,k in [(30,10),(50,5),(40,25),(30,10)]),
        *([a,a,a,(80,20)] if t<=15 else
          [(150,30),(60,20),(100,50),(120,25)] if t<=35 else
          [(80,20),(140,30),(100,20),(100,22)]),
        *([a]*4 if t<=15 else
          [(200,35),(50,18),(250,40),(40,15)] if t<=25 else
          [a,a,(120,28),(80,22)]),
        (100,20),a,(100,30),a
    ]
    assert len(regimes)==40
    return np.array(regimes).T

STATS = np.array([laws(i+1) for i in range(60)])
FUTURE_VAR = np.where(STATS[:,1]>=0,1.,1/3)*STATS[:,1]**2
NORMAL = np.maximum(STATS[:,1],1)
UNIFORM = np.maximum(-STATS[:,1],1)
LAG = np.arange(HORIZON)[:,None]
PERSISTENCE = PHI**(LAG+1)
VAR_FACTOR = np.cumsum(PHI**(2*LAG),axis=0)

class Synthetic:
    """An independent filter for each row. Input shape is (batch, 5)."""
    def __init__(self, initial):
        x=np.asarray(initial,dtype=float)
        self.log=np.zeros((len(x),40))
        self.last=np.full((len(x),1),100.)
        for i in range(x.shape[1]):
            self.observe(i, x[:,i])
        self.last=np.full_like(self.last,100.)
    def observe(self, index, demand):
        x=np.asarray(demand,dtype=float).reshape(-1,1)
        mu=STATS[index,0]+(self.last-100)*PHI
        d=x-mu
        n=ndtr((d+.5)/NORMAL[index])-np.where(x>0,ndtr((d-.5)/NORMAL[index]),0.)
        w=UNIFORM[index]
        u=np.maximum(np.minimum(d+.5,w)-np.maximum(d-.5,-w),0)/(2*w)
        self.log+=np.log(np.maximum(1e-26,np.where(STATS[index,1]<0,u,n)))
        self.last=x
    def signal(self,index):
        p=np.exp(self.log-np.max(self.log,axis=1,keepdims=True))
        p/=np.sum(p,axis=1,keepdims=True)
        t=slice(index,index+HORIZON)
        level=STATS[t,0]
        var=FUTURE_VAR[t]*VAR_FACTOR
        z=self.last-100
        # Forecast truncated first and second moments, including AR uncertainty.
        normal=STATS[t,1]>0
        sd=np.sqrt(var)
        base=np.where(normal,level*ndtr(level/sd)+sd*np.exp(-.5*(level/sd)**2)/np.sqrt(2*np.pi),level)
        second=np.where(normal,level*base+var*ndtr(level/sd),level**2+var)
        m=p@base.T + z*(p@PERSISTENCE.T)
        v=p@second.T + 200*z*(p@PERSISTENCE.T)+z*z*(p@(PERSISTENCE**2).T)-m*m
        within=np.sqrt(p@var.T)
        sigma=np.sqrt(np.maximum(0,v))
        norm=np.maximum(20,m[:,1:5].mean(1))
        entropy=-np.sum(p*np.log(np.maximum(1e-30,p)),axis=1)
        extras=np.stack((entropy/3,np.max(p,axis=1),p@PHI,self.last[:,0]/norm-1),axis=1)
        return np.column_stack((norm,m/norm[:,None],sigma/norm[:,None],within/norm[:,None],extras))

def make_index():
    dates=[date(2019,1,7)+timedelta(weeks=i) for i in range(60)]
    calendar=[]
    for d in dates:
        # Weak generic hypotheses for monthly payday, sales and major holidays.
        def month_effect(week):
            if week.month==11 and week.day>=25:return .19
            if week.month==12 and week.day<=3:return .12
            if week.month==12 and 21<=week.day<=28:return -.32
            if week.month==12 and week.day>=29:return .10
            if week.month==6 and 18<=week.day<=24:return -.04
            return .0
        cycle=[.04 if 24<=x<=29 else .01 if (x>=30 or x<4) else
               -.03 if 8<=x<=18 else .0 for x in [d.day]]
        calendar.append(month_effect(d)+cycle[0])
    return np.asarray(calendar)
CALENDAR=make_index()
WEEK=np.arange(60)
SEASONS=np.array([
    np.zeros(60),
    .50*np.cos(2*np.pi*(WEEK-23)/52),
    -.37*np.cos(2*np.pi*(WEEK-24)/52),
    -.16*np.cos(2*np.pi*(WEEK-23)/52),
    .19*np.cos(2*np.pi*(WEEK-23)/52)
])

def category(text):
    x=str(text).lower()
    if any(k in x for k in ("swim","bikini","beach","sandal","sun hat","sunhat")):return 1
    if any(k in x for k in ("wool","winter","padded jacket","glove","mittens","scarf","fleece","thermal")):return 2
    if any(k in x for k in ("hoodie","sweatshirt","knitwear","jumper","tights","boots","cardigan")):return 3
    if any(k in x for k in ("shorts","summer","tank top","linen","vest top","strappy","sleeveless")):return 4
    return 0

class Retail:
    def __init__(self,initial,groups):
        x=np.asarray(initial,dtype=float)
        self.history=x.copy()
        self.groups=np.asarray(groups,dtype=int)
        self.initial=(x.mean(1)+5)
        self.season=SEASONS[self.groups]
    def observe(self,index,demand):
        self.history=np.column_stack((self.history,np.asarray(demand)))
    def signal(self,index):
        i=self.history.shape[1]
        f=slice(i,i+HORIZON)
        last=self.history[:,max(i-12,0):]
        recent=last[:,-5:]
        rev=last[:,::-1]
        raw=np.log(last+3)
        # Log-level smoothing limits the influence of a single extreme week.
        fast=np.exp(raw[:,-3:]@np.array([.14,.26,.60]))-3
        short=np.exp(raw[:,-5:].mean(1))-3
        med=np.exp(raw.mean(1))-3
        scale=np.maximum(6,.5*fast+.32*short+.18*med)
        vol=np.minimum(.9,np.std(np.diff(raw,axis=1),axis=1)/1.23)
        adj=self.season[:,f]+CALENDAR[f]
        prev=(self.season[:,i-2:i]+CALENDAR[i-2:i]).mean(1)
        trend=np.log((fast+6)/(med+6))
        growth=.04*np.tanh(2*trend)
        anticipation=adj-prev[:,None]+growth[:,None]
        mean=np.exp(anticipation)
        residual=np.sqrt(.12**2+.8/(scale+2)+.50*vol**2)
        sd=residual[:,None]*np.sqrt(1+.23*np.arange(HORIZON))
        extras=np.column_stack((np.log(scale/90)/2,trend,vol,
            np.log((med+4)/self.initial),np.log((rev[:,:5]+4)/(scale[:,None]+4)),
            np.log((last.mean(1)+4)/(scale+4)), np.log((recent.mean(1)+4)/(scale+4))))
        return np.column_stack((scale,mean,sd,extras))
