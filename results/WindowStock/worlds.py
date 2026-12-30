"""Independent training worlds. No released trajectories are read."""
import numpy as np
from signals import PHI, STATS, SEASONS, CALENDAR, WEEK, Retail, Synthetic

def synthetic(rng,size):
    # Independent training/test innovations conditional on one latent family.
    cls=rng.integers(40,size=size)
    def sample(n):
        before=np.full(size,100.)
        out=[]
        for j in range(n):
            mu,s=STATS[j][:,cls]
            v=mu+PHI[cls]*(before-100)
            noise=np.where(s>=0,rng.normal(size=size)*s,rng.uniform(-1,1,size)*s)
            before=np.maximum(0,np.rint(v+noise))
            out.append(before)
        return np.stack(out,axis=1)
    train=sample(5)
    return Synthetic(train),sample(50)

def retail(rng,n):
    """Broad retail prior with switching levels, trends, seasonality and promotions."""
    r=lambda a,b:rng.uniform(a,b,n)
    groups=rng.choice(5,n,p=[.45,.06,.10,.19,.20])
    pace=rng.normal(.0,.006,n)
    annual=np.exp(rng.normal(4.61,.68,n)).clip(22,790)
    season=SEASONS[groups,:52]*r(-.1,1.8)[:,None]
    angles=(WEEK[:52]+r(-26,26)[:,None])*np.pi/26
    season+=np.cos(angles)*r(0,.72)[:,None]
    season+=np.sin(angles*2)*r(0,.3)[:,None]
    scale=rng.uniform(.7,1.3,n)
    calendar=CALENDAR[None,:52]*scale[:,None]
    # Some retailers have strong seasonal demand or release a product mid-cycle.
    sales=np.zeros((n,52))
    for _ in range(2):
        center=r(0,53)
        strength=r(-.65,1.35)*(r(0,1)<.56)
        width=r(.8,5)
        sales+=strength[:,None]*np.exp(-((WEEK[:52]-center[:,None])/width[:,None])**2)
    drift_sd=r(.035,.22)
    week_sd=r(.075,.26)
    bump_chance=r(.012,.10)
    demand=[]
    state=np.zeros(n)
    shock=np.zeros(n)
    rate=np.zeros(n)
    for j in range(52):
        rate=.67*rate+.60*drift_sd*rng.standard_normal(n)
        jump=np.where(rng.random(n)<bump_chance,rng.normal(0,.72,n),0.)
        state=(.86*state+rate+jump+.78*drift_sd*rng.standard_normal(n)).clip(-2.8,1.9)
        shock=.35*shock+rng.normal(size=n)*week_sd
        promo=np.where(rng.random(n)<.047,rng.normal(.27,.53,n),0.)
        demand.append(state+shock+promo)
    z=np.stack(demand,axis=1)+season+calendar+sales+pace[:,None]*(WEEK[:52]-25)
    # Independent levels. The broad scale distribution approximates active items.
    signal=np.exp(np.clip(z,-3.,2.9))*annual[:,None]
    new=rng.random(n)<.14
    signal[new,:2]*=rng.uniform(0,.2,(int(new.sum()),1))
    counts=rng.poisson(signal).astype(float)
    return Retail(counts[:,:5],groups),counts[:,5:]

def dataset(kind,seed,size):
    rng=np.random.default_rng(seed)
    base=retail if kind=="retail" else synthetic
    acc=[]
    for offset in range(0,size,1024):
        obs,demand=base(rng,min(size-offset,1024))
        sig=[]
        for t,v in enumerate(demand.T):
            sig.append(obs.signal(t))
            obs.observe(t,v)
        acc.append(np.concatenate((np.stack(sig,axis=1),demand[:,:,None]),axis=2).astype(np.float32))
    return np.concatenate(acc)
