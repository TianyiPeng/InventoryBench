"""Fit the causal controllers only on independent simulated worlds.

Run from this directory. The real and synthetic test suites never enter training.
"""
import argparse
from pathlib import Path
import time
import os
os.environ.setdefault("OMP_NUM_THREADS","1")
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
os.environ.setdefault("MKL_NUM_THREADS","1")
import numpy as np
import torch
from torch import nn
from torch.nn.functional import softplus
from worlds import dataset

torch.set_num_threads(1)
torch.set_num_interop_threads(1)

def statics(d,kind):
    count,periods=d.shape[:2]
    a=d[:,:,1:26].clone()
    a[:,:,:7]-=1.
    a[:,:,7:14]-=.25
    if kind=="synthetic":
        a[:,:,14:21]-=.25
    end=(periods-1-torch.arange(periods)).float()
    b=torch.stack((torch.exp(-end/3),torch.exp(-end/12),torch.exp(-torch.arange(periods)/4)),axis=-1)
    return torch.cat((a,b.expand(count,periods,3)),axis=-1)

class Controller(nn.Module):
    def __init__(self,lead):
        super().__init__()
        self.lead=lead
        self.static=nn.Sequential(nn.Linear(31,40),nn.Tanh(),nn.Linear(40,24))
        self.state=nn.Linear(5,24,bias=False)
        self.head=nn.Linear(24,1)
        nn.init.normal_(self.head.weight,std=.004)
        nn.init.zeros_(self.head.bias)
    def forward(self,a,d,cost,delay,round_orders):
        B,T,_=a.shape
        dev=a.device
        h=torch.tensor([1.,.25,1/19],device=dev)[cost]
        z=torch.tensor([-.04,.74,1.42],device=dev)[cost]
        code=torch.eye(3,device=dev)[cost]
        obs=torch.cat((a,code[:,None,:].expand(-1,T,3)),axis=-1)
        latent=self.static(obs).transpose(0,1).contiguous()
        q=torch.zeros_like(h)
        inv=q
        reward=q
        pending=[q]*4
        arrivals=[q]*(T+5)
        for j in range(T):
            row=d[:,j]
            scale=row[:,0]
            ci=inv/scale
            if self.lead==4:
                pipe=[v/scale for v in reversed(pending)]
                estimated=ci
                for lag,known in enumerate(pipe):
                    estimated=torch.relu(estimated+known-row[:,1+lag])
                prior=row[:,5]+z*row[:,12]*.8-estimated
            elif self.lead==2:
                # Under continuous quantities an unresolved shipment is visible
                # from its issue volume and the stream of aggregate receipts.
                pipe=[pending[k]*(delay[:,j-k-1]>=k+1)/scale for k in range(3)]
                prior=(row[:,2]+row[:,3]+row[:,4])/2.25
                prior=prior-.58*(ci+.75*pipe[0]+2/3*pipe[1]+.5*pipe[2]-1.25)+z*.24
                pipe.append(torch.zeros_like(ci))
            else:
                pipe=[torch.zeros_like(ci)]*4
                prior=row[:,1]+z*row[:,8]-ci
            context=torch.stack([ci]+pipe,axis=-1)
            correction=self.head(torch.tanh(latent[j]+self.state(context))).squeeze(1)
            proposal=scale*softplus(prior+correction,beta=8)
            if round_orders:
                proposal=proposal.round()
            if self.lead==2:
                for k in range(1,4):
                    arrivals[j+k]=arrivals[j+k]+proposal*(delay[:,j]==k)
            else:
                arrivals[j+self.lead]=proposal
            supply=inv+arrivals[j]
            inv=torch.relu(supply-row[:,-1])
            reward=reward+supply-(1+h)*inv
            pending=[proposal]+pending[:3]
        return reward/d[:,:,-1].sum(1)
    def export(self,folder,kind,seed):
        name=f"{kind}_{self.lead}_{seed}.npz"
        np.savez(folder/name, **{k:v.detach().numpy() for k,v in self.state_dict().items()})

def fit(train,valid,kind,lead,seed,opt):
    torch.manual_seed(seed)
    start=time.monotonic()
    model=Controller(lead)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.003)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=opt.steps,eta_min=.00022)
    b=opt.batch
    x=statics(train,kind)
    vx=statics(valid,kind)
    vc=torch.arange(len(valid))%3
    vd=torch.randint(1,5,size=valid.shape[:2])
    for step in range(opt.steps+1):
        if step%200==0 or step==opt.steps:
            with torch.inference_mode():
                scores=torch.cat([model(vx[i:i+384],valid[i:i+384],vc[i:i+384],vd[i:i+384],True)
                                  for i in range(0,len(valid),384)]).clamp(min=0)
                print(kind,lead,seed,step,round(time.monotonic()-start,1),
                      round(scores.mean().item(),6),[round(scores[vc==k].mean().item(),4) for k in range(3)],
                      flush=True)
        if step==opt.steps:break
        idx=torch.randint(len(train),size=(b,))
        cost=torch.randint(3,size=(b,))
        delay=torch.randint(1,5,size=(b,train.shape[1]))
        scores=model(x[idx],train[idx],cost,delay,False)
        # Preserve small gradients for badly performing low-margin worlds.
        loss=-(scores.clamp(min=0)+.08*scores).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),.4)
        optimizer.step()
        sched.step()
    model.export(opt.out,kind,seed)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=Path("controllers"))
    p.add_argument("--kinds",nargs="+",default=["synthetic","retail"])
    p.add_argument("--leads",type=int,nargs="+",default=[2,4,0])
    p.add_argument("--seeds",type=int,nargs="+",default=[113,211,701])
    p.add_argument("--batch",type=int,default=256)
    p.add_argument("--steps",type=int,default=1500)
    p.add_argument("--size",type=int,default=24576)
    p.add_argument("--val",type=int,default=3072)
    opt=p.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    for kind in opt.kinds:
        for seed in opt.seeds:
            train=torch.from_numpy(dataset(kind,68431+seed,opt.size))
            valid=torch.from_numpy(dataset(kind,710887,opt.val))
            for lead in opt.leads:
                fit(train,valid,kind,lead,seed,opt)
