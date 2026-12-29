import torch, torch.nn as nn,torch.nn.functional as F
import hashlib,math,time,sys,csv,json
from pathlib import Path
import numpy as np
torch.set_num_threads(2)
D=64
K=16
T=640
seeds=[11,23,37,41,53,67]
class Block(nn.Module):
    def __init__(self,w):
        super().__init__()
        self.n=nn.LayerNorm(D);self.attn=nn.Linear(D,3*D);self.out=nn.Linear(D,D)
        self.ln=nn.LayerNorm(D);self.up=nn.Linear(D,w);self.down=nn.Linear(w,D)
    def forward(self,x,save):
        b,t,d=x.shape
        q,k,v=[a.transpose(1,2) for a in self.attn(self.n(x)).reshape(b,t,2,96).chunk(3,-1)]
        x=x+self.out(F.scaled_dot_product_attention(q,k,v,is_causal=True).transpose(1,2).reshape(b,t,d))*.5
        u=self.ln(x);h=F.gelu(self.up(u));y=self.down(h)
        if save is not None:save.append((u.detach(),h.detach(),y))
        return x+.5*y
class Net(nn.Module):
    def __init__(self,widths):
        super().__init__()
        self.emb=nn.Embedding(1024,D);nn.init.normal_(self.emb.weight,std=.02)
        self.pos=nn.Parameter(torch.randn(128,D)*.02)
        self.seq=nn.ModuleList([Block(w) for w in widths])
        self.head=nn.Sequential(nn.LayerNorm(D),nn.Linear(D,1024,bias=False))
    def forward(self,x,save=None):
        h=self.emb(x[:,:-1])+self.pos
        for b in self.seq:h=b(h,save)
        return self.head(h)
    def widths(self):return [b.up.out_features for b in self.seq]
def loss(z,x):
    return F.cross_entropy(z.flatten(0,1),x[:,1:].flatten())
def dataset(s):
    with np.load('data.npz') as f:
        z={k:f[k] for k in f.files}
        meta=json.loads(Path('data.json').read_text())
        for k,v in z.items():assert hashlib.sha256(v.tobytes()).hexdigest()==meta[k]['hash']
    g=torch.Generator().manual_seed(8000+s)
    ds=['manual','code']
    used={r.tobytes() for d in ds for r in z[d+'_train']}
    tr=[];te=[]
    for d in ds:
        a=z[d+'_train'];tr.append(torch.from_numpy(a[torch.randperm(len(a),generator=g)[:3*T].numpy()]).long().reshape(T,3,129))
        x=z[d+'_test'];pick=[]
        for i in torch.randperm(len(x),generator=torch.Generator().manual_seed(44201)).tolist():
            if x[i].tobytes() not in used:
                pick.append(i);used.add(x[i].tobytes())
            if len(pick)==96:break
        assert len(pick)==96
        te.append(torch.from_numpy(x[pick]).long())
    return torch.cat(tr,1),torch.cat(te)
@torch.no_grad()
def assess(m,x):
    return torch.stack([loss(m(b),b) for b in x.split(16)]).view(2,-1).mean(1).tolist()
def observe(m,x):
    data=[];z=m(x,data)
    gs=torch.autograd.grad(loss(z,x),[y for u,h,y in data])
    return [(u.flatten(0,1),h.flatten(0,1),g.flatten(0,1)*x.shape[0]*128) for (u,h,y),g in zip(data,gs)]
def fit(x,y):
    # Regularized projection, shared scale within each feature matrix.
    c=x.T@x
    ridge=1.e-5*c.diag().mean()+1.e-9
    return torch.linalg.solve(c+ridge*torch.eye(len(c)),x.T@y)
@torch.no_grad()
def propose(a,b):
    x,h,g=a;xb,hb,gb=b
    h=torch.cat([h,torch.ones_like(h[:,:1])],1);hb=torch.cat([hb,torch.ones_like(hb[:,:1])],1)
    old=fit(h,g)
    r=g-h@old
    # Find input directions aligned with remaining output gradients.
    basis=torch.linalg.svd(x.T@r,full_matrices=False).U[:,:K//2]
    w=torch.cat([basis,-basis],1)
    w=w*(.60/(x@w).square().mean(0).sqrt().clamp(min=.20))
    new=F.gelu(x@w)
    c=fit(h,new)
    novel=new-h@c
    coef=fit(novel,r)
    p=novel@coef
    gain=float((p*r).sum()/g.square().sum())
    # Score the same direction on a second batch after removing the old span there.
    pb=(F.gelu(xb@w)-hb@c)@coef
    rb=gb-hb@fit(hb,gb)
    cross=float((pb*rb).sum()/gb.square().sum())
    return gain,cross,w.T.contiguous()
@torch.no_grad()
def expand(m,o,i,w):
    b=m.seq[i]
    def pad(mod,key,new,dim):
        p=getattr(mod,key);q=nn.Parameter(torch.cat([p,new],dim))
        setattr(mod,key,q)
        params=o.param_groups[0]['params']
        params[next(j for j,v in enumerate(params) if v is p)]=q
        if p in o.state:
            st=o.state.pop(p)
            for k in ('exp_avg','exp_avg_sq'):
                st[k]=torch.cat([st[k],torch.zeros_like(new)],dim)
            o.state[q]=st
    pad(b.up,'weight',w,0);pad(b.up,'bias',torch.zeros(K),0);pad(b.down,'weight',torch.zeros(D,K),1)
    b.up.out_features+=K;b.down.in_features+=K
def run(s,mode,stream,test,events=None):
    torch.manual_seed(s)
    gen=torch.Generator().manual_seed(20123+s)
    m=Net([16]*4)
    o=torch.optim.AdamW(m.parameters(),lr=.003,betas=(.9,.95),weight_decay=.1,foreach=True)
    def random_w():return torch.randn(K,D,generator=gen)*(.60/math.sqrt(D))
    if mode=='wide':
        for i in events.values():
            if i>=0:
                b=m.seq[i];expand(m,o,i,random_w())
                with torch.no_grad():b.down.weight[:,-K:].uniform_(-.5,.5,generator=gen).mul_(2/math.sqrt(b.down.in_features))
        # Standard fresh init of each full FFN while leaving the rest of the model unchanged.
        torch.manual_seed(707+s)
        for b in m.seq:
            b.up.reset_parameters();b.down.reset_parameters()
    rows=[];plan={};st=time.monotonic();train_s=0.;check_s=0.
    for t in range(T+1):
        if t>0:
            start=time.monotonic()
            o.param_groups[0]['lr']=.003*min(1.,t/40)*(.55+.45*math.cos(math.pi*max(0,t-40)/(T-40)))
            x=stream[t-1]
            o.zero_grad(set_to_none=True)
            loss(m(x),x).backward();nn.utils.clip_grad_norm_(m.parameters(),1.);o.step()
            train_s+=time.monotonic()-start
        if t%40:continue
        i=-1;gap=0.;delta=0.;diag={}
        if 0<t<T and mode in ['grow','random','same','first','last']:
            start=time.monotonic()
            if mode=='grow':
                a=observe(m,stream[t-4:t-2].flatten(0,1));b=observe(m,stream[t-2:t].flatten(0,1))
                info=[propose(u,v) for u,v in zip(a,b)]
                j=max(range(4),key=lambda k:info[k][0])
                value,confirm,w=info[j]
                if confirm>0:i=j
                diag=dict(candidate=j+1,score=value,confirm=confirm,**{f'fit{z+1}':u[0] for z,u in enumerate(info)},**{f'cross{z+1}':u[1] for z,u in enumerate(info)})
                plan[t]=i
            else:
                i=events[t]
                if i>=0:
                    if mode=='random':i=int(torch.randint(4,(1,),generator=gen))
                    w=random_w()
            if mode in ('first','last') and events[t]>=0:
                i=0 if mode=='first' else 3
                a=observe(m,stream[t-4:t-2].flatten(0,1));b=observe(m,stream[t-2:t].flatten(0,1))
                _,_,w=propose(a[i],b[i])
            if i>=0:
                with torch.no_grad():
                    audit=stream[t-1];before=m(audit);expand(m,o,i,w);after=m(audit)
                    gap=float((before-after).abs().max());delta=float(loss(after,audit)-loss(before,audit))
                    assert gap<2e-5
            check_s+=time.monotonic()-start
        a,b=assess(m,test)
        rows.append(dict(seed=s,method=mode,t=t,layer=i+1,**{f'L{j+1}':w for j,w in enumerate(m.widths())},params=sum(p.numel() for p in m.parameters()),manual=a,code=b,nll=(a+b)/2,max_logit_change=gap,instant_loss_change=delta,train_s=train_s,check_s=check_s,**diag))
        if mode=='grow':print(s,t,m.widths(),round((a+b)/2,4),round(diag.get('confirm',0),6),round(time.monotonic()-st,1),flush=True)
    path=Path('raw');path.mkdir(exist_ok=True)
    with (path/f'{mode}-{s}.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader();writer.writerows(rows)
    print('finished',s,mode,rows[-1]['nll'],train_s,check_s,flush=True)
    return plan
if __name__=='__main__':
    s=int(sys.argv[1]);stream,test=dataset(s)
    if len(sys.argv)>2 and sys.argv[2]=='placement':
        events={int(r['t']):int(r['layer'])-1 for r in csv.DictReader(open(f'raw/grow-{s}.csv'))}
        for mode in ('first','last'):run(s,mode,stream,test,events)
        sys.exit(0)
    events=run(s,'grow',stream,test)
    for mode in ('small','random','wide','same'):run(s,mode,stream,test,events)
