from model import *
import numpy as np
from statistics import mean
from time import perf_counter as clock
from torch.nn.utils import parameters_to_vector as vector
V=1024;N=1200
M=4; B=12
C=lambda d,k:6*T*(k*(12*d*d+2*T*d)+V*d)/1e12
big=C(128,8);small=C(64,4)
def load_data():
    a=np.load('data.npz')
    meta=json.loads(Path('data.json').read_text())
    db={}
    for k in a.files:
        x=a[k]
        assert hashlib.sha256(x.tobytes()).hexdigest()==meta[k]['hash']
        db[k]=torch.from_numpy(x).long()
    return db
def draw(db,seed,n):
    train=torch.cat([db['manual_train'],db['code_train']])
    order=torch.randperm(len(train),generator=torch.Generator().manual_seed(seed+700))
    assert n*B<=len(order)
    return train[order[:n*B]].view(n,B,T+1)
def evalsets(db,key='val',cnt=96):
    return [z[torch.randperm(len(z),generator=torch.Generator().manual_seed(443))[:cnt]] for z in (db['manual_'+key],db['code_'+key])]
@torch.no_grad()
def ev(m,x,k=8):
    return torch.cat([m(u,k) for u in x.split(16)]).mean().item()
def formula(x,m,mode):
    if mode in ('full','aligned'):return m(x[:6],8).mean(),None
    if mode=='plain4':return m(x[:4],8).mean(),None
    v=m(x[:M],8).mean()
    s=m(x,4)
    a=0. if mode=='aux' else .83
    q=v+a*(s.mean()-s[:M].mean())
    return q,(0. if mode=='cv' else .30)*s.mean()
def one(m,params,opt,x,i,n,mode):
    if mode=="switch":mode="keep" if i<300 else "full"
    warm=60
    lr=.0015*min(1.,(i+1)/warm)*(.55+.45*math.cos(math.pi*max(0,i+1-warm)/max(1,n-warm)))
    opt.param_groups[0]['lr']=lr
    opt.zero_grad(set_to_none=True)
    q,h=formula(x,m,mode)
    if mode=='project':
        from step import projected
        return projected(q,h,params,opt)
    (q if h is None else q+h).backward()
    torch.nn.utils.clip_grad_norm_(params,1.)
    opt.step()
def run(db,seed,mode,n=N,root='results'):
    torch.manual_seed(seed)
    m=Dual(None if mode=='full' else .35)
    params=list(m.parameters())
    opt=torch.optim.AdamW(params,lr=.0015,betas=(.9,.95),weight_decay=.1,foreach=True)
    stream=draw(db,seed,n); val=evalsets(db)
    path=Path(root)/f'{mode}-{seed}'
    path.mkdir(exist_ok=True,parents=True)
    charge=6*big if mode in ('full','aligned') else (4*big if mode=='plain4' else 4*big+12*small)
    if mode=='project':charge+=12*small*2/3
    cfg=dict(mode=mode,seed=seed,tf_per_step=charge,params=sum(p.numel() for p in params),steps=n,threads=torch.get_num_threads(),torch=str(torch.__version__))
    hist=[];timer=0.;info=[]
    for i in range(n+1):
        if i%100==0 or i==n:
            a,b=[ev(m,u) for u in val]
            row=dict(step=i,seconds=timer,tf=i*charge,manual=a,code=b,val=(a+b)/2)
            if i in (100,300,600,900,n):
                row['coarse']=mean(ev(m,u,4) for u in val)
                torch.save(m.state_dict(),path/f'm{i}.pt')
            if info:
                row.update({k:mean(v[k] for v in info) for k in info[0]})
                info=[]
            hist.append(row)
            (path/'train.json').write_text(json.dumps(dict(cfg=cfg,hist=hist),indent=2))
            if i%300==0 or i==n:print(mode,seed,i,'nll',round(row['val'],4),'sec',round(timer,2),flush=True)
        if i==n:break
        t=clock()
        z=one(m,params,opt,stream[i],i,n,mode)
        if z:info.append(z)
        timer+=clock()-t
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--runs',nargs='+',required=True)
    p.add_argument('--threads',type=int,default=3)
    p.add_argument('--steps',type=int,default=N)
    p.add_argument('--out',default='results')
    a=p.parse_args()
    torch.set_num_threads(a.threads)
    db=load_data()
    for r in a.runs:
        mode,s=r.split('-')
        run(db,int(s),mode,a.steps,a.out)
