"""Predict the lowest validation NLL from pre-training information alone."""
import csv,numpy as np,torch,sys
from pathlib import Path
from torch import nn
torch.set_num_threads(1)
FEATURES={'recipe':['base','arch'],'traintext':['base','arch','train'],'texts':['base','arch','train','valid'],'full':['base','arch','train','valid','init']}
def names(test):
    return [Path('jobs')/f'{a}-{c}-{r}.npz' for a in range(8 if test else 6) for c in (range(16,24) if test else range(16)) for r in range(2 if test else 1)]
def record(path):
    with np.load(path) as z:
        a,c,r,s,P=z['ids'];curve=z['curves'];times=z['times']
        assert np.isfinite(curve).all()
        # First pool validation examples, then take the minimum over the saved steps.
        scores=np.concatenate([curve.reshape(len(times),8,8).mean(2),curve.reshape(len(times),2,32).mean(2),curve.mean(1,keepdims=True)],1)
        ix=scores.argmin(0)
        group=np.array([1]*4+[0]*4+[1,0,.5])
        base=np.column_stack([np.tile(z['static'],(11,1)),group,np.log([8]*8+[32,32,64])])
        return dict(base=base,ids=np.tile(z['ids'],(11,1)),arch=np.tile(z['arch'],(11,1)),train=np.tile(z['train'],(11,1)),valid=z['valid'],init=np.tile(z['init'],(11,1)),
                    best=scores.min(0),end=scores[-1],time=times[ix])
def gather(test):
    z=[record(p) for p in names(test)]
    return {k:np.concatenate([a[k] for a in z]) for k in z[0]}
def features(d,mode):return torch.tensor(np.column_stack([d[k] for k in FEATURES[mode]]),dtype=torch.float32)
def net(n):
    return nn.Sequential(nn.Linear(n,32),nn.SiLU(),nn.Linear(32,16),nn.SiLU(),nn.Linear(16,1))
def train():
    d=gather(False)
    dest=Path('models');dest.mkdir(exist_ok=True)
    target=torch.tensor(d['best'],dtype=torch.float32);mu=target.mean();sd=target.std();target=(target-mu)/sd
    weight=torch.tensor([1.]*8+[2.,2.,8.]).repeat(96)
    for mode in FEATURES:
        x=features(d,mode);avg=x.mean(0);scale=x.std(0).clamp(min=1e-7);x=((x-avg)/scale).clamp(-4,4)
        state=[]
        for seed in (2,3,5,7,11):
            torch.manual_seed(seed)
            m=net(x.shape[1]);o=torch.optim.AdamW(m.parameters(),lr=.007,weight_decay=.015)
            for step in range(300):
                if step==230:o.param_groups[0]['lr']=.001
                loss=((m(x).flatten()-target).square()*weight).mean()
                o.zero_grad(set_to_none=True);loss.backward();o.step()
            state.append(m.state_dict())
        torch.save((avg,scale,mu,sd,state),dest/(mode+'.pt'))
        print(mode,x.shape,flush=True)
@torch.no_grad()
def predict(d,mode):
    x=features(d,mode);avg,scale,mu,sd,state=torch.load('models/'+mode+'.pt',weights_only=True)
    x=((x-avg)/scale).clamp(-4,4);m=net(x.shape[1]);out=[]
    for st in state:
        m.load_state_dict(st);out.append(m(x).flatten()*sd+mu)
    return torch.stack(out).mean(0).numpy().astype(float)
def save(p,r):
    with open(p,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=r[0]);w.writeheader();w.writerows(r)
def evaluate():
    d=gather(True);ix=np.arange(10,len(d['best']),11)
    y=d['best'][ix];t=d['time'][ix];end=d['end'][ix];a=d['ids'][ix,0]
    print('min steps',np.unique(t,return_counts=True),'mean min',y.mean(),'final gap',(end-y).mean())
    models={mode:predict(d,mode)[ix] for mode in FEATURES}
    rec=[];rows=[]
    for j,i in enumerate(ix):
        arch,c,r,s,P=d['ids'][i]
        rec.append(dict(arch=arch,corpus=c,replica=r,seed=s,params=P,windows=round(np.exp(d['base'][i,0])),manual_share=d['base'][i,1],best=y[j],best_step=t[j],final=end[j],**{k:v[j] for k,v in models.items()}))
    for label,mask in [('all',a>=0),('seen_shape',a<6),('unseen_shape',a==6),('large',a==7)]:
        truth=y[mask]
        for mode,v in models.items():
            pred=v[mask];err=pred-truth
            item=dict(split=label,model=mode,n=len(err),target=truth.mean(),mae=np.abs(err).mean(),rmse=np.mean(err**2)**.5,r2=1-np.sum(err**2)/np.sum((truth-truth.mean())**2),bias=err.mean())
            rows.append(item)
            print(label,mode,*[round(float(q),5) for q in list(item.values())[3:]])
    truth=y.reshape(8,8,2);gap=np.diff(truth,axis=2).squeeze()
    print('twin MAE between true best',abs(gap).mean())
    for mode,v in models.items():
        p=v.reshape(8,8,2)
        diff=np.diff(p,axis=2).squeeze()
        true=truth.mean(2);est=p.mean(2);hopes=est.argmin(0)
        ok=np.mean((diff*gap>0)+.5*(diff*gap==0))
        print('twin hit',mode,ok,'architecture hit',np.mean(hopes==true.argmin(0)),'mean regret',np.mean(true[hopes,np.arange(8)]-true.min(0)))
    print('winner per data set',truth.mean(2).argmin(0))
    save('predictions.csv',rec);save('results.csv',rows)
if __name__=='__main__':
    if sys.argv[1]=='train':train()
    else:evaluate()
