from study import *
import csv,os
R=Path('results')
MODES=['full','aligned','aux','keep','project','cv','switch']
SEEDS=[11,23,37]
def store(path,rows):
    tmp=Path(str(path)+'.tmp')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader();w.writerows(rows)
    tmp.replace(path)
def load(m,path,it):
    m.load_state_dict(torch.load(path/f'm{it}.pt',map_location='cpu',weights_only=True))
def clean(db):
    # No training windows or repeated windows in the final test. Same IDs for all methods.
    used={a.numpy().tobytes() for k,z in db.items() if k.endswith('train') for a in z}
    select={}
    for d in ('manual','code'):
        for tag in ('val','test'):
            x=db[d+'_'+tag];indices=[]
            for i,a in enumerate(x):
                h=a.numpy().tobytes()
                if h not in used:indices.append(i);used.add(h)
            if tag=='val':
                reserved=set(torch.randperm(len(x),generator=torch.Generator().manual_seed(443))[:96].tolist())
                indices=[i for i in indices if i not in reserved]
            g=torch.Generator().manual_seed(5528)
            indices=torch.tensor(indices)[torch.randperm(len(indices),generator=g)]
            select[d+'_'+tag]=x[indices]
    return select
def trace(m,x):
    # Estimate trace moments using iid pair contrasts, balanced across domains.
    ff=cc=fc=0.
    for ij in x.split(2):
        a=m(ij,8)
        g=vector(torch.autograd.grad(a[0]-a[1],tuple(m.parameters())))
        b=m(ij,4)
        h=vector(torch.autograd.grad(b[0]-b[1],tuple(m.parameters())))
        ff+=g.dot(g).item()
        cc+=h.dot(h).item()
        fc+=g.dot(h).item()
    ff/=len(x);cc/=len(x);fc/=len(x)
    r=(ff+.83**2*cc-2*.83*fc)/ff
    v0=ff+.6*fc+.09*cc
    va=v0/B+(1/M-1/B)*ff
    vk=v0/B+(1/M-1/B)*ff*r
    return dict(vg=ff,vh=cc,cov=fc,rho2=fc**2/(ff*cc),opt_a=fc/cc,
                r=r,keep_over_aux=vk/va,cv_over_full=6*(1/B+(1/M-1/B)*r))
@torch.no_grad()
def eval_domain(m,x):
    return torch.cat([m(u,8) for u in x.split(18)])
def assess(db,names,final=False):
    clean_db=clean(db)
    x=torch.cat([clean_db[d+'_val'][:16] for d in ['manual','code']])
    x=x[torch.randperm(len(x),generator=torch.Generator().manual_seed(237))]
    m=Dual()
    for name in names:
        path=R/name
        mode,s=name.split('-')
        rows=[]
        if mode in ('keep','aux','project','aligned','cv','switch'):
            for i in (100,300,600,900,1200):
                load(m,path,i)
                rows.append(dict(mode=mode,seed=int(s),step=i,**trace(m,x)))
            store(path/'geometry.csv',rows)
        load(m,path,N)
        row=dict(mode=mode,seed=int(s))
        for d in ('manual','code'):
            y=clean_db[d+'_test']
            if not final:y=y[:768]
            losses=eval_domain(m,y)
            row[d]=losses.mean().item()
            row[d+'_windows']=len(y)
        row['test']=(row['manual']+row['code'])/2
        store(path/'test.csv',[row])
        print(row,flush=True)
if __name__=='__main__':
    torch.set_num_threads(2)
    db=load_data()
    if len(sys.argv)>1:
        assess(db,sys.argv[1:])
    else:
        assess(db,[f'{m}-{s}' for s in SEEDS for m in MODES])
