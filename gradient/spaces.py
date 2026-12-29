"""Fresh, paired, training-mixture gradient probes in shared and residual subspaces."""
from evaluation import *
from model import lift,project
import time
def shared(m,grads):
    leaves={id(p) for p in m.leaves}
    for p,z in zip(m.parameters(),grads):
        if id(p) in leaves:yield lift(project(z))
        else:yield torch.cat([avg(z)]*2,dim=-1)
def probe(m,x):
    f=c=h=u=0.
    for j,ij in enumerate(x.split(2)):
        a=m(ij,8)
        g=torch.autograd.grad(a[0]-a[1],tuple(m.parameters()))
        pg=vector(list(shared(m,g)))
        g=vector(g)
        b=m(ij,4)
        small=torch.autograd.grad(b[0]-b[1],tuple(m.parameters()))
        v=vector(small)
        if j==0:
            torch.testing.assert_close(vector(list(shared(m,small))),v,atol=1e-6,rtol=1e-4)
            assert abs((g-pg).dot(pg).item())<1e-5*float(g.dot(g))
        f+=g.dot(g).item()
        h+=v.dot(v).item()
        c+=v.dot(g).item()
        u+=pg.dot(pg).item()
    e=f-u
    assert 0<e<f
    r=(f+.83**2*h-2*.83*c)/f
    vul=f+.60*c+.09*h
    return dict(pairs=len(x)//2,vg=f/len(x),vh=h/len(x),cov=c/len(x),rho2=c*c/(f*h),alpha_star=c/h,
        residual_fraction=e/f,shared_fraction=u/f,r=r,cv_vs_6=.5+r,
        keep_vs_aux=(vul+2*f*r)/(vul+2*f),shared_cv_vs_6=.5+(u+.83**2*h-2*.83*c)/u)
if __name__=='__main__':
    torch.set_num_threads(2)
    db=load_data()
    train=torch.cat([db['manual_train'],db['code_train']])
    unseen=torch.ones(len(train),dtype=torch.bool)
    for seed in SEEDS:
        order=torch.randperm(len(train),generator=torch.Generator().manual_seed(seed+700))
        unseen[order[:N*B]]=False
    fresh=train[unseen]
    x=fresh[torch.randperm(len(fresh),generator=torch.Generator().manual_seed(812))[:128]]
    m=Dual()
    pending=[(k,s,i) for s in SEEDS for k in ['keep','cv','switch','full'] for i in ([300,1200] if k in ('keep','cv') else [1200])]
    rows=[]
    for _ in range(600):
        for k,s,i in pending.copy():
            path=R/f'{k}-{s}'
            try:
                if json.loads((path/'train.json').read_text())['hist'][-1]['step']<i:continue
            except (FileNotFoundError,ValueError):continue
            load(m,path,i)
            row=dict(mode=k,seed=s,step=i,**probe(m,x))
            rows.append(row);pending.remove((k,s,i))
            store(Path('spaces.csv'),rows)
            print(k,s,i,'rho2',round(row['rho2'],4),'residual',round(row['residual_fraction'],4),flush=True)
        if not pending:break
        time.sleep(2)
    assert not pending,pending
