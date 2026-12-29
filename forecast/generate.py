from core import *
import core,numpy as np,zlib
torch.set_num_threads(1)
ARCH=[(32,1),(32,3),(64,1),(64,2),(64,4),(96,2),(96,1),(128,4)]
doms=('manual','code')
def load():
    meta=json.loads(Path('data.json').read_text())
    with np.load('data.npz') as z:db={k:z[k].astype(np.int16) for k in z.files}
    for k,x in db.items():assert hashlib.sha256(x.tobytes()).hexdigest()==meta[k]['hash']
    return db,None
def seqstats(x):
    y=x[:,1:].ravel()
    counts=np.bincount(y,minlength=1024);p=counts/len(y)
    pp=p[p>0]
    b=x[:,:-1].ravel()*1024+y
    return [-(pp*np.log(pp)).sum(),len(pp)/1024,np.max(pp),np.square(pp).sum(),len(np.unique(b))/len(b),len(zlib.compress(x.astype(np.int16).tobytes(),3))/x.size],p,b
def textstats(tr,targets):
    # All token statistics depend only on the supplied training corpus and raw target token IDs.
    u,p,b=seqstats(tr)
    c=np.bincount(b,minlength=1024**2)
    totals=c.reshape(1024,1024).sum(1)
    unig=(p*len(b)+.5)/(len(b)+512)
    out=[]
    for j,tar in enumerate(targets):
        v,q,r=seqstats(tar)
        middle=.5*(p+q)
        js=sum(.5*(a*np.log((a+1e-15)/(middle+1e-15))).sum() for a in (p,q))
        q2=(c[r]+12*unig[r%1024])/(totals[r//1024]+12)
        out.append(v+[js, np.abs(p-q).sum(),-(q*np.log(unig)).sum(),-np.log(q2).mean(),q[p==0].sum(),(c[r]==0).mean()])
    return u,out
@torch.no_grad()
def params(m):
    def per(x):
        # Matrix distribution and spectral summaries.
        s=torch.linalg.svdvals(x);q=s.square();p=q/q.sum()
        return [float(a) for a in (x.mean(),x.std(),x.abs().mean(),x.abs().amax(),x.square().sum().sqrt(),s[0],p[0].reciprocal(),(-(p*(p+1.e-20).log()).sum()).exp())]
    out=per(m.emb.weight)+per(m.out[1].weight)
    for j in (2,4,8,10):
        z=np.array([per(a) for a in m.leaves[j]])
        out+=z.mean(0).tolist()
    return out
