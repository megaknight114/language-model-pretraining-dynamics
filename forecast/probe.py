"""No parameter updates. Observe each initialized model on its supplied data."""
from build import *
from pretrain_score import names
import os
def grad_stats(m,l,x):
    m.zero_grad(set_to_none=True)
    losses=[]
    for b in x.split(8):
        v=m(b,l)
        (v.sum()/len(x)).backward()
        losses.append(v.detach())
    nll=torch.cat(losses)
    g=torch.cat([z.grad.flatten() for z in m.parameters()])
    return g,[float(nll.mean()),float(nll.std()),float(g.norm()),float(g.abs().sum()),float(g.abs().max())]
def compute(p,data):
    with np.load(p) as z:
        a,c,r,s,P=z['ids'];w,l=ARCH[a];core.D=w;torch.manual_seed(int(s))
        m=Tree(False,l)
        assert np.allclose(params(m),z['init'])
        st,tv,_,_,num,k=data[c];tr=st.reshape(-1,129)[:num]
        g,train=grad_stats(m,l,tr)
        h,valid=grad_stats(m,l,tv)
        assert abs(valid[0]-z['curves'][0].mean())<1e-5
        return np.array(train+valid+[float(g@h),float((g@h)/(g.norm()*h.norm())),float(g.sign()@h),float((g.sign()@h)/h.abs().sum())])
if __name__=='__main__':
    data=datasets()
    out=Path('probes');out.mkdir(exist_ok=True)
    for j,p in enumerate(names(False)+names(True)):
        if j%int(sys.argv[2])==int(sys.argv[1]):
            np.save(out/(p.stem+'.npy'),compute(p,data))
