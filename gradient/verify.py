from study import *
from step import projected
import copy
torch.set_num_threads(2)
torch.manual_seed(31)
p=[torch.nn.Parameter(torch.randn(15,8)),torch.nn.Parameter(torch.rand(23))]
opt=torch.optim.AdamW(p,lr=.003,weight_decay=.1,betas=(.9,.95),foreach=True)
for i in range(8):
    opt.zero_grad(set_to_none=True)
    a=[torch.randn_like(v)*(.01 if i%2==0 else 1) for v in p]
    h=[torch.randn_like(v)*.1 for v in p]
    ref,refopt=copy.deepcopy((p,opt))
    for v,g in zip(ref,a):v.grad=g.clone()
    torch.nn.utils.clip_grad_norm_(ref,1.)
    refopt.step()
    q=sum((v*g).sum() for v,g in zip(p,a))
    aux=sum((v*g).sum() for v,g in zip(p,h))
    projected(q,aux,p,opt)
    err=sum(((u-v)*g).sum() for u,v,g in zip(p,ref,a)).abs().item()
    assert err<2e-5,err
torch.manual_seed(1)
m=Dual()
batch=torch.randint(0,1024,(12,129))
g=lambda loss:vector(torch.autograd.grad(loss,m.parameters()))
true=g(m(batch,8).mean()+.3*m(batch,4).mean())
agg=torch.zeros_like(true)
for i in (0,4,8):
    q,h=formula(batch.roll(i,0),m,'keep')
    agg+=g(q+h)/3
torch.testing.assert_close(true,agg,rtol=.002,atol=.00002)
assert abs(4*big+12*small-6*big)<1e-10
print('PASS AdamW projection reference, expectation over all three disjoint subsets, matrix work equality.')
