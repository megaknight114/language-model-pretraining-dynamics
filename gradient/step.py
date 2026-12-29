"""Projection of the actual auxiliary change relative to a matched AdamW step."""
import torch,math
@torch.no_grad()
def response(q,params,opt):
    # Return <q,u>, u the gradient-driven AdamW direction before lr and decoupled decay.
    group=opt.param_groups[0]
    b1,b2=group['betas'];eps=group['eps']
    state=opt.state
    t=1+(int(state[params[0]]['step'].item()) if state[params[0]] else 0)
    norm2=sum(v.flatten().dot(v.flatten()) for v in q)
    factor=min(1.,1./(math.sqrt(norm2.item())+1e-6))
    z=0.
    for g,p in zip(q,params):
        if t==1:
            mom=g.mul(factor*(1-b1));v=g.square().mul_(factor**2*(1-b2))
        else:
            mom=state[p]['exp_avg'].mul(b1).add_(g,alpha=(1-b1)*factor)
            v=state[p]['exp_avg_sq'].mul(b2).addcmul_(g,g,value=(1-b2)*factor**2)
        v.sqrt_().div_(math.sqrt(1-b2**t)).add_(eps)
        z=z+mom.div_(v).flatten().dot(g.flatten())
    return z/(1-b1**t),norm2
def projected(q,h,params,opt):
    gg=torch.autograd.grad(q,params,retain_graph=True)
    base,norm2=response(gg,params,opt)
    h.backward()
    with torch.no_grad():
        for p,g in zip(params,gg):p.grad.add_(g)
        torch.nn.utils.clip_grad_norm_(params,1.)
        opt.step()
        group=opt.param_groups[0];b1,b2=group['betas'];eps=group['eps']
        t=int(opt.state[params[0]]['step'].item())
        z=0.
        for g,p in zip(gg,params):
            den=opt.state[p]['exp_avg_sq'].sqrt().div_(math.sqrt(1-b2**t)).add_(eps)
            z=z+opt.state[p]['exp_avg'].div(den).flatten().dot(g.flatten())
        actual=z/(1-b1**t)
        gap=(actual-base).item()
        adjustment=group['lr']*gap/max(norm2.item(),1e-25)
        torch._foreach_add_(params,list(gg),alpha=adjustment)
    return dict(conflict=float(gap<0),unprojected_gap=gap,abs_gap=abs(gap),base_gain=base.item())
