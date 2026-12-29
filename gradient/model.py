from core import *
import core
import torch.nn.functional as fn

def project(w):
    # For weights, average the pair of layers and both output copies, sum input copies.
    if w.ndim==3:
        _,o,i=w.shape
        return w.reshape(4,2,2,o//2,2,i//2).sum((1,2,4))*.25
    return w.reshape(4,2,2,-1).mean((1,2))

def lift(w):
    if w.ndim==3:
        return w.repeat_interleave(2,0).repeat(1,2,2)*.5
    return w.repeat_interleave(2,0).repeat(1,2)

def avg(x):
    a,b=x.chunk(2,dim=-1)
    return (a+b)*.5

class Dual(Tree):
    def __init__(self,noise=.35):
        core.D=128
        super().__init__(False,8)
        if noise is not None:
            with torch.no_grad():
                for i,w in enumerate(self.leaves):
                    if i in (0,1,6,7):continue
                    low=lift(project(w))
                    w.copy_(2*low+noise*(w-low))
                for v in (self.emb.weight,self.pos):
                    u=avg(v).repeat(1,2)
                    v.copy_(math.sqrt(2)*u+noise*(v-u))
                v=self.out[1].weight
                u=avg(v).repeat(1,2)
                v.copy_(u+noise*(v-u))
    def params_at(self,k):
        if k==8:return self.leaves
        assert k==4
        return [project(w) for w in self.leaves]
    def coarse_params(self):
        return (avg(self.emb.weight),avg(self.pos),avg(self.out[0].weight),avg(self.out[0].bias),2*avg(self.out[1].weight),self.params_at(4))
    def forward(self,x,k):
        if k==8:return super().forward(x,k)
        assert k==4
        e,pos,gamma,beta,out,params=self.coarse_params()
        h=fn.embedding(x[:,:-1],e)+pos
        b,t,d=h.shape
        for p in zip(*(v.unbind(0) for v in params)):
            u=fn.layer_norm(h,(d,),p[0],p[1])
            q,key,v=[a.transpose(1,2) for a in fn.linear(u,p[2],p[3]).reshape(b,t,d//32,96).chunk(3,-1)]
            a=fn.scaled_dot_product_attention(q,key,v,is_causal=True).transpose(1,2).reshape(b,t,d)
            h=h+fn.linear(a,p[4],p[5])/k
            u=fn.layer_norm(h,(d,),p[6],p[7])
            h=h+fn.linear(fn.gelu(fn.linear(u,p[8],p[9])),p[10],p[11])/k
        return fn.cross_entropy(fn.linear(fn.layer_norm(h,(d,),gamma,beta),out).flatten(0,1),x[:,1:].flatten(),reduction='none').view(b,t).mean(1)

