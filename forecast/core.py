import torch, torch.nn as nn, torch.nn.functional as F
import argparse, hashlib, time, json, sys
from pathlib import Path

import math, random, copy
from time import perf_counter as clock
T=128
D=64
def layer(d):
    return nn.Sequential(nn.LayerNorm(d),nn.Linear(d,3*d),nn.Linear(d,d),nn.LayerNorm(d),nn.Linear(d,4*d),nn.Linear(4*d,d))

class Tree(nn.Module):
    def __init__(self,smooth=True,depth=8):
        super().__init__()
        self.depth=depth
        self.emb=nn.Embedding(1024,D)
        self.pos=nn.Parameter(torch.randn(T,D)*.02)
        self.out=nn.Sequential(nn.LayerNorm(D),nn.Linear(D,1024,bias=False))
        nn.init.normal_(self.emb.weight,std=.02)
        # Leaf coordinates. Group averaging exactly synthesizes truncated Haar trees.
        raw=[list(layer(D).parameters()) for _ in range(depth)]
        values=[]
        for j,vs in enumerate(zip(*raw)):
            w=torch.stack([v.detach() for v in vs])
            if smooth and j not in (0,1,6,7):
                assert depth==8
                w0=w[:2].repeat_interleave(4,0)
                a=w[2:4].repeat_interleave(4,0)
                b=w[4:].repeat_interleave(2,0)
                s1=w.new_tensor([1,1,-1,-1]*2).view(8,*([1]*(w.ndim-1)))
                s2=w.new_tensor([1,-1]*4).view_as(s1)
                w=(w0+.25*s1*a+.125*s2*b)/math.sqrt(1+.25**2+.125**2)
            values.append(nn.Parameter(w))
        self.leaves=nn.ParameterList(values)
    def params_at(self,k):
        assert self.depth%k==0
        return [w if self.depth==k else w.unflatten(0,(k,-1)).mean(1) for w in self.leaves]
    def penalty(self):
        # squared energy of A and B, normalized by expected initialization variance
        total=0.
        for j in (2,4,8,10):
            w=self.leaves[j]
            z=w.unflatten(0,(4,2))
            b=(z[:,0]-z[:,1])*.5
            z=z.mean(1).unflatten(0,(2,2))
            a=(z[:,0]-z[:,1])*.5
            total=total+3*w.shape[-1]*(a.square().mean()+4*b.square().mean())
        return total/4
    def forward(self,x,k):
        h=self.emb(x[:,:-1])+self.pos
        b,t,d=h.shape
        for p in zip(*(v.unbind(0) for v in self.params_at(k))):
            u=F.layer_norm(h,(d,),p[0],p[1])
            q,key,v=[a.transpose(1,2) for a in F.linear(u,p[2],p[3]).reshape(b,t,d//32,96).chunk(3,-1)]
            a=F.scaled_dot_product_attention(q,key,v,is_causal=True).transpose(1,2).reshape(b,t,d)
            h=h+F.linear(a,p[4],p[5])/k
            u=F.layer_norm(h,(d,),p[6],p[7])
            h=h+F.linear(F.gelu(F.linear(u,p[8],p[9])),p[10],p[11])/k
        return F.cross_entropy(self.out(h).flatten(0,1),x[:,1:].flatten(),reduction='none').view(b,t).mean(1)

