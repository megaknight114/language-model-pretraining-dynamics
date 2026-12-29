from grow import *
import copy
def update(m,o,stream,t):
    o.param_groups[0]['lr']=.003*min(1.,t/40)*(.55+.45*math.cos(math.pi*max(0,t-40)/(T-40)))
    x=stream[t-1];o.zero_grad(set_to_none=True)
    loss(m(x),x).backward();nn.utils.clip_grad_norm_(m.parameters(),1.);o.step()
def fork(s):
    stream,test=dataset(s)
    torch.manual_seed(s)
    m=Net([16]*4)
    o=torch.optim.AdamW(m.parameters(),lr=.003,betas=(.9,.95),weight_decay=.1,foreach=True)
    for t in range(1,41):update(m,o,stream,t)
    a=observe(m,stream[36:38].flatten(0,1));b=observe(m,stream[38:40].flatten(0,1))
    info=[propose(u,v) for u,v in zip(a,b)]
    assert np.argmax([r[0] for r in info])==0
    rows=[]
    for i in range(-1,4):
        net,opt=copy.deepcopy((m,o))
        if i>=0:expand(net,opt,i,info[i][2])
        for t in range(41,121):
            update(net,opt,stream,t)
            if t in (48,80,120):
                v=sum(assess(net,test))/2
                if t==80 and i in (-1,0):
                    mode='small' if i<0 else 'grow'
                    assert abs(v-float(list(csv.DictReader(open(f'raw/{mode}-{s}.csv')))[2]['nll']))<1e-5
                rows.append(dict(seed=s,t=t,layer=i+1,nll=v))
    with open(f'raw/fork-{s}.csv','w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
if __name__=='__main__':fork(int(sys.argv[1]))
