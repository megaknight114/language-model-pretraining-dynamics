from generate import load,params,textstats,ARCH,doms
from core import *
import core,numpy as np
torch.set_num_threads(1)
TIMES=[0,8,16,24,32,40,48,56,64,80,96,112,128,144,160,192,224,256,288,320]
# Each validation window has 128 next-token targets. The final group uses all 64 windows.
GROUPS=[np.arange(i,i+8) for i in range(0,64,8)]+[np.arange(32),np.arange(32,64),np.arange(64)]
def datasets():
    # Only the selected windows are needed. Fall back to the original sampler if absent.
    if not Path('windows.npz').exists():
        return from_corpus()
    out=[]
    with np.load('windows.npz',allow_pickle=False) as z:
        pairs=[(z[f'tr_{i}'].astype(np.int64),z[f'v_{i}'].astype(np.int64)) for i in range(24)]
    for c,(train,tv) in enumerate(pairs):
        num=len(train)
        k=[1,2,2,3][c%4]
        rng2=np.random.default_rng(35883+c)
        epochs=[rng2.permutation(num) for _ in range(1280//num)]
        stream=train[np.concatenate(epochs)].reshape(320,4,129)
        trstats,tar=textstats(train,tv.reshape(8,8,129))
        tar+=textstats(train,tv.reshape(2,32,129))[1]
        tar+=textstats(train,tv.reshape(1,64,129))[1]
        out.append((torch.from_numpy(stream),torch.from_numpy(tv),trstats,tar,num,k))
    return out

def from_corpus():
    db,_=load()
    def windows(split,d,num,used):
        a=db[d+'_'+split];rows=[]
        for j in rng.permutation(len(a)):
            z=a[j].tobytes()
            if z in used:continue
            used.add(z);rows.append(j)
            if len(rows)==num:break
        assert len(rows)==num
        return a[rows].astype(np.int64)
    rng=np.random.default_rng(79123)
    banned={r.tobytes() for d in doms for r in db[d+'_train']}
    val={key:[windows(key,d,32*n,banned).reshape(n,32,129) for d in doms] for key,n in [('val',16),('test',8)]}
    seen=set();pools=[windows('train',d,1200,seen) for d in doms]
    pos=[0,0];out=[]
    for c in range(24):
        k=[1,2,2,3][c%4];num=[16,64][c//4%2];tr=[]
        for d,h in enumerate([k,4-k]):
            length=num*h//4
            tr.append(pools[d][pos[d]:pos[d]+length]);pos[d]+=length
        h=val['val' if c<16 else 'test']
        tv=np.concatenate([x[c if c<16 else c-16] for x in h])
        train=np.concatenate(tr);rng2=np.random.default_rng(35883+c)
        epochs=[rng2.permutation(num) for _ in range(1280//num)]
        stream=train[np.concatenate(epochs)].reshape(320,4,129)
        trstats,tar=textstats(train,tv.reshape(8,8,129))
        tar+=textstats(train,tv.reshape(2,32,129))[1]
        tar+=textstats(train,tv.reshape(1,64,129))[1]
        out.append((torch.from_numpy(stream),torch.from_numpy(tv),trstats,tar,num,k))
    return out
def run(a,c,r,data):
    w,l=ARCH[a];s=18223+100*a+2*c+r;core.D=w;torch.manual_seed(s)
    m=Tree(False,l)
    opt=torch.optim.AdamW(m.parameters(),lr=.003,betas=(.9,.95),weight_decay=.1,foreach=True)
    stream,tv,trstats,tar,num,k=data[c]
    P=sum(v.numel() for v in m.parameters())
    shape=[math.log(P),w,l,w//32,math.log(sum(v.numel() for v in m.leaves))]
    init=params(m)
    held=[];tl=[]
    def check():
        with torch.no_grad():
            a=torch.cat([m(x,l) for x in tv.split(16)]).double().numpy()
            held.append(a)
    check()
    for i,x in enumerate(stream,1):
        opt.param_groups[0]['lr']=.003*min(i/16,1.)*(.55+.45*math.cos(math.pi*max(0,i-16)/304))
        opt.zero_grad(set_to_none=True);v=m(x,l).mean();v.backward()
        nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
        if i in TIMES:check()
    path=Path('jobs');path.mkdir(exist_ok=True)
    np.savez_compressed(path/f'{a}-{c}-{r}.npz',arch=shape,init=init,train=trstats,valid=tar,static=[math.log(num),k/4],curves=np.array(held),times=TIMES,ids=[a,c,r,s,P])
if __name__=='__main__':
    wid=int(sys.argv[1]);data=datasets();start=clock()
    for a in (7,5,4,6,3,2,1,0):
        for c in range(0 if a<6 else 16,24):
            for r in range(1 if c<16 else 2):
                if (c+3*a+5*r)%8==wid:
                    run(a,c,r,data)
                    print(a,c,r,round(clock()-start,1),flush=True)
