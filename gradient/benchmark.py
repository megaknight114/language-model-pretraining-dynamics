"""Interleave full training steps in a single process. Excludes eval and data IO."""
from evaluation import *
torch.set_num_threads(3)
db=load_data()
stream=draw(db,11,N)
keys=[u for u in MODES if u not in ('aligned','switch')]
jobs={}
for u in keys:
    model=Dual()
    load(model,R/'keep-11',600)
    params=list(model.parameters())
    opt=torch.optim.AdamW(params,lr=.0015,betas=(.9,.95),weight_decay=.1,foreach=True)
    jobs[u]=(model,params,opt)
rng=random.Random(652)
rows=[]
for i in range(90):
    order=keys.copy()
    rng.shuffle(order)
    for k in order:
        x=stream[600+i]
        start=clock()
        one(*jobs[k],x,600+i,N,k)
        elapsed=clock()-start
        if i>=10:rows.append(dict(mode=k,round=i-9,seconds=elapsed))
store(Path('bench.csv'),rows)
for k in keys:
    print(k,mean(r['seconds'] for r in rows if r['mode']==k),flush=True)
