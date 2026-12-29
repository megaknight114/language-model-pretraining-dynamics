import csv,numpy as np
from collections import Counter
seeds=(11,23,37,41,53,67)
def read(mode):
    return [list(csv.DictReader(open('raw/%s-%d.csv'%(mode,s)))) for s in seeds]
def val(rows,k):
    return np.array([[float(t[k]) for t in r] for r in rows])
def ci(v):
    a=v.mean();b=2.57058*v.std(ddof=1)/np.sqrt(6)
    return np.round([a,a-b,a+b],7)
def save(p,rows):
    with open(p,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
grow=read('grow')
I=val(grow,'layer')>0
print('events',I.sum(),'by seed',I.sum(1))
print('checks by layer',Counter(r['candidate'] for run in grow for r in run[1:-1]))
print('accepted',Counter(r['layer'] for run in grow for r in run[1:-1]))
for j in range(1,5):
    print(j,'fit and confirmation',np.mean([[float(r['fit'+str(j)]),float(r['cross'+str(j)])] for run in grow for r in run[1:-1]],axis=0))
print('max logit & loss difference',val(grow,'max_logit_change').max(),abs(val(grow,'instant_loss_change')).max())
print('Checks time/train time',val(grow,'check_s')[:,-1].mean()/val(grow,'train_s')[:,-1].mean())
rows=[];curves=[];measures={}
for mode in ('grow','small','wide','random','same','first','last'):
    runs=read(mode)
    assert all(len(r)==17 for r in runs)
    y=val(runs,'nll')
    p=val(runs,'params')
    assert np.isfinite(y).all()
    w=np.stack([val(runs,'L'+str(i)) for i in range(1,5)],axis=-1)
    assert np.all(p==215488+129*(w.sum(2)-64))
    if mode not in ('wide','small'):
        assert np.all((val(runs,'layer')>0)==I)
        assert np.all(np.diff(p,axis=1)==I[:,1:]*2064)
        assert np.all(val(runs,'max_logit_change')<2e-5)
        assert np.all(y[:,:2]==val(grow,'nll')[:,:2])
    if mode=='wide':assert np.all(p==val(grow,'params')[:,[-1]])
    d=y[:,-1]-val(grow,'nll')[:,-1]
    v,lo,hi=ci(d);print(mode,'nll, diff vs grow, wins for grow, final average params, training average params',y[:,-1].mean(),ci(d),sum(d>0),p[:,-1].mean(),p[:,:-1].mean())
    measures[mode]=y[:,-1]
    rows.append(dict(method=mode,nll=y[:,-1].mean(),manual=val(runs,'manual')[:,-1].mean(),code=val(runs,'code')[:,-1].mean(),minus_grow=v,lo=lo,hi=hi,grow_better_seeds=sum(d>0),params_end=p[:,-1].mean(),params_train=p[:,:-1].mean()))
    for j in range(17):
        curves.append(dict(method=mode,t=j*40,nll=y[:,j].mean(),params=p[:,j].mean(),**{'L'+str(i+1):w[:,j,i].mean() for i in range(4)}))
save('summary.csv',rows);save('curves.csv',curves)
print('small vs grow ppl pct',100*np.expm1((measures['grow']-measures['small']).mean()))
print('last minus first',ci(measures['last']-measures['first']))
print('random minus same',ci(measures['random']-measures['same']))
z=read('fork')
forkrows=[]
for t in (48,80,120):
    a=np.array([[float(r['nll']) for r in run if int(r['t'])==t] for run in z])
    assert a.shape==(6,5)
    winner=a[:,1:].argmin(1)+1
    print(t,'first fork avg',a.mean(0),'best growth layer',winner,'wins vs no growth',(a[:,1:]<a[:,[0]]).sum(0))
    for j in range(5):
        v,l,h=ci(a[:,j]-a[:,1]);forkrows.append(dict(t=t,layer=j,nll=a[:,j].mean(),minus_first=v,lo=l,hi=h,best_among_expansions=int(sum(winner==j))))
save('fork.csv',forkrows)
