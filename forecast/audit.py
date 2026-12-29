from pretrain_score import *
def run():
    tr,ev=gather(False),gather(True)
    def pivot(d,k):
        return d[k][10::11]
    tt=pivot(tr,'best').reshape(6,16)
    y=pivot(ev,'best').reshape(8,8,2)
    ar=pivot(tr,'arch')[:,0].reshape(6,16)[:,0]
    nr=np.abs(pivot(ev,'arch')[:,0,None]-ar[None,:]).argmin(1)
    x=pivot(tr,'base');z=pivot(ev,'base')
    near=np.array([tt[i,np.all(x[:16,:2]==v[:2],axis=1)].mean() for i,v in zip(nr,z)]).reshape(y.shape)
    assert np.isfinite(near).all()
    models={'lookup':near,**{m:predict(ev,m)[10::11].reshape(y.shape) for m in FEATURES}}
    assert np.allclose(pivot(ev,'train')[::2],pivot(ev,'train')[1::2])
    assert np.allclose(pivot(ev,'valid')[::2],pivot(ev,'valid')[1::2])
    assert not np.any(np.all(pivot(ev,'init')[::2]==pivot(ev,'init')[1::2],axis=1))
    assert np.allclose(pivot(ev,'valid').reshape(8,8,2,-1),pivot(ev,'valid').reshape(8,8,2,-1)[0:1])
    metrics=[]
    for n,vals in models.items():
        t=y.mean(2);u=vals.mean(2);chosen=u.argmin(0)
        a,b=np.triu_indices(8,1);diff=(u[a]-u[b])*(t[a]-t[b])
        v=np.diff(vals,axis=2);twin=v*np.diff(y,axis=2)
        row=dict(method=n,error=abs(vals-y).mean(),seen_error=abs(vals[:6]-y[:6]).mean(),new_error=abs(vals[6]-y[6]).mean(),large_error=abs(vals[7]-y[7]).mean(),pair_within_corpus=((diff>0)+.5*(diff==0)).mean(),best_arch_correct=int((chosen==t.argmin(0)).sum()),avg_regret=(t[chosen,np.arange(8)]-t.min(0)).mean(),twin_accuracy=((twin>0)+.5*(twin==0)).mean(),within_arch_mae=np.abs((vals-vals.mean(1,keepdims=True))-(y-y.mean(1,keepdims=True))).mean())
        metrics.append(row)
        print(n,*(round(float(x),5) for x in list(row.values())[1:]))
    save('benchmarks.csv',metrics)
    print('std across arch per corpus',y.mean(2).std(0).mean())
    print('range',y.min(),y.max())
    for key in ('train','evaluation'):
        d=tr if key=='train' else ev
        print(key,'best grid',np.unique(pivot(d,'time'),return_counts=True))
        for n in (16,64):
            ids=np.isclose(pivot(d,'base')[:,0],np.log(n));t=pivot(d,'time')[ids]
            print(n,'n',len(t),'median t',np.median(t),'endpoints',int(sum(t==320)),'avg min',pivot(d,'best')[ids].mean())
    print('pair absolute difference of true scores',np.abs(np.diff(y,axis=2)).mean())
    print('corpus pair train+valid information gain by corpus',np.round((abs(models['recipe']-y)-abs(models['texts']-y)).mean((0,2)),5))
if __name__=='__main__':run()
