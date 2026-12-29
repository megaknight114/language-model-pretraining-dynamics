"""Only use the full 64-window target. Ridge penalty selected by leaving out entire training corpora."""
from pretrain_score import *
def xy(test):
    d=gather(test)
    y=d['best'][10::11]
    xs={m:features(d,m).numpy()[10::11].astype(float) for m in FEATURES}
    p=np.stack([np.load('probes/'+f.stem+'.npy') for f in names(test)])
    xs['response']=np.column_stack([xs['texts'],p])
    return xs,y,p,d['ids'][10::11,1]
def fit(x,y,xnew,reg):
    mu=x.mean(0);sd=x.std(0).clip(1e-8)
    x=(x-mu)/sd
    a=np.linalg.solve(x.T@x+reg*np.eye(x.shape[1]),x.T@(y-y.mean()))
    return y.mean()+(xnew-mu)/sd@a
def run():
    X,Y,_,c=xy(False);U,y,p,k=xy(True)
    preds={};out=[]
    preds['size']=np.array([Y[X['recipe'][:,0]==v].mean() for v in U['recipe'][:,0]])
    for m in X:
        xx=X[m];uu=U[m]
        def cv(a):
            losses=[]
            for j in np.unique(c):
                ix=c!=j;losses.extend(abs(Y[~ix]-fit(xx[ix],Y[ix],xx[~ix],a)))
            return np.mean(losses)
        a=min([.01,.1,1.,10.,100.,1000.],key=cv)
        preds['ridge_'+m]=fit(xx,Y,uu,a)
        print(m,'lambda',a)
    d=gather(True)
    for m in FEATURES:preds[m]=predict(d,m)[10::11]
    def gap(x):return x[1::2]-x[::2]
    def hit(x):return float(np.mean((gap(y)*gap(x)>0)+.5*(gap(y)*gap(x)==0)))
    for m,pr in preds.items():
        t=y.reshape(8,8,2).mean(2);u=pr.reshape(8,8,2).mean(2)
        chosen=u.argmin(0)
        row=dict(model=m,mae=np.abs(pr-y).mean(),r2=1-np.mean((y-pr)**2)/np.var(y),mae_small=abs(pr-y)[k<20].mean(),mae_big=abs(pr-y)[k>=20].mean(),twin_accuracy=hit(pr),regret=(t[chosen,np.arange(8)]-t.min(0)).mean() if m!='size' else 'NA')
        out.append(row)
        print(m,*(round(v,5) if v!='NA' else v for v in list(row.values())[1:]))
    save('checks.csv',out)
    print('fixed largest regret',np.mean(t[-1]-t.min(0)))
    print('initial NLL accuracy',hit(p[:,5]),'negative gradient cosine',hit(-p[:,11]),'negative signed descent',hit(-p[:,12]))
    print('size only in-sample fraction',1-y.reshape(8,2,4,2).var((0,2,3)).mean()/y.var())
    save('linear_predictions.csv',[dict(corpus=k[i],actual=y[i],**{m:v[i] for m,v in preds.items()}) for i in range(len(y))])
if __name__=='__main__':run()
