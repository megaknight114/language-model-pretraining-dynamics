from pathlib import Path
import json,csv,statistics as st
from statistics import mean
M=['full','aligned','aux','cv','keep','switch','project']
SD=[11,23,37]
def readcsv(p):
    with open(p) as f:return [{k:v if k=='mode' or not v else float(v) for k,v in row.items()} for row in csv.DictReader(f)]
def save(p,rows):
    with open(p,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader();w.writerows(rows)
def train(m,s):
    p=Path('results')/f'{m}-{s}'
    return json.loads((p/'train.json').read_text())['hist']
def tab(m,s,t):
    return readcsv(Path('results')/f'{m}-{s}'/(t+'.csv'))
def data(m,s):
    rows=train(m,s)
    assert len(rows)==13
    r=tab(m,s,'test')[0]
    r.update({f'v{i}':row['val'] for i,row in enumerate(rows)})
    r['late']=mean(row['val'] for row in rows[-3:])
    r['raw_s']=rows[-1]['seconds']
    r['TF']=rows[-1]['tf']
    r['gain300']=train('full',s)[3]['val']-r['v3']
    r['test_delta']=r['test']-tab('full',s,'test')[0]['test']
    if m!='full':
        g=tab(m,s,'geometry')
        for row in g:
            for k in ('rho2','r','opt_a','keep_over_aux','cv_over_full'):
                r[k+str(int(row['step']))]=row[k]
    if m=='project':
        for key in ('conflict','unprojected_gap','abs_gap','base_gain'):
            r[key]=mean(row[key] for row in rows[1:])
    return r
def summary():
    rows=[data(m,s) for m in M for s in SD]
    agg={}
    for m in M:
        z=[r for r in rows if r['mode']==m]
        a={k:mean(r[k] for r in z) for k in z[0] if k not in ('mode','seed')}
        a['sd_test']=st.stdev(r['test'] for r in z)
        a['sd_delta']=st.stdev(r['test_delta'] for r in z)
        agg[m]=a
    return rows,agg
if __name__=='__main__':
    rows,agg=summary()
    save('per_seed.csv',rows)
    timing={}
    if Path('bench.csv').exists():
        b=readcsv('bench.csv')
        for m in set(r['mode'] for r in b):
            vals=[r['seconds'] for r in b if r['mode']==m]
            assert len(vals)==80
            timing[m]=mean(vals)
        timing['aligned']=timing['full']
        def runtime(m,n):
            if m=='switch':return timing['keep']*min(300,n)+timing['full']*max(0,n-300)
            return timing[m]*n
        costs=[]
        for m,a in agg.items():
            a['calibrated_s']=runtime(m,1200)
            for t in [4.6,4.5,4.2,4.1,4.0]:
                hits=[next((z for z in train(m,s) if z['val']<=t),None) for s in SD]
                costs.append(dict(mode=m,target=t,seeds_hit=sum(y is not None for y in hits),steps='|'.join(str(y['step']) if y else '-' for y in hits),
                 TF=mean(y['tf'] for y in hits) if all(hits) else None,
                 sec=mean(runtime(m,y['step']) for y in hits) if all(hits) else None))
        save('targets.csv',costs)
    save('summary.csv',[dict(mode=m,**a) for m,a in agg.items()])
    keys='v3 v6 v9 v12 late manual code test test_delta sd_delta rho2100 rho21200 r1200 keep_over_aux1200 raw_s calibrated_s conflict'.split()
    print('mode',*keys)
    for m in M:print(m,*[round(agg[m].get(k,0),5) for k in keys])
    for s in SD:
        print(s,*[round(tab(m,s,'test')[0]['test']-tab('full',s,'test')[0]['test'],5) for m in M])
