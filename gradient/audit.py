from evaluation import *
from summarize import summary,train,readcsv
db=load_data()
z=clean(db)
def keys(u):
    return {a.numpy().tobytes() for a in u}
trainset=set().union(*(keys(v) for k,v in db.items() if k.endswith('train')))
va=evalsets(db)
test=keys(torch.cat([z[d+'_test'][:768] for d in ('manual','code')]))
assert len(test)==1536 and test.isdisjoint(trainset)
assert test.isdisjoint(set.union(*map(keys,va)))
for d,hold in zip(('manual','code'),va):
    print(d,'raw_test',len(db[d+'_test']),'clean_test',len(z[d+'_test']),'exact_matches_train',len(keys(db[d+'_test'])&trainset),'val_matches_train',len(keys(hold)&trainset))
for s in SEEDS:
    for a,b in zip(train('keep',s)[:4],train('switch',s)[:4]):
        assert abs(a['val']-b['val'])<1e-6
    for m in MODES:
        p=R/f'{m}-{s}'
        rows=train(m,s)
        assert len(rows)==13 and all(row['step']==100*i and math.isfinite(row['val']) for i,row in enumerate(rows))
        assert math.isclose(rows[-1]['tf'],6*big*N*(11/9 if m=='project' else 1))
        if m!='full':assert abs(rows[0]['val']-train('keep',s)[0]['val'])<1e-6
assert len(summary()[0])==21
assert len(readcsv('spaces.csv'))==18
print('PASS split checks, 21 complete training and test runs, branch equality, work counts and probes.')
