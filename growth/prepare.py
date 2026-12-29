import sys,os,re,subprocess,random,hashlib,sysconfig,json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer,models,pre_tokenizers,trainers,decoders
os.environ['RAYON_NUM_THREADS']='3'
T=128;V=1024
def digest(x):return hashlib.sha256(x).hexdigest()
def render(p):
    try:
        text=subprocess.run(['/usr/bin/mandoc','-Tascii','-O','width=160',str(p)],capture_output=True,timeout=5).stdout.decode('utf8','replace')
        lines=re.sub('.\x08','',text).splitlines()
        return '\n'.join(' '.join(line.split()) for line in lines[1:-1]).strip()
    except Exception:return ''
def documents():
    seen=set()
    terms=set()
    roots=[Path('/usr/share/man'),Path('/Library/Developer/CommandLineTools/usr/share/man')]
    ps=[]
    for root in roots:
        for p in sorted(root.glob('man*/*')):
            if not p.is_file() or p.stat().st_size<700:continue
            h=digest(p.read_bytes())
            if h in seen:continue
            seen.add(h);ps.append(p)
    print('manuals',len(ps),flush=True)
    with ThreadPoolExecutor(5) as pool:
        for p,x in zip(ps,pool.map(render,ps)):
            if len(x)>600:yield 'manual',p.name,x
    root=Path(sysconfig.get_path('stdlib'))
    for p in sorted(root.rglob('*.py')):
        parts=p.relative_to(root).parts
        if any(y in parts for y in ['test','tests','site-packages','dist-packages','idlelib','turtledemo','ensurepip']):continue
        if 800<=p.stat().st_size<300000:
            yield 'code',p.relative_to(root).as_posix(),p.read_text(errors='replace')
def prepare():
    docs={'manual':[],'code':[]}
    seen=set()
    for domain,name,x in documents():
        # Avoid repeated headers, license and boilerplate lines crossing the boundaries.
        kept=[]
        for line in x.splitlines():
            key=' '.join(line.lower().split())
            if len(key)>48:
                if key in seen:continue
                seen.add(key)
            kept.append(line)
        s='\n'.join(kept)
        if len(s)>600:docs[domain].append((name,s))
    parts={}
    for k,d in docs.items():
        random.Random(804).shuffle(d)
        a=int(.90*len(d));b=int(.95*len(d))
        for tag,ss in [('train',d[:a]),('val',d[a:b]),('test',d[b:])]:
            parts[k+'_'+tag]=ss
    print('raw',[(k,len(v),sum(len(x) for _,x in v)) for k,v in parts.items()],flush=True)
    tk=Tokenizer(models.BPE())
    tk.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder=decoders.ByteLevel()
    tk.train_from_iterator((x for k,v in parts.items() if k.endswith('train') for _,x in v),
       trainer=trainers.BpeTrainer(vocab_size=V,special_tokens=['<|endofdoc|>'],initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),show_progress=False))
    assert tk.get_vocab_size()==V
    tk.save('tokenizer.json')
    records=[];arrays={};meta={}
    for k,ss in parts.items():
        rows=[]
        for name,x in ss:
            a=tk.encode(x).ids+[0]
            # contiguous next-token windows sharing a single boundary token within each document
            rows.extend(a[i:i+T+1] for i in range(0,len(a)-T,T))
            records.append([k,name,digest(x.encode()),len(a)])
        r=np.asarray(rows,dtype=np.int16)
        assert r.ndim==2 and len(r)>=256
        meta[k]=dict(docs=len(ss),blocks=len(r),positions=len(r)*T,hash=digest(r.tobytes()))
        arrays[k]=r
    print(meta,flush=True)
    np.savez('data.npz',**arrays)
    Path('data.json').write_text(json.dumps(meta,indent=2))
    Path('manifest.json').write_text(json.dumps(records))
if __name__=='__main__':prepare()
