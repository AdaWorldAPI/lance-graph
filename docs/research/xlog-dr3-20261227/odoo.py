"""Questions per change in odoo-rs's recorded actions. python3 odoo.py actions.ndjson.gz
Only statement texts and whether a kept answer was right; no contents are printed."""
import gzip,json,re,sys
from collections import Counter
L=[json.loads(l) for l in gzip.open(sys.argv[1])]
T=Counter(); verbs=Counter(); per=[]; runs=Counter()
W=re.compile(r"\b(INSERT\s+INTO|UPDATE(?=\s+\"?\w+\"?\s+(?:AS\s+)?(?:\w+\s+)?SET)|DELETE\s+FROM)\s+\"?(\w+)",re.I)
tables=lambda q:set(re.findall(r'\b(?:FROM|JOIN)\s+"?(\w+)',q,re.I))|set(re.findall(r',\s*"?(\w+)"?\s+(?:AS\s+)?\w+\s+WHERE',q,re.I))
def setcols(q):
    m=re.search(r"\bSET\b(.*?)(\bFROM\b|\bWHERE\b|$)",q,re.I|re.S); p=re.match(r'\s*\(([^)]*)\)\s*=',m[1]) if m else None
    if p: return set(re.findall(r'\w+',p[1]))
    return set(re.findall(r'"?(\w+)"?\s*=',m[1])) if m else set()
for s in L:
    r=w=0; kept={}; dirty=False; ver=0; tab={}; col={}
    for a in s['asked']:
        q,ans=a[0],json.dumps(a[1:]); v=q.split()[0].upper(); verbs[v]+=1
        m=W.search(q)
        if 'nextval(' in q.lower() and not m: T['number drawn']+=1; continue
        if m:
            w+=1; ver+=1; t=m[2]; tab[t]=ver
            upd=m[1].upper().startswith('UPDATE')
            if upd:
                for c in setcols(q): col[t,c]=ver
            else: col[t,None]=ver
        elif v in('SELECT','WITH'):
            r+=1
            if q in kept:
                at,old=kept[q]; same=old==ans; T['asked again']+=1; T['again, answer the same']+=same
                ts=tables(q); names=set(re.findall(r'\w+',q))
                okv=at==ver; okt=all(tab.get(t,0)<=at for t in ts)
                okc=all(n<=at for (t,c),n in col.items() if t in ts and (c is None or c in names or '*' in q))
                for k,ok in(('version',okv),('table',okt),('column',okc)):
                    T[k+' keeps']+=ok; T[k+' keeps, wrong']+=ok and not same
                if okt and not same: runs[re.sub(r'\d+|\'[^\']*\'','#',re.sub(r'\s+',' ',q))[:150]]+=1
            kept[q]=(ver,ans)
    T['actions']+=1; T['with a write']+=w>0; T['questions']+=r; T['changes']+=w
    if w: per.append((r/w,r,w)); T['questions in writing actions']+=r
for k,v in T.items(): print(k,v)
print(verbs.most_common(12)); x=sorted(p[0] for p in per); n=len(x)
print('questions per change, writing actions: p10 %.1f median %.1f p90 %.1f; pooled %.1f'%(x[n//10],x[n//2],x[9*n//10],sum(p[1] for p in per)/sum(p[2] for p in per)))

for k,v in runs.most_common(12): print('  table rule wrong:',v,k)
print([re.sub(r'\s+',' ',a[0])[:200] for s in L for a in s['asked'] if a[0].split()[0].upper()=='WITH'][:2])
