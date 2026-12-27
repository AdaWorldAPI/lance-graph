"""A stricter reading of odoo-rs's recorded actions. python3 odoo2.py actions.ndjson.gz
Prints counts and statement shapes only, never the contents of a row.
Each action is its own transaction and starts with nothing kept. What is not understood counts against reuse."""
import gzip,json,re,sys
from collections import Counter
L=[json.loads(l) for l in gzip.open(sys.argv[1])]
WR=re.compile(r'\b(INSERT\s+INTO|DELETE\s+FROM)\s+"?(\w+)|\bUPDATE\s+"?(\w+)"?\s+(?:AS\s+)?(?:\w+\s+)?SET\b',re.I)
RD=re.compile(r'\b(?:FROM|JOIN)\s+(?:ONLY\s+)?"?(\w+)',re.I)
VOL=re.compile(r'\b(now|random|clock_timestamp|statement_timestamp|currval|txid_current|gen_random_uuid)\s*\(',re.I)
shape=lambda q:re.sub(r"\s+",' ',re.sub(r"'(?:[^']|'')*'|\b\d+(?:\.\d+)?\b",'?',q)).strip()
def rows(a):
    a=a[0] if a else None
    if not isinstance(a,dict): return json.dumps(a)
    return json.dumps([a.get('names'),sorted(json.dumps(r) for r in a.get('rows') or [])])
T=Counter(); shapes=Counter(); wrong=Counter(); per_state=Counter(); verbs=Counter(); order=0
for s in L:
    T['actions']+=1; ver=0; tab={}; every=0; kept={}; bind={}; uses=Counter()
    for a in s['asked']:
        q=a[0]; v=q.split()[0].upper(); verbs[v]+=1
        if v in('SAVEPOINT','RELEASE','ROLLBACK','BEGIN','COMMIT','SET','LOCK'):
            T['transaction words']+=1
            if v=='ROLLBACK': kept.clear()
            continue
        w=[(m[1],(m[2] or m[3]).lower()) for m in WR.finditer(q)]; seq='nextval(' in q.lower() or 'setval(' in q.lower()
        if w or seq:
            T['write statements']+=bool(w); T['numbers drawn']+=seq
            T['write inside WITH or SELECT']+=bool(w) and v in('WITH','SELECT')
            ver+=bool(w)
            for verb,t in w:
                tab[t]=ver
                if verb and verb.upper().startswith('DELETE'): every=ver    # it may remove rows elsewhere
            if w: continue
            if seq: continue
        T['questions']+=1; k=shape(q); shapes[k]+=1; ans=rows(a[1:])
        reads={t.lower() for t in RD.findall(q)}
        known=bool(reads) and not VOL.search(q)
        T['questions with no table found']+=not reads; T['questions reading a clock or the like']+=bool(VOL.search(q))
        T['shape asked before in the action']+=k in bind; bind[k]=1
        if q in kept:
            at,old,raw=kept[q]; same=old==ans; T['same text again']+=1; T['  same answer']+=same
            T['  same rows in another order']+=same and raw!=json.dumps(a[1:])
            naive=all(tab.get(t,0)<=at for t in reads); strict=known and naive and every<=at
            for n,ok in(('version',at==ver),('tables read',naive),('tables read, strict',strict)):
                T[f'  reuse by {n}']+=ok; T[f'  reuse by {n}, wrong']+=ok and not same
                if ok and not same and n=='tables read, strict': wrong[k[:160]]+=1
            if strict: uses[q]+=1; kept[q]=(at,old,raw); continue
        kept[q]=(ver,ans,json.dumps(a[1:])); 
        if uses[q]: per_state[uses[q]]+=1; uses[q]=0
    for q in kept: per_state[uses[q]]+=1
for k,v in T.items(): print(f'{k}: {v}')
print('statement kinds',verbs.most_common()); print('distinct shapes',len(shapes))
print('reuses of one kept answer before it is dropped (strict): count of answers',sorted(per_state.items())[:12])
for k,v in wrong.most_common(5): print('strict but wrong:',v,k)
