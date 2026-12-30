"""Questions about Ada's probe, on the same trace. python3 trace2.py dr3_reuse.py's trace"""
import sys; sys.dont_write_bytecode=True
from collections import Counter
import dr3_reuse as A
def load(path):
    L=[l.split() for l in open(path)]; roots=list(map(int,L[1][1:])); h=[A.edit(set(),L[2][1:])]; m=[]
    for r in L[3:]:
        if r[0]=='C':
            if r[1:]: m.append((len(h)-1,r[1:]))
            h.append(A.edit(h[-1],r[1:]))
    return m,h,roots
m,h,roots=load(sys.argv[1]); H=4
T=Counter(); first=Counter(); miss=set(); missev=set(); foot=[]; twice=Counter(); hz=Counter(); src=Counter()
for base,ch in m:
    s=h[base]; t=A.edit(s,ch); a,x=A.graph(s); b,y=A.graph(t)
    d=[(i,j,y[i,j]-x[i,j]) for i,j in x.keys()|y.keys() if x[i,j]!=y[i,j]]
    pres=[(i,j) for i,j in x.keys()^y.keys()]
    # steps still possible from a node, in the old or the new graph
    both={i:{j for g in(a,b) for j,_ in g.get(i,())} for i in a.keys()|b.keys()}
    left=lambda j,n:n==0 or any(left(k,n-1) for k in both.get(j,()))
    said={int(c[1:].split(':')[1]) for c in ch}
    for r in roots:
        u=A.reach(a,r)
        if len(u)<8: continue
        T['pairs']+=1; p,q=A.walks(a,r),A.walks(b,r)
        T['statement at a reachable node']+=not u.isdisjoint(said)
        hits=[k for k in range(H) if any(p[k].get(i,0) for i,_,_ in d)]
        k0=next((k for k in range(H+1) if p[k]!=q[k]),None)
        if k0: first[k0]+=1
        for n in range(1,H+1):
            hz[n,'final changed']+=p[n]!=q[n]
            hz[n,'reach same, final changed']+=p[n]!=q[n] and u==A.reach(b,r)
        fin=p[H]!=q[H]; T['final changed']+=fin; T['one-sided']+=bool(hits)
        two=any(p[k].get(i,0) and left(j,H-1-k) or q[k].get(i,0) and left(j,H-1-k) for k in range(H) for i,j,_ in d)
        T['two-sided']+=two; T['two-sided missed']+=fin and not two
        old2=any(p[k].get(i,0) and left(j,H-1-k) for k in range(H) for i,j,_ in d)
        T['two-sided, old prefix only']+=old2; T['two-sided old prefix missed']+=fin and not old2
        if fin and all(i not in u for i,_ in pres): miss|={(i,j) for i,j,_ in d if i in u}; missev.add(base)
        if k0:
            work=sum(len(a.get(i,())) for k in range(H) for i in p[k])
            # carrying only the difference forward
            e=[Counter() for _ in range(H+1)]
            c=0
            for k in range(H):
                for i,v in e[k].items():
                    for j,w in b.get(i,()): e[k+1][j]+=v*w; c+=1
                for i,j,w in d:
                    if p[k].get(i,0): e[k+1][j]+=p[k][i]*w; c+=1
                e[k+1]=Counter({i:v for i,v in e[k+1].items() if v})
                chk={i:p[k+1].get(i,0)+e[k+1][i] for i in p[k+1].keys()|e[k+1].keys()}
                assert {i:v for i,v in chk.items() if v}==q[k+1]
            foot.append((c,work))
for k,v in T.items(): print(k,v)
print('first changed hop',sorted(first.items())); print('misses: events',len(missev),'edges',sorted(miss))
for n in range(1,H+1): print('horizon',n,hz[n,'final changed'],'reach same:',hz[n,'reach same, final changed'])
r=sorted(c/w for c,w in foot); print('delta edges walked / all edges walked: median %.3f p90 %.3f; total %.3f; dearer than full: %d of %d'%(r[len(r)//2],r[int(.9*len(r))],sum(c for c,_ in foot)/sum(w for _,w in foot),sum(c>=w for c,w in foot),len(foot)))
