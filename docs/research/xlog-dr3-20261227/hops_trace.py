"""Occupancy and size of the difference per hop, for comparing a sparse continuation with a dense one (EXO-666).
python3 hops_trace.py trace.txt hops.tsv     (needs dr3_reuse.py beside it)
One row per relevant root and accepted change: rows of the vector and of the difference at each hop, edges walked, largest values."""
import sys; sys.dont_write_bytecode=True
from collections import Counter
import dr3_reuse as A
L=[l.split() for l in open(sys.argv[1])]; roots=list(map(int,L[1][1:])); h=[A.edit(set(),L[2][1:])]; m=[]
for r in L[3:]:
    if r[0]=='C':
        if r[1:]: m.append((len(h)-1,r[1:]))
        h.append(A.edit(h[-1],r[1:]))
out=open(sys.argv[2],'w'); H=4
print('base','root','edges','changed_cells',*(f'{n}{k}' for k in range(1,H+1) for n in('vector','diff','edges_full','edges_diff')),'largest','largest_diff',sep='\t',file=out)
tot=[Counter() for _ in range(H+1)]; n=0; single=Counter()
for base,ch in m:
    a,x=A.graph(h[base]); b,y=A.graph(A.edit(h[base],ch))
    d=[(i,j,y[i,j]-x[i,j]) for i,j in x.keys()|y.keys() if x[i,j]!=y[i,j]]; at={i for i,_,_ in d}
    for r in roots:
        if len(A.reach(a,r))<8: continue
        p,q=A.walks(a,r),A.walks(b,r)
        if p==q: continue
        n+=1; e=Counter(); row=[]; big=0
        for k in range(1,H+1):
            full=sum(len(b.get(i,())) for i in q[k-1]); f=Counter(); c=0
            for i,v in e.items():
                for j,w in b.get(i,()): f[j]+=v*w; c+=1
            for i,j,w in d:
                if p[k-1].get(i): f[j]+=p[k-1][i]*w; c+=1
            e=Counter({i:v for i,v in f.items() if v})
            assert {i:v for i in p[k].keys()|e.keys() if (v:=p[k].get(i,0)+e[i])}==q[k]
            row+=[len(q[k]),len(e),full,c]; big=max([big,*map(abs,e.values())])
            tot[k].update(v=len(q[k]),d=len(e),f=full,c=c)
        print(base,r,len(y),len(d),*row,max(v for z in q for v in z.values()),big,sep='\t',file=out)
print(n,'relevant pairs'); print('hop: rows of the vector, of the difference; edges walked full, difference (means)')
for k in range(1,H+1): print(k,*(round(tot[k][z]/n,1) for z in 'vdfc'))
