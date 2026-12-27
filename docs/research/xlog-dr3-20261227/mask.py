"""H4: the horizon-k state for withdrawals as a mask over the causes.  H5: witnesses of a joined answer."""
import itertools, random
def live(n,E):
    A=[[] for _ in range(n)]
    for u,v in E:A[u].append(v)
    s={0};q=[0]
    for x in q:
        for y in A[x]:
            if y not in s:s.add(y);q.append(y)
    return frozenset(s)
def ok(n,E,H,k):
    # a withdrawal outside H cannot hurt H, so only subsets of H can break it; E without it must agree
    return all(live(n,H-set(F))==live(n,E-set(F)) for j in range(k+1) for F in itertools.combinations(sorted(H),j))
def shrink(n,E,k,rng):
    H=set(E); o=list(E); rng.shuffle(o)
    for e in o:
        if ok(n,E,H-{e},k): H.discard(e)
    return H
rng=random.Random(1); U=[(u,v) for u in range(4) for v in range(1,4) if u!=v]
for k in (0,1,2):
    worst=0;tot=0;al=0
    for g in range(1<<len(U)):
        E={e for i,e in enumerate(U) if g>>i&1}; H=shrink(4,E,k,rng); assert ok(4,E,H,k)
        worst=max([worst]+[sum(v==w for _,v in H) for w in range(1,4)]); tot+=len(H); al+=len(E)
    print(f"4 nodes, all graphs, horizon {k}: kept {tot} of {al} edges, at most {worst} into one node")
for n,k,trials in ((10,1,40),(16,1,15),(10,2,6),(12,2,3)):
    for p in (.3,.9):
        w=0;t=a=0
        for _ in range(trials):
            E={(u,v) for u in range(n) for v in range(1,n) if u!=v and rng.random()<p}; H=shrink(n,E,k,rng)
            w=max([w]+[sum(v==x for _,v in H) for x in range(1,n)]);t+=len(H);a+=len(E)
        print(f"{n} nodes, density {p}, horizon {k}: kept {t/trials:.1f} of {a/trials:.1f} edges, at most {w} into one node")
# a mask is not enough for additions: E and its mask must also agree after an addition
E={(0,1),(2,3)}; H=shrink(4,E,1,rng); print("mask for withdrawals of",E,"->",H,"; then add 0->2:",set(live(4,E|{(0,2)})),"vs",set(live(4,H|{(0,2)})))
# H5: answer (a,c) of r(a,b),s(b,c): witness b uses rows r(a,b), s(b,c), no two witnesses share a row
bad=0
for k in (1,2,3):
    for m in range(0,7):
        for F in itertools.combinations([(q,b) for q in 'rs' for b in range(m)],min(k,2*m)):
            hit={b for _,b in F}; full=len(set(range(m))-hit)>0; kept=len(set(range(min(m,k+1)))-hit)>0; bad+=full!=kept
print("two-step answer, keep only k+1 witnesses:",bad,"wrong for k=1,2,3 and up to 6 witnesses; the count needs all of them")
# triangle total: witnesses share rows
def tri_kernel(k,trials=300):
    worst=0;bad=0
    for _ in range(trials):
        N=5; R=[{(i,j) for i in range(N) for j in range(N) if rng.random()<.45} for _ in range(3)]
        W=[((0,a,b),(1,b,c),(2,a,c)) for a,b in R[0] for c in range(N) if (b,c) in R[1] and (a,c) in R[2]]
        # greedy kernel: keep w only if the witnesses kept so far can all be hit by k rows none of which is in w
        K=[]
        for w in W:
            def hits(rest,k,ban):
                rest=[x for x in rest]
                if not rest:return True
                if k==0:return False
                return any(hits([y for y in rest if e not in y],k-1,ban) for e in rest[0] if e not in ban)
            if hits(K,k,set(w)):K.append(w)
        worst=max(worst,len(K))
        rows={e for w in W for e in w}
        for j in range(1,k+1):
            for _ in range(60):
                F=set(rng.sample(sorted(rows),min(j,len(rows)))) if rng.random()<.5 or not K else set(rng.sample(sorted({e for w in K for e in w}),min(j,len({e for w in K for e in w}))))
                bad+=any(not(F&set(w)) for w in W)!=any(not(F&set(w)) for w in K)
    return worst,bad
for k in (1,2): print(f"'is there a triangle', horizon {k}: witnesses kept at most, wrong:",tri_kernel(k))
