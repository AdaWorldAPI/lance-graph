import numpy as np, toy
from face import regression,spend,KINDS
N=toy.N; X,Y,F=toy.world(True,20000); sd=X.std(); rng=np.random.default_rng(12); cut=np.quantile(Y,2/3); P,Q=X[:4000],F[:4000]; base=toy.fwd(P,Q)[:,0]>cut
truth=np.array([((toy.fwd(np.where(np.arange(N)==k%N,X[10000:14000],P),Q)[:,0]>cut)!=base).mean() for k in toy.CAND]+[0,0])>=.02
Bs=(76,190,380); n=N+2; res={}; g=F[:,0]; C=np.column_stack([X,X[:,0]+.3*sd*rng.normal(size=len(X)),g+.3*g.std()*rng.normal(size=len(X))]); sc=C.std(0); C=(C-C.mean(0))/sc
def score(E,i): return toy.auc(np.abs(np.array([E[(i+k)%N,i] for k in toy.CAND]+[E[N,i],E[N+1,i]])),truth)
def draw(M):
    a,b=rng.integers(0,20000,(2,n*M)); k=np.repeat(np.arange(n),M); p=X[a].copy(); m=k<N; p[np.where(m)[0],k[m]]=X[b[m],k[m]]; D=Y[a]-toy.fwd(p,F[a]); A=np.where(m,(X[a,k%N]-X[b,k%N])/sd,rng.normal(size=len(a))-rng.normal(size=len(a))); return A.reshape(n,M),D.reshape(n,M,N)
for rep in range(20):
    tr=rng.choice(16000,300,replace=False); W,v=regression(C[tr],Y[tr],Y.std()); A,D=draw(390)
    for many in (True,False):
        for kind in KINDS:
            for i in ([None] if many else [int(rng.integers(N))]):
                c=np.zeros(n,int)
                def switch(t):
                    j=c[t]; c[t]+=1; return A[t,j],D[t,j] if many else D[t,j,i:i+1]
                for b,(E,_) in spend(kind,W if many else W[:,i:i+1],v,Y.std(),switch,Bs,rng).items():
                    s=np.mean([score(E,t) for t in range(N)]) if many else score(np.broadcast_to(E,(n,N)),i); res.setdefault((many,kind),{}).setdefault(b,[]).append(s)
print('watch alone',round(np.mean([score(W,t) for t in range(N)]),3))
for many in (True,False):
    print('read at 36 places' if many else 'read at one place')
    for k in KINDS: print(f'  {k:12s}',' '.join(f'B={b}: {np.mean(res[many,k][b]):.3f}' for b in Bs))
    for o in ('even','random','trusting'):
        t=[]
        for b in Bs: x=np.array(res[many,'doubt first'][b])-np.array(res[many,o][b]); q=x[np.random.default_rng(3).integers(0,20,(1000,20))].mean(1); t.append(f'B={b}: {x.mean():+.3f} ({np.quantile(q,.025):+.3f} to {np.quantile(q,.975):+.3f})')
        print(f'  doubt first minus {o}:',' | '.join(t))
