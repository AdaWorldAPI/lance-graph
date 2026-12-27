import numpy as np, toy
rows=[l.split('\t') for l in open('face_tasks.tsv') if l[0]!='#'][1:]; TK=list(dict.fromkeys(r[0] for r in rows)); MK=list(dict.fromkeys(r[1] for r in rows))
G0=np.zeros((len(TK),len(MK)))
for t,m,v,_ in rows: G0[TK.index(t),MK.index(m)]=float(v)
SIG=2.
class World:
    def __init__(w,kind,r):
        w.k=kind; w.r=r; n=len(TK); w.G=G0[r.permutation(n)]; w.L=r.uniform(.2,.6,(n,3))*(r.uniform(size=(n,3))<.5); w.L[w.L.sum(1)==0,0]=.4; w.D=r.normal(0,3,(3,len(MK)))*(kind=='hidden')
        a,e=w.moments(20000); f=w.move(a,e); w.true=np.array([(a[:,t]@(f-w.move(w.off(a,t),e)))/(a[:,t]@a[:,t]) for t in range(n)])
    def moments(w,n):
        e=w.r.exponential(1,(n,3)); a=e@w.L.T+.15*np.abs(w.r.normal(size=(n,len(w.L)))); a[:,-1]=.8*a[:,-2]; return a,e
    off=staticmethod(lambda a,t:np.where(np.arange(a.shape[1])==t,0,a))
    def move(w,a,e): y=a@w.G; y=12*np.tanh(y/12) if w.k=='saturate' else y; return y+e@w.D
    def read(w,y): return y+w.r.normal(0,SIG,y.shape)
    def watch(w,n): a,e=w.moments(n); return a,w.read(w.move(a,e))
    def switch(w,t):   # of five moments the one where the task is strongest, for every reader alike
        a,e=w.moments(5); j=a[:,t].argmax(); a,e=a[j:j+1],e[j:j+1]; return a[0,t],(w.read(w.move(a,e))-w.read(w.move(w.off(a,t),e)))[0]
def regression(A,Y,tau):
    A=A-A.mean(0); Y=Y-Y.mean(0); s2=1.
    for _ in range(3):
        C=np.linalg.inv(A.T@A/s2+np.eye(A.shape[1])/tau**2); W=C@A.T@Y/s2; s2=((Y-A@W)**2).mean()
    return W,np.diag(C).copy()
class Reader:
    """Watched values W with variance v; switch-offs give sums per task. `check` compares the two over all markers."""
    def __init__(q,W,v,tau,check,use=True): n,m=W.shape; q.W,q.v,q.tau,q.check,q.use=W,v,tau,check,use; q.aa=np.zeros(n); q.ad=np.zeros((n,m)); q.dd=np.zeros(n); q.n=np.zeros(n)
    def add(q,t,a,d): q.aa[t]+=a*a; q.ad[t]+=a*d; q.dd[t]+=(d*d).sum(); q.n[t]+=1
    def state(q):
        n,m=q.W.shape; X=q.ad/np.maximum(q.aa,1e-12)[:,None]; rss=(q.dd-(X*q.ad).sum(1)).sum(); dof=max((q.n-1).clip(0).sum()*m,1); s2=rss/dof if (q.n>1).any() else 2*SIG**2; vx=np.where(q.n>0,s2/np.maximum(q.aa,1e-12),np.inf)
        if not q.use: w=np.where(q.n>0,1/(vx+1e-12),0); p=w+1/q.tau**2; return X*(w/p)[:,None],1/p
        b=np.where(q.n>0,(((X-q.W)**2).mean(1)-q.v-vx).clip(0),0) if q.check else 0
        pw=1/(q.v+b+1e-12); px=np.where(q.n>0,1/(vx+1e-12),0); p=pw+px; return (q.W*pw[:,None]+X*px[:,None])/p[:,None],1/p
def spend(kind,W,v,tau,switch,Bs,r):
    n=len(W); q=Reader(W,v,tau,kind!='trusting',kind!='even'); out={}
    order=r.permutation(n)
    for b in range(max(Bs)):
        t=order[b%n] if kind=='even' or (kind in('doubt first','trusting') and b<n) else int(r.integers(n)) if kind=='random' else int(q.state()[1].argmax())
        q.add(t,*switch(t))
        if b+1 in Bs: out[b+1]=q.state()
    return out
KINDS=('even','random','doubt first','trusting'); BS=(10,20,40,80)
def face(kind,seeds):
    res={}; tell=[]; wat=[]
    for s in seeds:
        r=np.random.default_rng([s,{'add':0,'saturate':1,'hidden':2}[kind]]); w=World(kind,r); size=np.sqrt((w.true**2).mean()); err=lambda W:np.sqrt(((W-w.true)**2).mean())/size
        Wv={n:regression(*w.watch(n),size) for n in (300,10000)}; W,v=Wv[300]; un=np.sqrt(v)>.5*size; tell.append((un[-2:].mean(),un[:-2].mean())); wat.append([err(Wv[n][0]) for n in (300,10000)])
        for k in KINDS:
            for b,(E,_) in spend(k,W,v,size,w.switch,BS,r).items(): res.setdefault(k,{}).setdefault(b,[]).append(err(E))
    print(f'\n{kind.upper()}: watch alone, error {np.mean(wat,0)[0]:.2f} with 300 moments, {np.mean(wat,0)[1]:.2f} with 10,000; says "cannot tell" for the locked pair {100*np.mean(tell,0)[0]:.0f} %, others {100*np.mean(tell,0)[1]:.0f} %')
    for k in KINDS: print(f'  {k:12s}',' '.join(f'B={b}: {np.mean(res[k][b]):.3f}' for b in BS))
    for o in ('random','even','trusting'):
        d=[]
        for b in BS:
            x=np.array(res['doubt first'][b]); y=np.array(res[o][b]); bs=np.random.default_rng(1).integers(0,len(x),(1000,len(x))); q=100*(x[bs].mean(1)/y[bs].mean(1)-1); d.append(f'B={b}: {100*(x.mean()/y.mean()-1):+.0f} % ({np.quantile(q,.025):+.0f} to {np.quantile(q,.975):+.0f})')
        print(f'  doubt first against {o}:',' | '.join(d))
def weather():
    N=toy.N; X,Y,F=toy.world(True,20000); sd=X.std(); rng=np.random.default_rng(9); cut=np.quantile(Y,2/3); P,Q=X[:4000],F[:4000]; base=toy.fwd(P,Q)[:,0]>cut; eff=[]
    for k in toy.CAND: P2=P.copy(); P2[:,k%N]=X[10000:14000,k%N]; eff.append(((toy.fwd(P2,Q)[:,0]>cut)!=base).mean())
    truth=np.array(eff+[0,0])>=.02; Bs=(75,150,450); res={}; w0=[]
    for i in range(N):
        tr=rng.choice(16000,300,replace=False); f=toy.feats(X,F,i); sc=f.std(0); mu=f.mean(0); W,v=regression((f[tr]-mu)/sc,Y[tr,i:i+1],Y.std()); w0.append(toy.auc(np.abs(W[:,0]),truth))
        n=len(sc); pool={k:[] for k in range(n)}
        for k in range(len(toy.CAND)):
            a=rng.choice(20000,460); b=rng.choice(20000,460); p=X[a].copy(); c=(i+toy.CAND[k])%N; p[:,c]=X[b,c]; pool[k]=list(zip((X[a,c]-X[b,c])/sc[k],(Y[a,i]-toy.fwd(p,F[a])[:,i])[:,None]))
        for k in (13,14): pool[k]=[(x,np.zeros(1)) for x in (rng.normal(size=460)-rng.normal(size=460))]
        for k in KINDS:
            it={t:iter(pool[t]) for t in range(n)}
            for b,(E,_) in spend(k,W,v,Y.std(),lambda t:next(it[t]),Bs,rng).items(): res.setdefault(k,{}).setdefault(b,[]).append(toy.auc(np.abs(E[:,0]),truth))
    print(f'\nTOY WEATHER with the hidden driver, 300 watched cases, AUC (simple matching earlier: 0.85). Watch alone by regression {np.mean(w0):.2f}')
    for k in KINDS: print(f'  {k:12s}',' '.join(f'B={b}: {np.mean(res[k][b]):.3f}' for b in Bs))
    for b in Bs: x=np.array(res['doubt first'][b])-np.array(res['even'][b]); s=np.random.default_rng(2).integers(0,N,(1000,N)); print(f'  doubt first minus even at {b}: {x.mean():+.3f} ({np.quantile(x[s].mean(1),.025):+.3f} to {np.quantile(x[s].mean(1),.975):+.3f})')
if __name__=='__main__':
    print(f'{len(rows)} measured values, {len(TK)} tasks, {len(MK)} markers')
    for k in ('add','saturate','hidden'): face(k,range(200))
    weather()
