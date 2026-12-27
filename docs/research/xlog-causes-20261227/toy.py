import numpy as np
N=36; CAND=list(range(-6,7)); rng=np.random.default_rng(7)
def step(x,F,h=.025):
    f=lambda x:(np.roll(x,-1,-1)-np.roll(x,2,-1))*np.roll(x,1,-1)-x+F
    a=f(x);b=f(x+h/2*a);c=f(x+h/2*b);d=f(x+h*c);return x+h/6*(a+2*b+2*c+d)
def fwd(x,F):
    for _ in range(4): x=step(x,F)
    return x
def world(hidden,n,ens=200):
    x=8+rng.normal(size=(ens,N)); z=rng.normal(size=(ens,1)); X=[];Y=[];FF=[]
    for t in range(400+4*(n//ens+1)):
        z=z*.98+np.sqrt(1-.98**2)*rng.normal(size=(ens,1)); F=8+(4*z if hidden else 0*z)
        y=fwd(x,F)
        if t>=400 and t%4==0: X.append(x);Y.append(y);FF.append(F)
        x=y
    return np.concatenate(X)[:n],np.concatenate(Y)[:n],np.concatenate(FF)[:n]
def auc(s,t):
    a,b=s[t],s[~t]; return np.mean((a[:,None]>b)+.5*(a[:,None]==b))
def feats(X,F,i):
    prev=X[:,(i-1)%N]; g=F[:,0] if F.std()>0 else rng.normal(size=len(X))
    return np.column_stack([X[:,(i+k)%N] for k in CAND]+[prev+.3*X.std()*rng.normal(size=len(X)),g+.3*g.std()*rng.normal(size=len(X))])
def readers(A,y,B):
    q=np.quantile(A,[1/3,2/3],axis=0); a=(A>q[0]).astype(int)+(A>q[1]); b=(B>q[0]).astype(int)+(B>q[1]); J=A.shape[1]; w=(1-y).sum()/max(y.sum(),1); v=np.where(y,w,-1.)
    T=np.array([np.bincount(a[:,j],v,3) for j in range(J)]); c=np.take_along_axis(T.T,b,0)/len(y); M=c.sum(1)
    flip=((M[:,None]-c>0)!=(M[:,None]>0)).mean(0); cnt=np.abs(c).mean(0)
    m=np.full(J,np.inf)
    for j in range(J):
        for k in range(J):
            if k==j: continue
            t=np.bincount(3*a[:,k]+a[:,j],y,9).reshape(3,3); n=np.bincount(3*a[:,k]+a[:,j],minlength=9).reshape(3,3); e=n*(t.sum(1)/np.maximum(n.sum(1),1))[:,None]
            m[j]=min(m[j],np.abs((t-e).sum(0)).sum()/len(y))
    return dict(flip=flip,count=cnt,matched=m)
if __name__=='__main__':
  for hidden in (False,True):
    X,Y,F=world(hidden,20000); cut=np.quantile(Y,2/3); P,Q=X[:4000],F[:4000]; base=fwd(P,Q)[:,0]>cut
    eff=[]; runs=[]
    for k in CAND:
        P2=P.copy(); P2[:,k%N]=X[10000:14000,k%N]; d=(fwd(P2,Q)[:,0]>cut)!=base; eff.append(d.mean()); runs.append(d)
    eff=np.array(eff+[0,0]); truth=eff>=.02; runs=np.array(runs+[np.zeros(4000,bool)]*2)
    print('\nWORLD','hidden driver' if hidden else 'plain'); print(' event changed when place k is set:',' '.join(f'{k}:{100*e:.0f}%' for k,e in zip(CAND,eff)),'-> causes',[k for k,t in zip(CAND,truth) if t])
    print(' interventions, AUC by runs per candidate:',{r:round(np.mean([auc(runs[:,s:s+r].mean(1),truth) for s in range(0,4000-r+1,max(r,100))]),2) for r in (3,10,30,100,300)})
    for n in (300,1000,10000):
        R={}
        for i in range(N):
            tr=rng.choice(16000,n,replace=False); f=feats(X,F,i); y=Y[:,i]>cut
            for name,s in readers(f[tr],y[tr],f[16000:]).items():
                R.setdefault(name,[]).append((auc(s,truth),np.mean(s[13]>s[truth]),np.mean(s[14]>s[truth]),s[14]>s[truth].min()))
        print(f' {n} past cases | AUC | true causes ranked below the copy | below the gauge | gauge above at least one'); [print(f'   {k:8s} {a[0]:.2f} | {100*a[1]:3.0f} % | {100*a[2]:3.0f} % | {100*a[3]:3.0f} %') for k,a in ((k,np.mean(v,0)) for k,v in R.items())]
