import sys,numpy as np
from scipy.ndimage import map_coordinates
D=sys.argv[1]; a=6.371e6; NL,NP=240,121; H=1800.; MM=60; lat=np.linspace(-90,90,NP); ph=np.deg2rad(lat); cp=np.cos(ph); f=2*7.292e-5*np.sin(ph); dy=a*np.deg2rad(1.5); m=np.arange(MM+1)
keep=(m[:,None]<=np.maximum(90*cp,1.)); cpi=1/np.maximum(cp,np.cos(np.deg2rad(89.2)))
la=ph[None]; lo=(np.arange(NL)*2*np.pi/NL)[:,None]; P=np.stack(np.broadcast_arrays(np.cos(la)*np.cos(lo),np.cos(la)*np.sin(lo),np.sin(la)),-1); ar=np.broadcast_to(cp,(NL,NP)).clip(0)
def solver(g):
    I=np.zeros((MM+1,NP,NP)); ch=np.cos((ph[1:]+ph[:-1])/2)
    for k in m:
        A=np.zeros((NP,NP))
        for j in range(1,NP-1): A[j,j-1]=ch[j-1]/cp[j]; A[j,j+1]=ch[j]/cp[j]; A[j,j]=-(ch[j-1]+ch[j])/cp[j]-(k*np.deg2rad(1.5)/cp[j])**2-g*dy*dy
        for j,n in ((0,1),(NP-1,NP-2)): A[j,j]=1; A[j,n]=-1 if k==0 else 0
        R=np.eye(NP)*dy*dy; R[0,0]=R[-1,-1]=0
        I[k]=(np.linalg.pinv(A,rcond=1e-9) if k==0 and g==0 else np.linalg.inv(A))@R
    return I.astype('f4')
F=lambda x:np.fft.rfft(x,axis=1)[:,:MM+1]*keep; G=lambda X:np.fft.irfft(X,NL,axis=1).astype('f4')
ein=lambda I,X:np.matmul(I,X.transpose(1,2,0).astype('c8')).transpose(2,0,1)
NU=.3   # chosen with the radius on 2009-2011 (tried .02 to 1)
def smooth(q):   # damping of grid noise: fourth differences along the meridian, m^4 along the circle
    d=q.copy(); d[...,2:-2]-=NU*(q[...,:-4]-4*q[...,1:-3]+6*q[...,2:-2]-4*q[...,3:-1]+q[...,4:])/16; X=F(d)*np.exp(-NU*(m[:,None]/np.maximum(120*cp,1.))**4); return G(X)
def dphi(x): 
    d=np.zeros_like(x); d[...,1:-1]=(x[...,2:]-x[...,:-2])/(2*dy); return d
def wind(q,I):
    S=ein(I,F(q)); psi=G(S); return -dphi(psi),G(1j*m[:,None]*S)*(cpi/a),psi
def rhs(q,I):
    u,v,_=wind(q,I); return -(u*G(1j*m[:,None]*F(q))*(cpi/a)+v*dphi(q+f)).astype('f4')
def vort(u,v):
    z=G(1j*m[:,None]*F(v))*(cpi/a)-dphi(u*cp)*cpi; z[...,[0,-1]]=0; return G(F(z))
def toq(z,g,I0):   # z = relative vorticity; the stored q is z - g*psi
    psi=G(ein(I0,F(z))); return z-g*psi
def run(q,I,hook=None,n=48):
    out=[q]
    for s in range(n):
        k1=rhs(q,I);k2=rhs(q+H/2*k1,I);k3=rhs(q+H/2*k2,I);k4=rhs(q+H*k3,I); q=smooth(G(F(q+H/6*(k1+2*k2+2*k3+k4))))
        if hook: q=hook(q,s+1)
        if (s+1)%12==0: out.append(q)
    return np.array(out)
def lows(p):
    q=p/100; o=[]
    for i in range(NL):
        for j in np.where((np.abs(lat)>=30)&(np.abs(lat)<=70))[0]:
            if q[i,j]<1005 and q[i,j]<min(q[i-1,j],q[(i+1)%NL,j],q[i,j-1],q[i,j+1]) and q[i,j]<=q[P@P[i,j]>np.cos(700/6371)].min(): o.append(P[i,j])
    return np.array(o)
def load(y,every):
    d=np.load(f'{D}/causes_{y}.npz'); s=1 if float(d['t850'][:4,:,0].mean())<float(d['t850'][:4,:,-1].mean()) else -1
    T=np.arange(0,120,every); U,V=((d[w+'850']+d[w+'300'])/2 for w in 'uv'); 
    tr=[]
    for t in T:
        L=[lows(d['p'][t+k]) for k in range(5)]; tk=[]
        for c in L[0]:
            path=[c]
            for k in range(1,5):
                w=L[k]@path[-1]; b=w.argmax()
                if w[b]<np.cos(900/6371): break
                path.append(L[k][b])
            tk.append(path)
        tr.append(tk)
    return U[T[:,None]+np.arange(5)].astype('f4'),V[T[:,None]+np.arange(5)].astype('f4'),tr
def taper(c,r0=500.,r1=700.): r=np.arccos((P@c).clip(-1,1))*6371; return ((r1-r)/(r1-r0)).clip(0,1)
def at(path,h):   # place on a path, 6-hourly points, hours h; None when the low is lost
    k=int(h//6); x=h/6-k
    if k>=len(path)-1: return path[-1] if h==6*(len(path)-1) else None
    c=(1-x)*path[k]+x*path[k+1]; return c/np.linalg.norm(c)
def hold(Q,paths):
    def h(q,s):
        t=s*.5; k=min(int(t//6),3); x=t/6-k; tr=(1-x)*Q[:,k]+x*Q[:,k+1]; q=q.copy()
        for b,ps in enumerate(paths):
            w=0
            for p in ps:
                c=at(p,t)
                if c is not None: w=np.maximum(w,taper(c))
            q[b]+=(w*(tr[b]-q[b])).astype('f4') if len(ps) else 0
        return q
    return h
gx=np.arange(-1500,1501,150.)
def frame(c):
    e=np.array([-c[1],c[0],0]); e/=np.linalg.norm(e); n=np.cross(c,e); return e,n*np.sign(c[2])
def sample(fld,c):  # storm frame: x east, y towards the pole, sign of rotation removed
    e,n=frame(c); x,y=np.meshgrid(gx/6371,gx/6371,indexing='ij'); r=np.hypot(x,y); sn=np.sinc(r/np.pi); p=np.cos(r)[...,None]*c+sn[...,None]*(x[...,None]*e+y[...,None]*n)
    i=np.rad2deg(np.arctan2(p[...,1],p[...,0]))%360/1.5; j=(np.rad2deg(np.arcsin(p[...,2].clip(-1,1)))+90)/1.5
    return map_coordinates(np.concatenate([fld,fld[:1]]),[i,j],order=1)*np.sign(c[2])
def spread(comp,c):
    e,n=frame(c); r=np.arccos((P@c).clip(-1,1)); k=6371/np.sinc(r/np.pi).clip(.1); near=r*6371<1500; out=np.zeros((NL,NP),'f4')
    out[near]=map_coordinates(comp,[((P@e)*k)[near]/150+10,((P@n)*k)[near]/150+10],order=1)*np.sign(c[2])*((1500-r[near]*6371)/500).clip(0,1); return out
def push(comp,paths,I,move):
    cs=[[p[0] for p in ps] for ps in paths]; cache={}
    def h(q,s):
        if move or not cache: cache['f']=np.array([sum((spread(comp,c) for c in b),np.zeros((NL,NP),'f4')) for b in cs])
        q=q+cache['f']*H/21600
        if move:
            u,v,_=wind(q,I)
            for b in range(len(cs)):
                for i,c in enumerate(cs[b]):
                    w=(P@c>np.cos(700/6371))*ar; U=(w*u[b]).sum()/w.sum(); V=(w*v[b]).sum()/w.sum(); e=np.array([-c[1],c[0],0]); e/=np.linalg.norm(e); c=c+H/a*(U*e+V*np.cross(c,e)); cs[b][i]=c/np.linalg.norm(c)
        return q
    return h
Tr=[load(y,8) for y in (2009,2010,2011)]; Te=load(2012,4)
def prep(d,g,I0): 
    U,V,tr=d; S=U.shape[0]; z=vort(U.reshape(-1,NL,NP),V.reshape(-1,NL,NP)); return toq(z,g,I0).reshape(S,5,NL,NP).astype('f4'),tr
I0=solver(0.); belt=ar*((np.abs(lat)>=25)&(np.abs(lat)<=75))
def werr(q,qt,I): u,v,_=wind(q,I); s,t,_=wind(qt,I); return (u-s)**2+(v-t)**2
best=None
for Ld in (np.inf,2500e3,1500e3):
    g=0. if np.isinf(Ld) else 1/Ld**2; I=solver(g); e=e0=0
    for d in Tr:
        Q,_=prep(d,g,I0); q=run(Q[:,0],I); e+=(belt*werr(q[4],Q[:,4],I)).sum(); e0+=(belt*werr(Q[:,0],Q[:,4],I)).sum()
    print(f'radius {Ld/1e3:.0f} km, 2009-2011: error against "nothing changes" {np.sqrt(e/e0):.3f}',flush=True)
    if best is None or e/e0<best[0]: best=(e/e0,g,I)
_,g,I=best
C=[]
for d in Tr:
    Q,tr=prep(d,g,I0); q=run(Q[:,0],I,n=12); C+=[sample(Q[b,1]-q[1][b],p[1]) for b,ps in enumerate(tr) for p in ps if len(p)>1]
comp=np.mean(C,0); print(f'mean 6 h error around {len(C)} eyes: centre {comp[10,10]*1e5:.2f}, strongest {np.abs(comp).max()*1e5:.2f} (1e-5/s)')
Q,tr=prep(Te,g,I0); S=len(Q); dist=np.array([np.arccos(np.max([P@p[-1] for p in ps],0).clip(-1,1))*6371 for ps in tr])
Z={'eye':dist<700,'near':(dist>=700)&(dist<1500),'far':(dist>=1500)&(dist<3000)}; rng=np.random.default_rng(5)
sc=lambda q:{k:(ar*z*werr(q,Q[:,4],I)).sum((1,2)) for k,z in Z.items()}; den={k:(ar*z).sum((1,2)) for k,z in Z.items()}
ctrl=run(Q[:,0],I); E={'plain model':sc(ctrl[4]),'nothing changes':sc(Q[:,0])}
bl=np.sqrt((belt*werr(ctrl[4],Q[:,4],I)).sum()/(belt*werr(Q[:,0],Q[:,4],I)).sum()); print(f'\nJanuary 2012, {S} starts, {sum(map(len,tr))} eyes. Y0 error against "nothing changes", 25-75 degrees: {bl:.3f}')
# remove eyes: replace by the mean of the rim
q=Q[:,0].copy()
for b,ps in enumerate(tr):
    for p in ps:
        r=np.arccos((P@p[0]).clip(-1,1))*6371; rim=(r>700)&(r<900); w=taper(p[0]); q[b]+=(w*((Q[b,0]*rim*ar).sum()/(rim*ar).sum()-Q[b,0])).astype('f4')
rm=run(q,I); d0=np.array([np.arccos(np.max([P@p[0] for p in ps],0).clip(-1,1))*6371 for ps in tr])
for h,k,dd in (('start',0,d0),('24 h',4,dist)):
    e=werr(rm[k],ctrl[k],I)*ar; T=e.sum(); print(f'Y1 effect of removing the eyes, {h}: share of energy below 700 km {100*e[dd<700].sum()/T:.0f} %, 700-1500 {100*e[(dd>=700)&(dd<1500)].sum()/T:.0f} %, beyond {100*e[dd>=1500].sum()/T:.0f} %; total {np.sqrt(T/(e.shape[0]*ar.sum())):.2f} m/s')
def elsewhere(ps):
    out=[]
    for p in ps:
        for _ in range(200):
            x=rng.uniform(0,2*np.pi); R=np.array([[np.cos(x),-np.sin(x),0],[np.sin(x),np.cos(x),0],[0,0,1]]); q=[R@c for c in p]
            if all(o[0]@q[0]<np.cos(1500/6371) for o in ps): out.append(q); break
    return out
oth=[elsewhere(ps) for ps in tr]; print('patches elsewhere:',sum(map(len,oth)))
E['Y2 hold eyes']=sc(run(Q[:,0],I,hold(Q,tr))[4]); E['Y2c hold elsewhere']=sc(run(Q[:,0],I,hold(Q,oth))[4])
E['Y3 push, moving']=sc(run(Q[:,0],I,push(comp,tr,I,True))[4]); E['Y3c push, fixed']=sc(run(Q[:,0],I,push(comp,tr,I,False))[4])
bs=[np.concatenate([np.arange(5)+s for s in rng.integers(0,S-4,S//5+1)])[:S] for _ in range(1000)]
print('wind error m/s and change against the plain model, with the 95 % range from resampled 5-day blocks'); base=E['plain model']
for n,s in E.items():
    r=[]
    for k in Z:
        ch=lambda ix:100*(np.sqrt(s[k][ix].sum()/base[k][ix].sum())-1); x=[ch(i) for i in bs]; r.append(f'{k} {np.sqrt(s[k].sum()/den[k].sum()):.2f} ({ch(np.arange(S)):+.1f} %, {np.quantile(x,.025):+.1f} to {np.quantile(x,.975):+.1f})')
    print(f'  {n:20s}',' | '.join(r))
