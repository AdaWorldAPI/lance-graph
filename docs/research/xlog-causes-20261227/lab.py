import sys,os,numpy as np
from concurrent.futures import ThreadPoolExecutor
from scipy.ndimage import map_coordinates
import storms_data as sd
D=sys.argv[1]; R0=6371.; P,ar,lat=sd.P,sd.ar,sd.lat; EE,NN=sd.EE,sd.NN
g=np.arange(-1500,1501,250.); gx,gy=(v[np.hypot(*np.meshgrid(g,g,indexing='ij'))<=1500] for v in np.meshgrid(g,g,indexing='ij'))
def tang(c): e=np.array([-c[1],c[0],0]); e/=np.linalg.norm(e); return e,np.cross(c,e)*np.sign(c[2])
def pts(c,x,y): e,n=tang(c); r=np.hypot(x,y)/R0; s=np.sinc(r/np.pi); return np.cos(r)[:,None]*c+s[:,None]*(x[:,None]*e+y[:,None]*n)/R0
def ij(p): return np.rad2deg(np.arctan2(p[:,1],p[:,0]))%360/1.5,(np.rad2deg(np.arcsin(p[:,2].clip(-1,1)))+90)/1.5
def smp(f,p): i,j=ij(p); return map_coordinates(np.concatenate([f,f[:1]]),[i,j],order=1)
def off(c,q): e,n=tang(c); w=np.arccos((c@q).clip(-1,1)); t=q-(c@q)*c; t/=max(np.linalg.norm(t),1e-12); return R0*w*(t@e),R0*w*(t@n)
rr=np.arange(100,1301,100.)
def cases(y):
    d=sd.month(y,D); lsm=sd.mask(D); out=[]; prev=None
    for t in range(0,120):
        L=sd.lows(d['p'][t]); dx=1.5*111.2*np.maximum(np.cos(np.deg2rad(lat)),.1); T8=d['t850'][t]; grad=np.hypot((np.roll(T8,-1,0)-np.roll(T8,1,0))/2/dx,np.gradient(T8,1.5*111.2,axis=1))*100
        if t:
            u,v=d['u10'][t],d['v10'][t]; us,vs=(d['u850'][t]+d['u300'][t])/2,(d['v850'][t]+d['v300'][t])/2; jet=np.hypot(d['u300'][t],d['v300'][t])
            for c in L:
                if not len(prev): continue
                w=prev@c; b=w.argmax()
                if w[b]<np.cos(700/R0): continue
                s=np.sign(c[2]); m=P@c>np.cos(1000/R0); W=ar*m; W=W/W.sum(); mx,my=off(c,prev[b]); a=np.linspace(0,2*np.pi,24,endpoint=False)
                RR,AA=np.meshgrid(rr,a,indexing='ij'); q=pts(c,(RR*np.cos(AA)).ravel(),(RR*np.sin(AA)).ravel()); U,V=smp(u,q).reshape(RR.shape),s*smp(v,q).reshape(RR.shape); land=smp(lsm,q).reshape(RR.shape)
                tan=-U*np.sin(AA)+V*np.cos(AA); inn=-(U*np.cos(AA)+V*np.sin(AA)); prof=tan.mean(1); k=prof.argmax()
                out.append(dict(y=y,t=t,c=c,back=(-mx,-my),steer=((W*us).sum(),s*(W*vs).sum()),R=rr[k],S=max(prof[k],1.),mod=[(W*grad).sum(),(W*d['q850'][t]).sum()*1e3,abs(np.rad2deg(np.arcsin(c[2]))),smp(d['p'][t]/100,c[None])[0],np.hypot(mx,my),rr[k],(W*jet).sum()],tan=tan,inn=inn,land=land))
        prev=L
    return d,out
YR=(2009,2010,2011,2012)+((2013,) if '2013' in sys.argv[2:] else ()); data={y:cases(y) for y in YR}; tr=[c for y in YR[:-1] for c in data[y][1]]; te=data[YR[-1]][1]
print(f'{len(tr)} past lows, {len(te)} read; radius of strongest 10 m swirl: median {np.median([c["R"] for c in tr]):.0f} km')
Xm=lambda cs:np.array([[1,*c['back'],*c['steer']] for c in cs]); 
def truth_shift(c):
    L=sd.lows(data[c['y']][0]['p'][c['t']+4]); x=L@c['c'] if len(L) else np.array([-1.]); q=L[x.argmax()] if x.max()>np.cos(2500/R0) else None; return q
# centre: learned on followed lows (6-hourly nearest), applied to all
def follow(c):
    q=c['c']
    for k in range(1,5):
        L=data[c['y']][2][c['t']+k]; w=L@q if len(L) else np.array([-1.])
        if w.max()<np.cos(900/R0): return None
        q=L[w.argmax()]
    return off(c['c'],q)
for y in YR: data[y]=(*data[y],[sd.lows(data[y][0]['p'][t]) for t in range(124)])
sh=[follow(c) for c in tr]; ok=[s is not None for s in sh]; K=np.linalg.lstsq(Xm(tr)[ok],np.array([s for s in sh if s]),rcond=None)[0]
st=[follow(c) for c in te]; ot=np.array([s is not None for s in st]); pr=Xm(te)@K; er=np.hypot(*(pr[ot]-np.array([s for s in st if s])).T); print(f'predicted centre, {YR[-1]}: median miss {np.median(er):.0f} km, staying put {np.median(np.hypot(*np.array([s for s in st if s]).T)):.0f} km ({ot.sum()} followed lows)')
# K1
A=lambda k,m:np.rad2deg(np.arctan2(sum((c['inn'][k]*m(c['land'][k])).sum() for c in tr+te),sum((c['tan'][k]*m(c['land'][k])).sum() for c in tr+te)))
print('K1 inflow angle in degrees by distance in km, sea | land'); print('  ',' '.join(f'{int(r)}: {A(k,lambda l:l<.1):.0f}|{A(k,lambda l:l>.9):.0f}' for k,r in enumerate(rr)))
def angR(m):
    o=[]
    for lo in (1,2,3): 
        n=[[],[]]
        for c in tr+te:
            for k,r in enumerate(rr):
                if lo<=r/c['R']<lo+1: w=m(c['land'][k]); n[0].append((c['inn'][k]*w).sum()); n[1].append((c['tan'][k]*w).sum())
        o.append(np.rad2deg(np.arctan2(sum(n[0]),sum(n[1]))))
    return o
print('   by radii 1-2, 2-3, 3-4: sea',np.round(angR(lambda l:l<.1),1),'land',np.round(angR(lambda l:l>.9),1))
def build(cs):
    X=[]
    for c,(sx,sy) in zip(cs,Xm(cs)@K):
        d=data[c['y']][0]; s=np.sign(c['c'][2]); n1=pts(c['c'],np.array([sx]),np.array([sy]))[0]; tgt=pts(n1,gx,gy); src=pts(c['c'],gx,gy); t=c['t']; f=lambda k,p:(smp(d['u10'][k],p),s*smp(d['v10'][k],p))
        X.append(np.stack([*f(t+4,tgt),*f(t,tgt),*f(t,src)]))
    return np.array(X)     # low x 6 x points
DT,DE=build(tr),build(te); spd=lambda cs:Xm(cs)@K
Rm=np.mean([c['R'] for c in tr])
def feats(cs,vortex=True,tail=0,trueR=True):
    M=spd(cs); R=np.array([c['R'] if trueR else Rm for c in cs])[:,None]; S=np.array([c['S'] for c in cs])[:,None]; r=np.hypot(gx,gy)[None]; ex,ey=gx/np.maximum(r,1),gy/np.maximum(r,1); out=[]
    if vortex:
        l=np.log2(np.maximum(r,60)/R); 
        for n in np.arange(-1,4): h=S*(1-np.abs(l.clip(-1,3)-n)).clip(0)*(r>0); out+=[np.stack([-ey*h,ex*h],1),np.stack([-ex*h,-ey*h],1)]
    if tail:
        n=np.hypot(*M.T).clip(1); ax,ay=(M/n[:,None]).T[:, :,None]; al=(gx*ax+gy*ay)*(-tail); cr=-gx*ay+gy*ax
        for p in (1,2,3):
            for q in (-1,0,1): h=S*(1-np.abs(al/R-p)).clip(0)*(1-np.abs(cr/R-q)).clip(0); out+=[np.stack([ax*h,ay*h],1),np.stack([-ay*h,ax*h],1)]
    return np.stack(out,1)     # low x feature x 2 x points
def ridge(F,y,lam):
    X=F.transpose(0,2,3,1).reshape(-1,F.shape[1]).astype('f4'); G=(X.T@X).astype('f8'); b=X.T@y.reshape(-1).astype('f4'); s=np.diag(G).mean(); return np.linalg.solve(G+lam*s*np.eye(len(G)),b)
md=np.array([c['mod'] for c in tr]); mu,sd_=md.mean(0),md.std(0); mz=lambda cs:np.clip((np.array([c['mod'] for c in cs])-mu)/sd_,-3,3)
def mix(F,z): return np.concatenate([F]+[F*z[:,j,None,None,None] for j in range(z.shape[1])],1)
yT,yE=DT[:,:2],DE[:,:2]; carT,carE=DT[:,4:6][:,None],DE[:,4:6][:,None]; one=np.ones((1,)); lam=1e-3
def fit(FT,FE): w=ridge(FT,yT,lam); return np.einsum('lfcp,f->lcp',FE,w)
rng=np.random.default_rng(11); hf=lambda cs,*a:feats(cs,*a); cat=lambda *a:np.concatenate(a,1); zT,zE=mz(tr),mz(te); sT,sE=zT[rng.permutation(len(tr))],zE[rng.permutation(len(te))]
V,VE=hf(tr),hf(te); T,TE=hf(tr,False,1),hf(te,False,1); F_,FE_=hf(tr,False,-1),hf(te,False,-1); Vb,VbE=hf(tr,True,0,False),hf(te,True,0,False)
pred={'N nothing changes':DE[:,2:4],'A carried':fit(carT,carE),'B + lab vortex':fit(cat(carT,V),cat(carE,VE)),"B' average radius":fit(cat(carT,Vb),cat(carE,VbE)),'C + tail behind':fit(cat(carT,V,T),cat(carE,VE,TE)),"C' tail in front":fit(cat(carT,V,F_),cat(carE,VE,FE_))}
pred['D + real weather']=fit(mix(cat(carT,V,T),zT),mix(cat(carE,VE,TE),zE)); pred["D' weather shuffled"]=fit(mix(cat(carT,V,T),sT),mix(cat(carE,VE,TE),sE))
wA=ridge(carT,yT,lam); pred['G mean error map']=pred['A carried']+(yT-np.einsum('lfcp,f->lcp',carT,wA)).mean(0)
pred['H plain: A + weather, no lab']=fit(mix(carT,zT),mix(carE,zE)); 
steps=[('A carried','N nothing changes'),('B + lab vortex','A carried'),('B + lab vortex',"B' average radius"),('C + tail behind','B + lab vortex'),('C + tail behind',"C' tail in front"),('D + real weather','C + tail behind'),("D' weather shuffled",'C + tail behind'),('G mean error map','A carried'),('D + real weather','G mean error map'),('H plain: A + weather, no lab','A carried'),('D + real weather','H plain: A + weather, no lab')]
if YR[-1]==2013:
    lsm=sd.mask(D)
    def surf(cs,car,turn):
        L=np.roll(lsm,turn,0); a=[]
        for c,(sx,sy) in zip(cs,Xm(cs)@K): n1=pts(c['c'],np.array([sx]),np.array([sy]))[0]; a.append((smp(L,pts(n1,gx,gy)),smp(L,pts(c['c'],gx,gy))))
        lt,ls=np.array(a).transpose(1,0,2)[:,:,None,None]; rot=np.stack([-car[:,:,1],car[:,:,0]],2); return cat(*[x*w for x in (car,rot) for w in (1,lt,ls,lt*ls)])
    ST,SE,XT,XE=surf(tr,carT,0),surf(te,carE,0),surf(tr,carT,60),surf(te,carE,60); pred['S surface']=fit(ST,SE); pred["S' map turned"]=fit(XT,XE)
    wS=ridge(ST,yT,lam); pred['S+G']=pred['S surface']+(yT-np.einsum('lfcp,f->lcp',ST,wS)).mean(0)
    pred['S+C']=fit(cat(ST,V,T),cat(SE,VE,TE)); pred["S+C'"]=fit(cat(ST,V,F_),cat(SE,VE,FE_)); pred['S+D']=fit(cat(ST,mix(cat(carT,V,T),zT)),cat(SE,mix(cat(carE,VE,TE),zE)))
    steps+=[('S surface','A carried'),("S' map turned",'A carried'),('S+G','S surface'),('S+C',"S+C'"),('S+D','S+C'),('S+D','S+G'),('S+D','A carried')]
r=np.hypot(gx,gy); Z={'eye <700':r<700,'near 700-1500':r>=700,'all':r>=0}; blk=np.array([c['t']//20 for c in te]); B=np.unique(blk); bs=[rng.choice(B,len(B)) for _ in range(1000)]
se={n:{k:((p-yE)**2).sum(1)[:,z].sum(1) for k,z in Z.items()} for n,p in pred.items()}; agg={n:{k:np.bincount(blk,v) for k,v in s.items()} for n,s in se.items()}
print('error of the 10 m wind after 24 h in m/s,',YR[-1]); 
for n in pred: print(f'  {n:30s}',' | '.join(f'{k} {np.sqrt(agg[n][k].sum()/len(te)/z.sum()):.3f}' for k,z in Z.items()))
print('steps, all points: change in % and 95 % range over resampled 5-day blocks')
for a,b in steps:
    ch=lambda i:100*(np.sqrt(agg[a]['all'][i].sum()/agg[b]['all'][i].sum())-1); x=[ch(i) for i in bs]; print(f'  {a} against {b}: {ch(B):+.2f} ({np.quantile(x,.025):+.2f} to {np.quantile(x,.975):+.2f})')
