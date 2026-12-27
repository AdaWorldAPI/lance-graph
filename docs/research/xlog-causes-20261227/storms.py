import sys,os,json,urllib.request,numpy as np,numcodecs
from concurrent.futures import ThreadPoolExecutor
from toy import readers
B='https://storage.googleapis.com/weatherbench2/datasets/era5/1959-2023_01_10-6h-240x121_equiangular_with_poles_conservative.zarr'; D=sys.argv[1]; R=6371.
M=json.loads(urllib.request.urlopen(B+'/.zmetadata',timeout=60).read())['metadata']
def get(v,k):
    z=M[v+'/.zarray']; return np.frombuffer(numcodecs.get_codec(z['compressor']).decode(urllib.request.urlopen(f'{B}/{v}/{k}',timeout=90).read()),z['dtype']).reshape(z['chunks'])
lev=get('level','0').tolist(); lat=get('latitude','0').astype('f8')
def month(y):
    p=f'{D}/causes_{y}.npz'
    if not os.path.exists(p):
        t0=int((np.datetime64(f'{y}-01-01T00')-np.datetime64('1959-01-01T00'))/np.timedelta64(6,'h')); ch=range(t0//8,(t0+123)//8+1); o=t0-8*ch[0]; out={}
        W={'u':('u_component_of_wind',(850,300)),'v':('v_component_of_wind',(850,300)),'t':('temperature',(850,)),'q':('specific_humidity',(850,)),'z':('geopotential',(500,))}
        with ThreadPoolExecutor(8) as ex:
            for a,(n,L) in W.items():
                C=list(ex.map(lambda c:get(n,f'{c}.0.0.0')[:,[lev.index(l) for l in L]],ch)); 
                for i,l in enumerate(L): out[f'{a}{l}']=np.concatenate([c[:,i] for c in C])[o:o+124]
            out['p']=np.concatenate(list(ex.map(lambda c:get('mean_sea_level_pressure',f'{c}.0.0'),ch)))[o:o+124]
        np.savez(p,**out)
    return {k:v.astype('f8') for k,v in np.load(p).items()}
la=np.deg2rad(lat)[None]; lo=(np.arange(240)*np.pi/120)[:,None]; X=np.stack(np.broadcast_arrays(np.cos(la)*np.cos(lo),np.cos(la)*np.sin(lo),np.sin(la)),-1); ar=np.broadcast_to(np.cos(la),(240,121)).clip(0)
E=np.stack(np.broadcast_arrays(-np.sin(lo),np.cos(lo),0*la),-1); No=np.cross(X,E)
def lows(p):
    q=p/100
    for i in range(240):
        for j in np.where((np.abs(lat)>=30)&(np.abs(lat)<=70))[0]:
            if q[i,j]<1005 and q[i,j]<min(q[i-1,j],q[(i+1)%240,j],q[i,j-1],q[i,j+1]) and q[i,j]<=q[X@X[i,j]>np.cos(700/R)].min(): yield i,j
NAMES=['jet','trough','contrast','moisture','inflow','swirl','pressure','latitude','COPY of moisture','RANDOM','moisture, OTHER YEAR']
def rows(y,other,rng):
    d,e=month(y),month(other); F=[];T=[];day=[]
    for t in range(0,120):
        dx=1.5*111.2*np.maximum(np.cos(np.deg2rad(lat)),.1); T8=d['t850'][t]; grad=np.hypot((np.roll(T8,-1,0)-np.roll(T8,1,0))/2/dx,np.gradient(T8,1.5*111.2,axis=1))*100
        for i,j in lows(d['p'][t]):
            c=X@X[i,j]; r=np.arccos(c.clip(-1,1))*R; m=(r<1000); w=ar*m; w=w/w.sum(); near=r<1500*1.0
            V=d['u850'][t][...,None]*E+d['v850'][t][...,None]*No; inn=-(V@X[i,j]); sw=np.cross(X,V)@X[i,j]*np.sign(lat[j])
            shift=lambda s:d['z500'][t][(i+s)%240,j]/9.81; g=np.sin(np.deg2rad(abs(lat[j])))
            z=[np.hypot(d['u300'][t],d['v300'][t])[near].max(),shift(int(round(1000/dx[j])))-shift(-int(round(1000/dx[j]))),(w*grad).sum(),(w*d['q850'][t]).sum()*1e3,(w*inn).sum(),(w*sw).sum(),d['p'][t][i,j]/100,abs(lat[j])]
            F.append(z+[z[3],rng.normal(),(w*e['q850'][t]).sum()*1e3]); T.append((d['p'][t][i,j]-d['p'][t+4][near].min())/100*np.sin(np.pi/3)/g); day.append(t//20)
    F=np.array(F); F[:,8]+=.3*F[:,3].std()*rng.normal(size=len(F)); return F,np.array(T),np.array(day)+100*y
rng=np.random.default_rng(3); tr=[rows(y,y+1 if y<2011 else 2009,rng) for y in (2009,2010,2011)]; A,TA,dA=(np.concatenate(v) for v in zip(*tr)); BF,TB,dB=rows(2012,2010,rng)
cut=np.quantile(TA,2/3); y=TA>cut; yb=TB>cut
print(f'{len(A)} past lows, {len(BF)} read; fall over 24 h in the upper third: {cut:.1f} hPa or more')
def answer(A,y,B,drop=()):
    keep=[j for j in range(A.shape[1]) if j not in drop]; q=np.quantile(A,[1/3,2/3],axis=0); a=(A>q[0]).astype(int)+(A>q[1]); b=(B>q[0]).astype(int)+(B>q[1]); v=np.where(y,(~y).sum()/y.sum(),-1.)
    return sum(np.bincount(a[:,j],v,3)[b[:,j]] for j in keep)/len(y)
full=answer(A,y,BF); acc=lambda m:((m>0)[yb].mean()+(~(m>0))[~yb].mean())/2
print(f'balanced hit rate in 2012: {100*acc(full):.0f} % (chance 50)')
S=readers(A,y,BF); u=np.unique(dA); ub=np.unique(dB); top={k:[] for k in S}
for _ in range(200):
    s=np.concatenate([np.where(dA==d)[0] for d in rng.choice(u,len(u))]); r=readers(A[s],y[s],BF)
    for k in S: top[k].append(np.argsort(-r[k])[:1][0])
print(f'{"candidate":24s} flip | count | matched | hit rate without it'); 
for j,n in enumerate(NAMES): print(f'{n:24s} {100*S["flip"][j]:4.1f} % | {S["count"][j]:.3f} | {S["matched"][j]:.3f} | {100*acc(answer(A,y,BF,(j,))):.0f} %')
for k in S: t=int(np.argmax(S[k])); print(f'top by {k}: {NAMES[t]}, stays top in {100*np.mean(np.array(top[k])==t):.0f} % of 200 resamplings of 5-day blocks')
fl=lambda dr:100*np.mean((answer(A,y,BF,dr)>0)!=(full>0)); print(f'answers changed: without moisture {fl((3,)):.1f} %, without its copy {fl((8,)):.1f} %, without both {fl((3,8)):.1f} %')
