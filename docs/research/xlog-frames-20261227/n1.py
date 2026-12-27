"""N1: exact ring readouts about real lows from whole blocks plus single cells, against the direct reading."""
import urllib.request,json,os,sys,numpy as np,numcodecs
from concurrent.futures import ThreadPoolExecutor
B='https://storage.googleapis.com/weatherbench2/datasets/era5/1959-2023_01_10-6h-240x121_equiangular_with_poles_conservative.zarr'
CA=sys.argv[1] if len(sys.argv)>1 else 'era5_201201.npz'
if not os.path.exists(CA):
    M=json.loads(urllib.request.urlopen(B+'/.zmetadata',timeout=60).read())['metadata']
    def get(v,k):
        z=M[v+'/.zarray']; return np.frombuffer(numcodecs.get_codec(z['compressor']).decode(urllib.request.urlopen(f'{B}/{v}/{k}',timeout=90).read()),z['dtype']).reshape(z['chunks'])
    t0=int((np.datetime64('2012-01-01T00')-np.datetime64('1959-01-01T00'))/np.timedelta64(6,'h')); ch=sorted({t//8 for t in range(t0,t0+124)}); lev=get('level','0').tolist().index(850); lat=get('latitude','0')
    with ThreadPoolExecutor(8) as ex:
        u,v=(np.concatenate(list(ex.map(lambda c:get(n+'_component_of_wind',f'{c}.0.0.0')[:,lev],ch))) for n in('u','v')); p=np.concatenate(list(ex.map(lambda c:get('mean_sea_level_pressure',f'{c}.0.0'),ch)))
    o=t0-8*ch[0]; np.savez(CA,u=u[o:o+124],v=v[o:o+124],p=p[o:o+124],lat=lat)
Z=np.load(CA); lat=Z['lat'].astype('f8'); R=6371.
def grid(nlon,lat):
    la=np.deg2rad(lat)[None]; lo=(np.arange(nlon)*2*np.pi/nlon)[:,None]; X=np.stack(np.broadcast_arrays(np.cos(la)*np.cos(lo),np.cos(la)*np.sin(lo),np.sin(la)),-1); return X,np.broadcast_to(np.cos(la),X.shape[:2]).clip(0)
X,ar=grid(240,lat); lo=(np.arange(240)*np.pi/120)[:,None]; la=np.deg2rad(lat)[None]
E=np.stack(np.broadcast_arrays(-np.sin(lo),np.cos(lo),0*la),-1); No=np.cross(X,E); No/=np.linalg.norm(No,axis=-1,keepdims=True)
RINGS=((0,600),(0,1300),(375,625),(625,875)); LV=(2,4,8,16)
def cover(mask,K,unit):
    """Cheapest cover by whole blocks and cells: values read, and which blocks are used."""
    cost=mask*float(unit); full=mask.copy(); use=[]
    n0,n1=mask.shape; m1=n1//16*16; cost=cost[:,:m1]; full=full[:,:m1]; rest=mask[:,m1:].sum()*unit
    for _ in LV:
        s=lambda a:a.reshape(a.shape[0]//2,2,a.shape[1]//2,2); c=s(cost).sum((1,3)); f=s(full).all((1,3)); w=f&(K<c); use.append(w); cost=np.where(w,float(K),c); full=f
    return cost.sum()+rest,use
def lows(p):
    q=(p-1e5)/100; out=[]
    for i,j in zip(*np.where(q<q.mean()+20)):
        if not 30<=abs(lat[j])<=70: continue
        n=[(q[(i+a)%240,j+b]) for a in(-1,0,1) for b in(-1,0,1) if (a or b)]
        if q[i,j]<min(n) and q[i,j]<=q[(X@X[i,j])>np.cos(700/R)].min(): out.append((i,j))
    return out
def sums(F):   # block sums on every level, F: lon x lat x numbers
    F=F[:,:F.shape[1]//16*16]; out=[]
    for _ in LV: F=F.reshape(F.shape[0]//2,2,F.shape[1]//2,2,-1).sum((1,3)); out.append(F)
    return out
i6=np.triu_indices(3); mono=[(a,b,c) for m in range(4) for a in range(m,-1,-1) for b in range(m-a,-1,-1) for c in [m-a-b]]; from math import factorial as f
def modes(c,S):
    a=np.array([0,0,1.]); e=np.cross(a,c); e/=np.linalg.norm(e); z=e+1j*np.cross(c,e); r=np.zeros(4,complex)
    for k,(x,y,w) in enumerate(mono): m=x+y+w; r[m]+=f(m)/(f(x)*f(y)*f(w))*z[0]**x*z[1]**y*z[2]**w*S[k]
    return r
NAMES={'first wind moments':(2,6),'first and second':(2,22),'pressure modes 0..3':(1,16)}
err={n:[0,0] for n in NAMES}; over={n:[0,0,0,0] for n in NAMES}; vals={(n,r):[0,0,0,0] for n in NAMES for r in RINGS}; nl=0
for t in range(0,124,4):
    V=Z['u'][t].astype('f8')[...,None]*E+Z['v'][t].astype('f8')[...,None]*No; W=np.cross(X,V); q=(Z['p'][t].astype('f8')-1e5)/100
    a=ar[...,None]; sy=lambda A,B:(A[...,:,None]*B[...,None,:]+B[...,:,None]*A[...,None,:])[...,i6[0],i6[1]]/2
    C={'first wind moments':np.concatenate([a*V,a*W],-1)}; C['first and second']=np.concatenate([C['first wind moments'],a*sy(V,V),a*sy(W,W),a*sy(V,W)],-1)
    C['pressure modes 0..3']=np.stack([ar*q*X[...,0]**x*X[...,1]**y*X[...,2]**w for x,y,w in mono],-1); S={n:sums(F) for n,F in C.items()}
    for i,j in lows(Z['p'][t]):
        nl+=1; c=X[i,j]; dist=np.arccos(np.clip(X@c,-1,1))*R; ea=np.cross([0,0,1.],c); ea/=np.linalg.norm(ea); eb=np.cross(c,ea)
        for r in RINGS:
            mk=(dist>=r[0])&(dist<r[1]); X_,V_,a_,q_=X[mk],V[mk],ar[mk],q[mk]; inn=-(V_@c); sw=np.cross(X_,V_)@c; ze=X_@ea+1j*(X_@eb)
            for n,(unit,K) in NAMES.items():
                cost,use=cover(mk,K,unit); left=mk.copy(); T=0; nb=0
                for l in range(len(LV)-1,-1,-1):
                    b=LV[l]; u=use[l].copy()
                    m1=121//16*16; free=left[:,:m1].reshape(240//b,b,m1//b,b).all((1,3)); u&=free; nb+=u.sum(); T=T+S[n][l][u].sum(0); left[:,:m1]&=~np.repeat(np.repeat(u,b,0),b,1)
                T=T+C[n][left].sum(0); assert nb*K+left.sum()*unit==cost
                vals[n,r][0]+=mk.sum()*unit; vals[n,r][1]+=cost; vals[n,r][2]+=mk.sum(); vals[n,r][3]+=1
                if n[0]=='p': got=modes(c,T); ref=np.array([(a_*q_*ze**m).sum() for m in range(4)]); mag=np.array([(a_*abs(q_)*abs(ze)**m).sum() for m in range(4)])
                else:
                    got=[-(T[:3]@c),T[3:6]@c]; ref=[(a_*inn).sum(),(a_*sw).sum()]; mag=[(a_*abs(inn)).sum(),(a_*abs(sw)).sum()]
                    if K==22:
                        w=np.where(i6[0]==i6[1],1,2)*c[i6[0]]*c[i6[1]]; got+=[T[6:12]@w,T[12:18]@w,-(T[18:24]@w)]; ref+=[(a_*inn**2).sum(),(a_*sw**2).sum(),(a_*inn*sw).sum()]; mag+=[ref[2],ref[3],(a_*abs(inn*sw)).sum()]
                    got,ref,mag=map(np.array,(got,ref,mag))
                d=np.abs(got-ref); err[n]=[max(err[n][0],(d/np.abs(ref)).max()),max(err[n][1],(d/mag).max())]; o=over[n]; o[0]+=d.size; o[1]+=(d>1e-12*np.abs(ref)).sum(); o[2]+=(d>1e-12*mag).sum(); o[3]=max(o[3],(np.abs(ref)/mag)[d>1e-12*np.abs(ref)].max(initial=0))
print(f'{nl} lows, 31 states of January 2012, 1.5 degrees')
print('largest relative error against the direct reading (FP64)'); [print(f'  {n:22s} of the value itself {e[0]:.1e}, of the summed magnitudes {e[1]:.1e}') for n,e in err.items()]
print('values off by more than 1e-12: of the value itself | of the summed magnitudes; largest |value|/magnitudes among the former'); [print(f'  {n:22s} {o[1]} | {o[2]} of {o[0]}; {o[3]:.2g}') for n,o in over.items()]
print('values read per ring, mean: direct | blocks and cells | saving')
for (n,r),v in vals.items(): print(f'  {n:22s} {r[0]:4d}..{r[1]:<4d} km  {v[2]/v[3]:5.0f} cells  {v[0]/v[3]:6.0f} | {v[1]/v[3]:6.0f} | {100*(1-v[1]/v[0]):3.0f} %')
print('building the sums once per state reads', 240*121*2,'wind and',240*121,'pressure values')
X2,_=grid(1440,np.linspace(-90,90,721)); g=np.random.default_rng(1); acc={}
for i,j in [(int(g.integers(1440)),int(k)) for k in g.choice(np.r_[80:241,480:641],24)]:
    dist=np.arccos(np.clip(X2@X2[i,j],-1,1))*R
    for r in RINGS:
        mk=(dist>=r[0])&(dist<r[1])
        for n,(unit,K) in NAMES.items(): c,_=cover(mk,K,unit); q=acc.setdefault((n,r),[0,0]); q[0]+=mk.sum()*unit; q[1]+=c
print('the same counts on 0.25 degrees (geometry only, 24 centres between 30 and 70 degrees)')
for (n,r),v in acc.items(): print(f'  {n:22s} {r[0]:4d}..{r[1]:<4d} km  {v[0]/24:7.0f} | {v[1]/24:7.0f} | {100*(1-v[1]/v[0]):3.0f} %')
