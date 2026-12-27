import os,json,urllib.request,numpy as np,numcodecs
from concurrent.futures import ThreadPoolExecutor
B='https://storage.googleapis.com/weatherbench2/datasets/era5/1959-2023_01_10-6h-240x121_equiangular_with_poles_conservative.zarr'
lat=np.linspace(-90,90,121); la=np.deg2rad(lat)[None]; lo=(np.arange(240)*np.pi/120)[:,None]
P=np.stack(np.broadcast_arrays(np.cos(la)*np.cos(lo),np.cos(la)*np.sin(lo),np.sin(la)),-1); ar=np.broadcast_to(np.cos(la),(240,121)).clip(0)
EE=np.stack(np.broadcast_arrays(-np.sin(lo),np.cos(lo),0*la),-1); NN=np.cross(P,EE)
def get(M,v,k):
    z=M[v+'/.zarray']; return np.frombuffer(numcodecs.get_codec(z['compressor']).decode(urllib.request.urlopen(f'{B}/{v}/{k}',timeout=90).read()),z['dtype']).reshape(z['chunks'])
meta=lambda:json.loads(urllib.request.urlopen(B+'/.zmetadata',timeout=60).read())['metadata']
def upper(y,D):
    p=f'{D}/causes_{y}.npz'
    if os.path.exists(p): return
    M=meta(); lev=get(M,'level','0').tolist(); t0=int((np.datetime64(f'{y}-01-01T00')-np.datetime64('1959-01-01T00'))/np.timedelta64(6,'h')); ch=range(t0//8,(t0+123)//8+1); o=t0-8*ch[0]; out={}
    with ThreadPoolExecutor(8) as ex:
        for a,(n,L) in {'u':('u_component_of_wind',(850,300)),'v':('v_component_of_wind',(850,300)),'t':('temperature',(850,)),'q':('specific_humidity',(850,)),'z':('geopotential',(500,))}.items():
            C=list(ex.map(lambda c:get(M,n,f'{c}.0.0.0')[:,[lev.index(l) for l in L]],ch))
            for i,l in enumerate(L): out[f'{a}{l}']=np.concatenate([c[:,i] for c in C])[o:o+124]
        out['p']=np.concatenate(list(ex.map(lambda c:get(M,'mean_sea_level_pressure',f'{c}.0.0'),ch)))[o:o+124]
    np.savez(p,**out)
def month(y,D):
    upper(y,D); d={k:v.astype('f8') for k,v in np.load(f'{D}/causes_{y}.npz').items()}; p=f'{D}/wind10_{y}.npz'
    if not os.path.exists(p):
        M=meta(); l=get(M,'latitude','0'); assert np.allclose(l,lat); t0=int((np.datetime64(f'{y}-01-01T00')-np.datetime64('1959-01-01T00'))/np.timedelta64(6,'h')); ch=range(t0//8,(t0+123)//8+1); o=t0-8*ch[0]
        with ThreadPoolExecutor(8) as ex: np.savez(p,**{k:np.concatenate(list(ex.map(lambda c:get(M,n,f'{c}.0.0'),ch)))[o:o+124] for k,n in (('u10','10m_u_component_of_wind'),('v10','10m_v_component_of_wind'))})
    d.update({k:v.astype('f8') for k,v in np.load(p).items()}); return d
def mask(D):
    p=f'{D}/lsm.npy'
    if not os.path.exists(p): np.save(p,get(meta(),'land_sea_mask','0.0'))
    return np.load(p).astype('f8')
def lows(p):
    q=p/100; o=[]
    for i in range(240):
        for j in np.where((np.abs(lat)>=30)&(np.abs(lat)<=70))[0]:
            if q[i,j]<1005 and q[i,j]<min(q[i-1,j],q[(i+1)%240,j],q[i,j-1],q[i,j+1]) and q[i,j]<=q[P@P[i,j]>np.cos(700/6371)].min(): o.append(P[i,j])
    return np.array(o).reshape(-1,3)
