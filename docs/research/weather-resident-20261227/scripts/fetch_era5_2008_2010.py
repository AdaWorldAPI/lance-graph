
import urllib.request,json,time,numpy as np,numcodecs,sys
from concurrent.futures import ThreadPoolExecutor
B='https://storage.googleapis.com/weatherbench2/datasets/era5/1959-2023_01_10-6h-240x121_equiangular_with_poles_conservative.zarr'; W='/home/claude/data/upper2'
M=json.loads(urllib.request.urlopen(B+'/.zmetadata',timeout=60).read())['metadata']
def get(v,k):
    z=M[v+'/.zarray']
    for a in range(8):
        try: return np.frombuffer(numcodecs.get_codec(z['compressor']).decode(urllib.request.urlopen(f'{B}/{v}/{k}',timeout=90).read()),z['dtype']).reshape(z['chunks'])
        except Exception as e: err=e; time.sleep(1+2*a)
    raise err
L=[50,100,150,200,250,300,400,500,600,700,850,925,1000]
V={'geopotential':((300,500,850),1.),'u_component_of_wind':((300,500,850),100.),'v_component_of_wind':((300,500,850),100.),'temperature':((500,850),100.),'vertical_velocity':((500,700),3000.),'specific_humidity':((700,850),1e6)}
SF={'mean_sea_level_pressure':1.,'10m_u_component_of_wind':100.,'10m_v_component_of_wind':100.,'total_column_water_vapour':100.,'total_precipitation_6hr':1e5}
names=[(v,l,s) for v,(ls,s) in V.items() for l in ls]+[(v,None,s) for v,s in SF.items()]
json.dump(names,open(W+'/names.json','w'))
h0=np.datetime64('1959-01-01T00'); t=h0+np.arange(93544)*np.timedelta64(6,'h'); mo=t.astype('datetime64[M]').astype(int); wy=1970+(mo+2)//12; m=mo%12+1
ch=[c for c in range(93544//8) if 2008<=wy[8*c]<=2010 and m[8*c] in(11,12,1,2)]
np.save(W+'/t.npy',t[(np.array(ch)[:,None]*8+np.arange(8)).ravel()])
np.save(W+'/orog.npy',get('geopotential_at_surface','0.0')/9.80665); np.save(W+'/lsm.npy',get('land_sea_mask','0.0')); np.save(W+'/lat.npy',get('latitude','0'))
A=np.lib.format.open_memmap(W+'/a.npy','w+','f4',(len(names),len(ch)*8,240,121))
def job(a):
    i,v=a
    if v in V:
        x=get(v,f'{ch[i]}.0.0.0')
        for l in V[v][0]: A[names_i[(v,l)],8*i:8*i+8]=x[:,L.index(l)]
    else: A[names_i[(v,None)],8*i:8*i+8]=get(v,f'{ch[i]}.0.0')
names_i={(v,l):k for k,(v,l,s) in enumerate(names)}
t0=time.time(); jobs=[(i,v) for i in range(len(ch)) for v in list(V)+list(SF)]
with ThreadPoolExecutor(16) as ex:
    for n,_ in enumerate(ex.map(job,jobs)):
        if n%500==0: print(n,len(jobs),round(time.time()-t0),flush=True)
A.flush(); print('finished',len(ch)*8,round(time.time()-t0),flush=True)
