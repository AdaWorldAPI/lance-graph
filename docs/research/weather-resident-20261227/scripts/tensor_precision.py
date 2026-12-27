import numpy as np
# Stored tensors S, M, C of one 3 x 3 block (4.5 deg wide) against the direct sum, by distance of the block from the centre.
r=np.random.default_rng(4)
def unit(v): return v/np.linalg.norm(v,axis=-1,keepdims=True)
def run(c,dist,dt,n=2000):
    e=[];
    for _ in range(n):
        t=unit(np.cross(c,r.normal(size=3))); d0=np.deg2rad(dist); p=c*np.cos(d0)+t*np.sin(d0)
        X=unit(p+np.deg2rad(2.25)*r.uniform(-1,1,(9,3))); V=np.cross(r.normal(size=(9,3))*8+r.normal(size=3)*10,X); a=r.uniform(.3,1,9); W=np.cross(X,V)
        A,Xd,Vd,Wd,cd=(q.astype(dt) for q in(a,X,V,W,c)); S=np.einsum('i,ij,ik',A,Vd,Vd); M=np.einsum('i,ij,ik',A,Wd,Wd); C=np.einsum('i,ij,ik',A,Vd,Wd); C=(C+C.T)/dt(2)
        got=np.array([cd@S@cd,cd@M@cd,cd@C@cd],dtype='f8'); v,w=V@c,W@c; ref=np.array([(a*v*v).sum(),(a*w*w).sum(),(a*v*w).sum()]); e.append(abs(got-ref).max()/(ref[0]+ref[1]))
    return np.median(e),np.max(e)
print('centre | block distance | FP64 worst | FP32 median | FP32 worst (relative to radial^2 + tangential^2)')
for nm,c in(('mid-latitude',unit(np.array([.4,.3,.8]))),('pole',np.array([0.,0.,1.]))):
    for d in(0,2,5,10,90,178,180): a=run(c,d,np.float64); b=run(c,d,np.float32); print(f'{nm:12s} | {d:3d} deg | {a[1]:.1e} | {b[0]:.1e} | {b[1]:.1e}')
print('stored values that change with the wind, per block and height: averages 6, second moments 16, together 22; cells hold 2 each -> tensors are smaller only above',22/2,'cells, averages alone above',6/2)
