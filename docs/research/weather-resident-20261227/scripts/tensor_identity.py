import json,numpy as np
# T1: c'Sc, c'Mc, c'Cc from fixed 3 x 3 blocks against per-cell sums with bearings, for real lows.
D='/home/claude/results/resident-weather'; U='/home/claude/data/upper'
R=np.load(D+'/storm_features.npz')['R']; A=np.load(U+'/a.npy',mmap_mode='r'); nm=[tuple(q[:2]) for q in json.load(open(U+'/names.json'))]
W3=[(nm.index((u,l)),nm.index((v,l))) for u,v,l in(('10m_u_component_of_wind','10m_v_component_of_wind',None),('u_component_of_wind','v_component_of_wind',850),('u_component_of_wind','v_component_of_wind',500))]
lo=np.deg2rad(np.arange(240)*1.5)[:,None]; la=np.deg2rad(-90+1.5*np.arange(60,120))[None]; o=np.zeros((240,60))
X=np.stack([np.cos(la)*np.cos(lo),np.cos(la)*np.sin(lo),np.sin(la)+o],-1); eE=np.stack([-np.sin(lo)+o,np.cos(lo)+o,o],-1); eN=np.stack([-np.sin(la)*np.cos(lo),-np.sin(la)*np.sin(lo),np.cos(la)+o],-1); ar=np.cos(la)+o
B=lambda f:f.reshape(80,3,20,3,*f.shape[2:]).sum((1,3)).reshape(1600,-1); q=B(X*ar[...,None]); Xb=q/np.linalg.norm(q,axis=1)[:,None]; ED=np.array([125,375,625,875,1150,1500])/6371.
t=np.random.default_rng(8).choice(np.unique(R[:,1].astype(int)),250,replace=False); worst=0.; rings=empty=0; lows=0
for i in t:
    for h in(0,1):
        L=R[(R[:,1]==i)&(R[:,0]==h)&(R[:,5]>=5)]; lows+=len(L)
        for iu,iv in W3:
            u,v=(np.asarray(A[k,i]).astype('f8') for k in(iu,iv)); 
            if h: u,v=u[:,::-1],-v[:,::-1]
            V=u[:,60:120,None]*eE+v[:,60:120,None]*eN; W=np.cross(X,V); T=[B(p[...,:,None]*r[...,None,:]*ar[...,None,None]) for p,r in((V,V),(W,W),(V,W))]; T[2]=(T[2]+T[2].reshape(-1,3,3).swapaxes(1,2).reshape(-1,9))/2
            for x in L:
                a,b=np.deg2rad(x[2]),np.deg2rad(x[3]); c=np.array([np.cos(b)*np.cos(a),np.cos(b)*np.sin(a),np.sin(b)]); d=np.arccos(np.clip(Xb@c,-1,1))
                cd=X@c; sd=np.sqrt(np.maximum(1-cd**2,1e-30))  # away from the low, from spherical trigonometry
                vr=u[:,60:120]*(np.cos(b)*np.sin(lo-a)/sd)+v[:,60:120]*(-(np.cos(la)*np.sin(b)-np.sin(la)*np.cos(b)*np.cos(lo-a))/sd)
                vt=-u[:,60:120]*(-(np.cos(la)*np.sin(b)-np.sin(la)*np.cos(b)*np.cos(lo-a))/sd)+v[:,60:120]*(np.cos(b)*np.sin(lo-a)/sd); w=ar*sd*sd
                for r in range(5):
                    m=(d>=ED[r])&(d<ED[r+1]); 
                    if not m.any(): empty+=1; continue
                    full=np.repeat(np.repeat(m.reshape(80,20),3,0),3,1); ref=np.array([(w*vr*vr)[full].sum(),(w*vt*vt)[full].sum(),-(w*vr*vt)[full].sum()]); got=np.array([c@Y[m].sum(0).reshape(3,3)@c for Y in T]); worst=max(worst,abs(got-ref).max()/(ref[0]+ref[1])); rings+=1
print('lows',lows,'| rings compared',rings,'| rings without any block',empty,'| largest relative error',worst)
json.dump(dict(lows=lows,rings=rings,empty=empty,worst=float(worst)),open(D+'/tensor_identity.json','w'))
