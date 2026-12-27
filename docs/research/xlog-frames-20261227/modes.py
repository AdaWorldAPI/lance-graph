"""F1 to F4 and F7: which readouts of a moving frame are linear in finitely many resident sums.
A family of readouts closes at r numbers iff the matrix (readouts x cells) has rank r, whatever the field is."""
import numpy as np
rng=np.random.default_rng(20261227); N=700
def unit(n):
    v=rng.normal(size=(n,3)); return v/np.linalg.norm(v,axis=1,keepdims=True)
def frame(c):
    a=np.where(np.abs(c[:,2:])<.9,[[0,0,1.]],[[1.,0,0]]); e=np.cross(a,c); e/=np.linalg.norm(e,axis=1,keepdims=True); return e,np.cross(c,e)
def rank(M):
    s=np.linalg.svd(M/np.abs(M).max(),compute_uv=False); g=s[:-1]/np.maximum(s[1:],1e-300); k=int(np.argmax(np.where(s[:-1]>1e-9,g,0)))+1
    full=len(s) if g[k-1]<1e6 else k
    return full,(g[k-1] if g[k-1]>=1e6 else None)
def show(name,M):
    r,g=rank(M); print(f'{name:58s} {M.shape[0]:5d} readouts  rank {r:4d}'+(f'   gap {g:.0e}' if g else '   NO GAP: does not close')); return r
ri=lambda Z:np.concatenate([Z.real,Z.imag])
X=unit(N); e1,e2=frame(X)                        # a wind has two parts per cell, along e1 and e2
def zeta(c): a,b=frame(c); return a@X.T+1j*(b@X.T)  # sin(distance) * exp(i bearing)
print('F1  a scalar field on the sphere, weight sin^m')
for C in(200,400):
    c=unit(C); z=zeta(c)
    for m in range(5): show(f'  mode {m}, {C} centres',ri(z**m))
    show(f'  modes 0..3 together, {C} centres',np.concatenate([ri(z**m) for m in range(4)]))
print('F2  inflow and swirl, weight sin^(m+1)')
for C in(200,400):
    c=unit(C); z=zeta(c)
    # inflow*sin = V.c ; swirl*sin = c.(X x V)
    inn=np.concatenate([c@e1.T,c@e2.T],1); sw=np.concatenate([c@np.cross(X,e1).T,c@np.cross(X,e2).T],1); zz=np.concatenate([z,z],1); allm=[]
    for m in range(4):
        A=ri(inn*zz**m); B=ri(sw*zz**m); allm+=[A,B]; show(f'  mode {m}: inflow | {C} centres',A); show(f'  mode {m}: inflow and swirl | {C} centres',np.concatenate([A,B]))
    show(f'  modes 0..3, both | {C} centres',np.concatenate(allm))
print('F3  every cell counts alike: exp(i m bearing)')
for C in(100,200):
    z=zeta(unit(C)); show(f'  mode 1, {C} centres anywhere',ri(z/np.abs(z)))
print('    the same, tolerance 0.1 % of the largest singular value; a ring at radius R (cells), centre moving within d cells (plane)')
for R,w in((4,2),(8,2),(16,4)):
    g=np.arange(-R-w-8,R+w+9); x,y=np.meshgrid(g,g); p=(x+1j*y).ravel(); a=np.abs(p); mem=p[(a>=R)&(a<R+w)]
    out=[]
    for d in(.5,1,2,3):
        c=d*np.sqrt(rng.random(300))*np.exp(2j*np.pi*rng.random(300)); z=mem[None]-c[:,None]
        row=[]
        for m in(1,2,3):
            M=ri((z/np.abs(z))**m); s=np.linalg.svd(M,compute_uv=False); row.append(int((s>1e-3*s[0]).sum()))
        out.append(f'd={d}: '+'/'.join(map(str,row)))
    print(f'    ring {R}..{R+w}, {len(mem)} cells; numbers for m=1/2/3   '+'   '.join(out))
print('F4  a round vortex seen from a shifted observer, against a real m = 1 distortion (plane, scalar field)')
g=np.arange(-40,41)*.25; x,y=np.meshgrid(g,g); P=x+1j*y; f=lambda z:np.exp(-np.abs(z)**2/8)
for s in(.1,.2,.4):
    a=f(P-s)                                      # observer off by s
    r2=np.abs(P)**2; b=f(P)*(1+P.real*s/4)        # the round field with an inner m=1 part of the same size
    M=lambda F,m:(F*np.conj(P)**m).sum()/F.sum()
    print(f'    shift {s}: largest field difference {np.abs(a-b).max():.4f} of 1;  m=1 readout {M(a,1).real:.4f} (shifted) {M(b,1).real:.4f} (distorted);  m=2 {M(a,2).real:.4f} / {M(b,2).real:.4f}')
print('    with a second field that keeps its place: offset between the two centres, from frames shifted at random')
F=f(P-.4); Q=f(P); off=[]
for _ in range(5):
    c=complex(*rng.normal(size=2)); off.append(((F*(P-c)).sum()/F.sum())-((Q*(P-c)).sum()/Q.sum()))
print('    offsets',np.round(off,10))
print('F7  straight tracks c(t) = c0 + v t in the plane, fixed space-time members, weight r^m')
T=9; n=90; p=(rng.normal(size=n)+1j*rng.normal(size=n)); t=rng.integers(0,T,size=n)
for K in(60,120):
    c0,v=(rng.normal(size=K)+1j*rng.normal(size=K) for _ in range(2)); z=p[None]-c0[:,None]-v[:,None]*t[None]
    for m in range(4): show(f'  mode {m}, {K} tracks',ri(z**m))
    show(f'  kinetic-like |z|^2, {K} tracks',np.abs(z)**2)
