"""F5 and F6: a ring that moves takes cells in and lets others go. Integers only, exact."""
from math import comb
import random
random.seed(20261227)
print('F5  equal moments, different ring sums')
for k in range(0,7):
    d=[(-1)**j*comb(k+1,j) for j in range(k+2)]; hi=2**(k+1); A=[hi+x for x in d]; B=[hi]*(k+2)
    mom=lambda F,p:sum(f*x**p for x,f in enumerate(F)); eq=[mom(A,p)==mom(B,p) for p in range(k+2)]
    assert all(eq[:k+1]) and not eq[k+1]
    print(f'    {k+2} cells in a row, moments 0..{k} equal; the ring takes in the first cell only: {A[0]} against {B[0]}')
def ring(c,r,w,n):   # integer test on squared distance, centre in quarter cells
    a,b=16*r*r,16*(r+w)**2; cx,cy=c; R=r+w+2; out=set()
    for i in range(max(0,cx//4-R),min(n,cx//4+R+1)):
        for j in range(max(0,cy//4-R),min(n,cy//4+R+1)):
            if a<=(4*i-cx)**2+(4*j-cy)**2<b: out.add((i,j))
    return out
n=256; F=[[random.randrange(-1000,1000) for _ in range(n)] for _ in range(n)]
# pyramid of block sums
py=[F]
while len(py[-1])>1:
    q=py[-1]; h=len(q)//2; py.append([[q[2*i][2*j]+q[2*i+1][2*j]+q[2*i][2*j+1]+q[2*i+1][2*j+1] for j in range(h)] for i in range(h)])
def hier(c,r,w):
    """Exact ring sum from whole blocks inside plus single cells at the edge. Returns sum, blocks read, cells read, blocks opened."""
    a,b=16*r*r,16*(r+w)**2; cx,cy=c; tot=blk=cell=opened=0; st=[(len(py)-1,0,0)]
    while st:
        l,i,j=st.pop(); s=1<<l; x0,x1,y0,y1=4*i*s-cx,4*(i*s+s-1)-cx,4*j*s-cy,4*(j*s+s-1)-cy
        nx=0 if x0<=0<=x1 else min(abs(x0),abs(x1)); ny=0 if y0<=0<=y1 else min(abs(y0),abs(y1)); lo=nx*nx+ny*ny; hi=max(abs(x0),abs(x1))**2+max(abs(y0),abs(y1))**2
        if lo>=b or hi<a: continue
        if a<=lo and hi<b: tot+=py[l][i][j]; blk+=l>0; cell+=l==0; continue
        opened+=1; st+=[(l-1,2*i+x,2*j+y) for x in(0,1) for y in(0,1)]
    return tot,blk,cell,opened
print('F6  cells or blocks read for one exact ring sum, means over 40 random steps; field 256 x 256, exact equality checked')
print('    ring (cells)   members | carry the difference for a step of 0.25 / 0.5 / 1 / 2 / 4 cells | hierarchy: blocks+cells read (blocks opened)')
for r,w in((0,3),(2,1),(4,2),(8,2),(16,4),(0,16),(32,8),(0,48),(48,24)):
    mem=0; diff=[]; hh=[0,0,0]
    for step in(1,2,4,8,16):
        tot=0
        for _ in range(40):
            c=(random.randrange(4*(r+w)+20,4*(n-r-w)-20),random.randrange(4*(r+w)+20,4*(n-r-w)-20)); u=random.choice([(step,0),(0,step),(-step,0),(0,-step)]); c2=(c[0]+u[0],c[1]+u[1])
            A,B=ring(c,r,w,n),ring(c2,r,w,n); sA=sum(F[i][j] for i,j in A); inn,out=B-A,A-B
            assert sA+sum(F[i][j] for i,j in inn)-sum(F[i][j] for i,j in out)==sum(F[i][j] for i,j in B); tot+=len(inn)+len(out)
            if step==4: q=hier(c,r,w); assert q[0]==sA; hh=[hh[k]+q[k+1] for k in range(3)]; mem+=len(A)
        diff.append(tot/40)
    print(f'    {r:3d}..{r+w:<3d}      {mem/40:7.0f} | '+' / '.join(f'{x:.0f}' for x in diff)+'   = '+' / '.join(f'{100*x/(mem/40):.0f}%' for x in diff)+f' | {hh[0]/40:.0f}+{hh[1]/40:.0f} ({hh[2]/40:.0f})')
