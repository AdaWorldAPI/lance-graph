"""F8 and F9: accumulate and release. A segment of inputs is summarised if a few numbers give the end level and the
number of releases for EVERY starting level. Integer levels 0..L-1, checked against stepping through every start."""
import random
random.seed(20261227); L=64
def step_fixed(x,f): x+=f; return x%L,x//L
def step_clip(x,f): y=max(0,min(L-1,x+f)); return y,0
def step_empty(x,f): x+=f; return (0,1) if x>=L else (max(x,0),0)
def run(step,x,seg):
    n=0
    for f in seg: x,k=step(x,f); n+=k
    return x,n
bad_f=bad_c=0; order={'fixed':0,'clip':0,'empty':0}; tr=400
for _ in range(tr):
    n=random.randrange(1,60); pos=[random.randrange(0,12) for _ in range(n)]; mix=[random.randrange(-12,13) for _ in range(n)]
    S=sum(pos); a,l,h=0,0,L-1                      # clip: x -> min(max(x+a,l),h)
    for f in mix: a,l,h=a+f,max(0,min(L-1,l+f)),max(0,min(L-1,h+f))
    for x in range(L):
        bad_f+=run(step_fixed,x,pos)!=((x+S)%L,(x+S)//L); bad_c+=run(step_clip,x,mix)[0]!=min(max(x+a,l),h)
    p2=pos[:]; random.shuffle(p2); m2=mix[:]; random.shuffle(m2); x=random.randrange(L)
    order['fixed']+=run(step_fixed,x,pos)!=run(step_fixed,x,p2); order['clip']+=run(step_clip,x,mix)!=run(step_clip,x,m2); order['empty']+=run(step_empty,x,pos)!=run(step_empty,x,p2)
print('F8  fixed release from one number: wrong',bad_f,'of',tr*L,'| clipping from three numbers: wrong',bad_c,'of',tr*L)
print('    emptying completely: different (level, releases) answers over all starting levels, by length of the segment; mean of 100')
for LL in(64,256,1024):
    L=LL; row=[]
    for n in(4,16,64,256,1024):
        t=u=0
        for _ in range(100):
            seg=[random.randrange(0,max(2,L//5)) for _ in range(n)]; cur={x:(x,0) for x in range(L)}; r=[run(step_empty,x,seg) for x in range(L)]
            # pieces: maximal runs of starts whose end differs from their start by the same amount
            pieces=1+sum((r[x][0]-x,r[x][1])!=(r[x-1][0]-(x-1),r[x-1][1]) and r[x]!=r[x-1] for x in range(1,L)); t+=pieces; u+=len({q[0] for q in r})
        row.append(f'{n}: {t/100:.1f} pieces, {u/100:.1f} end levels')
    print(f'    capacity {L:4d}  '+' | '.join(row))
print('F9  same inputs in another order change the outcome:',{k:f'{100*v/tr:.0f}%' for k,v in order.items()})
