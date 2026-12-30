import numpy as np, collections, math
S="/tmp/claude-0/s/796734302639/scratchpad/mw/"
sig=lambda x:(x>>((x&-x).bit_length()-1)).bit_length()
# C1 largest injective domains
dom=lambda ns:[(m,n) for m in range(1,256) for n in ns]
for name,ns in(("n=2^0..2^7",[1<<k for k in range(8)]),("n=1..128",range(1,129))):
    d=dom(ns); ex=[(m,n) for m,n in d if sig(m*n)<=8]
    print(f"C1 {name}: {len(d)} pairs, {len(ex)} exact in one BF16 ({100*len(ex)/len(d):.1f}%), {len({m*n for m,n in ex})} distinct words = largest reversible set; transfer's M>=128 set {1024}")
# C2 real weights as Codec9 magnitudes
rng=np.random.default_rng(1)
for f,cols in(("tiny.f32",128),("magika.f32",256),("hf_part.f32",768)):
    w=np.fromfile(S+f,np.float32); w=w[np.isfinite(w)]; w=w[:len(w)//cols*cols].reshape(-1,cols)
    w=w[np.abs(w).max(1)>0][:4000]
    q=np.rint(np.abs(w)/np.abs(w).max(1,keepdims=True)*255).astype(int)
    tot=rep=repone=repmin=big=one=distinct=occ=0
    for r,s in zip(q,np.signbit(w)):
        c=collections.Counter(zip(r.tolist(),s.tolist()))
        for (m,_),n in c.items():
            occ+=n
            if m==0: continue
            distinct+=1; one+=sig(m*n)<=8; rep+=n>1; repone+=n>1 and sig(m*n)<=8; repmin+=n>1 and m>=128 and sig(n)==1; big+=(m>=128)
    print(f"C2 {f}: row-scaled; entries M>=128 {100*(q>=128).mean():.1f}%, distinct codes per occurrence {distinct/occ:.2f}, M*n exact in one word {100*one/distinct:.1f}% of codes, ; of repeated codes: exact {100*repone/rep:.1f}%, inside the transfer's law {100*repmin/rep:.1f}%")
# E log2 word: integer = log2(mass)*128; the bits read as BF16 are the mass
fbits=lambda i:np.frombuffer((i.astype(np.uint32)<<16).tobytes(),np.float32).astype(float).reshape(i.shape)
def soft(z,n,mode):
    if mode=="ref": a=z+np.log(n); a-=a.max(-1,keepdims=True); m=np.exp(a)
    else:
        l=(z-z.max(-1,keepdims=True))/math.log(2)*128
        code=np.rint(l)+127*128
        k=np.rint(np.log2(n)*128)            # +128 per doubling
        code=np.maximum(code+k,0).astype(int)
        if mode=="raw": m=fbits(code)
        else:
            fr=code&127; lut=np.rint((2**(np.arange(128)/128)-1)*128).astype(int); lut=np.minimum(lut,127)
            m=fbits((code&~127)|lut[fr])
        m=np.where(code<128,0,m)
    return m/m.sum(-1,keepdims=True)
for d in(16,256,4096):
    z=rng.normal(0,3,(2000,d)); n=2.0**rng.integers(0,8,(2000,d)); n3=rng.integers(1,129,(2000,d)).astype(float)
    for nm,c in(("n=2^k",n),("n=1..128",n3)):
        ref=soft(z,c,"ref")
        out=[]
        for mode in("raw","lut"):
            p=soft(z,c,mode); out.append(f"{mode}: max abs {np.abs(p-ref).max():.1e}, mean KL {np.mean(np.sum(ref*np.log(np.maximum(ref,1e-300)/np.maximum(p,1e-300)),-1)):.1e}")
        print("E",d,nm,"|"," | ".join(out))
# F polar word
A=rng.integers(0,256,200000); R=rng.integers(1,256,200000); w=(A<<8)|R
T=np.rint(np.tanh(np.arange(256)/64)/np.tanh(255/64)*255).astype(int)
act=lambda w:(w&0xff00)|T[w&255]; d=rng.integers(0,256,200000)<<8
print("F radial tanh and frame add commute bitwise:",np.array_equal(act((w+d)&0xffff),(act(w)+d)&0xffff))
v=rng.normal(size=(200000,2)); th=rng.uniform(0,2*np.pi,200000); c,s=np.cos(th),np.sin(th)
rot=lambda v:np.stack([c*v[:,0]-s*v[:,1],s*v[:,0]+c*v[:,1]],1)
rad=lambda v:v*(np.tanh(np.hypot(*v.T))/np.hypot(*v.T))[:,None]
for nm,g in(("radial tanh",rad),("componentwise tanh",np.tanh),("componentwise ReLU",lambda v:np.maximum(v,0))):
    e=g(rot(v))-rot(g(v)); print(f"F frame moved across {nm}: rel rms {np.sqrt((e**2).sum()/(g(v)**2).sum()):.2e}")
r=np.hypot(*v.T); rm=4.0
ang=np.rint(np.arctan2(v[:,1],v[:,0])/(2*np.pi)*256)%256*2*np.pi/256; rq=np.minimum(np.rint(r/rm*255),255)*rm/255
q=np.stack([rq*np.cos(ang),rq*np.sin(ang)],1)
print(f"F 16 bit polar word: rel rms {np.sqrt(((q-v)**2).sum()/(v**2).sum()):.2e}, clipped {100*(r>rm).mean():.2f}%")
x8=np.clip(np.rint(v/rm*127),-127,127)*rm/127
print(f"F 16 bit x,y word (8+8): rel rms {np.sqrt(((x8-v)**2).sum()/(v**2).sum()):.2e}")
proj=lambda v:v[:,0]*c+v[:,1]*s
for nm,u in(("polar",q),("x,y 8+8",x8)): print(f"F projection on a heading, {nm}: rel rms {np.sqrt(((proj(u)-proj(v))**2).sum()/(proj(v)**2).sum()):.2e}")

# G attention as one projective product: mass word x (value, 1)
def bf(x):
    b=x.astype(np.float32).view(np.uint32).astype(np.uint64); b=(b+0x7fff+((b>>16)&1))>>16; return fbits(b.astype(np.uint32))
lut=np.minimum(np.rint((2**(np.arange(128)/128)-1)*128).astype(int),127)
def mass(z,n):
    c=np.rint(z/math.log(2)*128).astype(int)+127*128+np.rint(np.log2(n)*128).astype(int); m=fbits(np.maximum((c&~127)|lut[c&127],0)); return np.where(c<128,0,m)
for K,sd in((64,1),(64,4),(1024,4)):
    e=[];ez=[];sh=[]
    for _ in range(200):
        z=rng.normal(0,sd,K); n=rng.integers(1,20,K).astype(float); V=rng.normal(size=(K,32)).astype(np.float32)
        w=n*np.exp(z-z.max()); ref=(w@V)/w.sum()
        V1=np.c_[bf(V),np.ones(K)]; m=mass(z,n).astype(np.float32); V1=V1.astype(np.float32); y=(m[None]@V1)[0]; e.append(((y[:-1]/y[-1]-ref)**2).sum()/(ref**2).sum())
        bz=bf(z); w2=np.exp(bz-bz.max())*n; ez.append((((w2@V)/w2.sum()-ref)**2).sum()/(ref**2).sum())
        p=rng.permutation(K); parts=sum(m[q]@V1[q] for q in np.array_split(p,4)); sh.append(((parts[:-1]/parts[-1]-ref)**2).sum()/(ref**2).sum())
    print(f"G {K} keys, logit sd {sd}: rel rms, mass word x BF16 value {np.sqrt(np.mean(e)):.1e}; four shards added {np.sqrt(np.mean(sh)):.1e}; control, exact softmax of BF16 logits {np.sqrt(np.mean(ez)):.1e}")
y=mass(np.array([-1e4]),np.array([1.]))@np.ones((1,2)); print("G everything masked: denominator",y[-1])
