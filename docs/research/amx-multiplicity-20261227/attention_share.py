import numpy as np, json, struct, sys, os
from tokenizers import Tokenizer
D=os.path.dirname(os.path.abspath(__file__)); np.seterr(all="ignore")
def load(m):
    f=open(f"{D}/{m}/model.safetensors","rb"); n=struct.unpack("<Q",f.read(8))[0]; h=json.loads(f.read(n)); b=f.read(); o={}
    for k,v in h.items():
        if k=="__metadata__" or v["dtype"] not in("F32","F16"): continue
        a,z=v["data_offsets"]; o[k.removeprefix("transformer.").removeprefix("gpt_neox.")]=np.frombuffer(b[a:z],{"F32":np.float32,"F16":np.float16}[v["dtype"]]).reshape(v["shape"]).astype(np.float32)
    return o
def ln(x,w,b): m=x.mean(-1,keepdims=True); s=((x-m)**2).mean(-1,keepdims=True); return (x-m)/np.sqrt(s+1e-5)*w+b
from math import sqrt
def gelu(x): # tanh form, GPT-2
    return .5*x*(1+np.tanh(sqrt(2/np.pi)*(x+0.044715*x**3)))
from math import erf
erf_=np.vectorize(erf,otypes=[np.float32])
def gelu_exact(x): return .5*x*(1+erf_(x/sqrt(2))) # the Pythia checkpoint names "gelu", the exact form
def soft(z): z=z-z.max(-1,keepdims=True); e=np.exp(z); return e/e.sum(-1,keepdims=True)
def heads(x,h): T,d=x.shape; return x.reshape(T,h,d//h).transpose(1,0,2)
def gpt(ids):
    p=load("gpt"); T=len(ids); x=p["wte.weight"][ids]+p["wpe.weight"][:T]; out=[]; mask=np.tril(np.ones((T,T),bool))
    for l in range(6):
        g=lambda n:p[f"h.{l}.{n}"]; y=ln(x,g("ln_1.weight"),g("ln_1.bias"))@g("attn.c_attn.weight")+g("attn.c_attn.bias"); q,k,v=[heads(t,12) for t in np.split(y,3,-1)]
        P=soft(np.where(mask,q@k.transpose(0,2,1)/sqrt(64),-1e30)); out.append((k,k,v,P))
        x=x+(P@v).transpose(1,0,2).reshape(T,-1)@g("attn.c_proj.weight")+g("attn.c_proj.bias"); y=ln(x,g("ln_2.weight"),g("ln_2.bias")); x=x+gelu(y@g("mlp.c_fc.weight")+g("mlp.c_fc.bias"))@g("mlp.c_proj.weight")+g("mlp.c_proj.bias")
    lg=ln(x,p["ln_f.weight"],p["ln_f.bias"])@p["wte.weight"].T; return out,lg
def pyt(ids):
    p=load("pyt"); T=len(ids); x=p["embed_in.weight"][ids]; out=[]; mask=np.tril(np.ones((T,T),bool)); h=8; dh=64; r=16
    inv=10000.0**(-np.arange(0,r,2)/r); an=np.concatenate([np.outer(np.arange(T),inv)]*2,-1).astype(np.float32); c,s=np.cos(an),np.sin(an)
    def rope(k): a=k[...,:r]; rot=np.concatenate([-a[...,r//2:],a[...,:r//2]],-1); return np.concatenate([a*c+rot*s,k[...,r:]],-1)
    for l in range(6):
        g=lambda n:p[f"layers.{l}.{n}"]; y=ln(x,g("input_layernorm.weight"),g("input_layernorm.bias"))@g("attention.query_key_value.weight").T+g("attention.query_key_value.bias")
        q,k,v=y.reshape(T,h,3,dh).transpose(2,1,0,3); kr=rope(k); P=soft(np.where(mask,rope(q)@kr.transpose(0,2,1)/sqrt(dh),-1e30)); out.append((k,kr,v,P))
        a=(P@v).transpose(1,0,2).reshape(T,-1)@g("attention.dense.weight").T+g("attention.dense.bias"); y=ln(x,g("post_attention_layernorm.weight"),g("post_attention_layernorm.bias")); x=x+a+gelu_exact(y@g("mlp.dense_h_to_4h.weight").T+g("mlp.dense_h_to_4h.bias"))@g("mlp.dense_4h_to_h.weight").T+g("mlp.dense_4h_to_h.bias")
    lg=ln(x,p["final_layer_norm.weight"],p["final_layer_norm.bias"])@p["embed_out.weight"].T; return out,lg
uniq=lambda a:np.mean([len({r.tobytes() for r in h})/len(h) for h in a])
texts={"prose":open("/home/user/ndarray/README.md").read(),"code":open("/home/user/ndarray/src/hpc/abakus/pm.rs").read()[40000:]}
for m,f in(("gpt",gpt),("pyt",pyt)):
    tk=Tokenizer.from_file(f"{D}/{m}/tokenizer.json")
    for nm,tx in texts.items():
        ids=np.array(tk.encode(tx).ids[:1024]); out,lg=f(ids); lp=lg-lg.max(-1,keepdims=True); lp=lp-np.log(np.exp(lp).sum(-1,keepdims=True)); nll=-lp[np.arange(1023),ids[1:]].mean()
        print(f"{m} {nm}: {len(set(ids.tolist()))/len(ids):.2f} distinct tokens, mean loss {nll:.2f} (check: the model works)")
        for l,(k,kr,v,P) in enumerate(out):
            Q=np.arange(256,1024); pp=P[:,Q]; n=(Q+1)[None,:,None]; so=-np.sort(-pp,-1); cs=np.cumsum(so,-1); need=lambda e:((cs<1-e).sum(-1)+1)/n[...,0]
            print(f"   layer {l}: distinct keys {uniq(k):.2f}, after position {uniq(kr):.2f}, distinct values {uniq(v):.2f} | keys holding 99% {need(.01).mean():.2f}, all but 2^-8 {need(2**-8).mean():.2f}, all but 2^-12 {need(2**-12).mean():.2f}")
