
import json
nb_=json.load(open('/home/claude/results/notebook.ipynb')); s_=[''.join(c['source']) for c in nb_['cells'] if c['cell_type']=='code' and "'core of another low':'bsitgx'" in ''.join(c['source']) and 'nb_=json' not in ''.join(c['source'])][-1]
exec(s_[:s_.index("def boot(a,b,g)")]); exec(s_[s_.index("def boot(a,b,g)"):s_.index("ARM={'simple law'")])
WN=[('10m_u_component_of_wind','10m_v_component_of_wind',None),('u_component_of_wind','v_component_of_wind',850),('u_component_of_wind','v_component_of_wind',500)]
def ring2(la):
    yi,dx=ringtab(la); p=np.deg2rad(la)[:,None,None]; d=np.array(RR)[None,:,None]/6371.; b=th[None,None,:]
    az=np.arctan2(np.sin(b)*np.cos(p),np.cos(d)*np.cos(p)*np.cos(b)-np.sin(d)*np.sin(p)); return yi,dx,np.broadcast_to(az,yi.shape)
def vec(lo,la): return np.stack([np.cos(la)*np.cos(lo),np.cos(la)*np.sin(lo),np.sin(la)+0*lo],-1)
def en(lo,la): z=np.zeros_like(lo+la); return np.stack([-np.sin(lo)+z,np.cos(lo)+z,z],-1),np.stack([-np.sin(la)*np.cos(lo),-np.sin(la)*np.sin(lo),np.cos(la)+0*lo],-1)
lo=np.deg2rad(np.arange(240)*1.5)[:,None]; la_=np.deg2rad(-90+1.5*np.arange(60,120))[None]; X=vec(lo,la_); eE,eN=en(lo,la_); ar=np.broadcast_to(np.cos(la_),(240,60)).copy()
ED=np.array([125,375,625,875,1150,1500])/6371.; BS=(1,3)
blk=lambda f,b:f.reshape(240//b,b,60//b,b,*f.shape[2:]).sum((1,3))
Xb={}; Ab={}
for b in BS: q=blk(X*ar[...,None],b); Xb[b]=(q/np.linalg.norm(q,axis=-1,keepdims=True)).reshape(-1,3); Ab[b]=blk(ar,b).ravel()
rng=np.random.default_rng(11); wA=0.; wC=0.; wT=0.
for key,p in(('old',U),('new',U2)):
    d=DAT[key]; R=d['R']; n=len(R); A=np.load(p+'/a.npy',mmap_mode='r'); nm=[tuple(q[:2]) for q in json.load(open(p+'/names.json'))]; use=np.nonzero(d['setid']!='  ')[0]; order=use[np.argsort(R[use,1],kind='stable')]
    F={k:np.zeros((n,3,5,2),'f4') for k in('en','rt','tu')}
    for b in BS: F[f'ic{b}']=np.zeros((n,3,5,2),'f4'); F[f'co{b}']=np.zeros((n,3,5,2),'f4'); F[f'T{b}']=np.zeros((n,3,5,3),'f4'); F[f'E{b}']=np.zeros((n,3,5,1),'f4')
    ti=R[:,1].astype(int); T_=np.unique(ti[order])
    for t in T_:
        I=order[np.searchsorted(ti[order],t):np.searchsorted(ti[order],t,'right')]
        W3=[(np.asarray(A[nm.index((a,l)),t]),np.asarray(A[nm.index((b,l)),t])) for a,b,l in WN]
        for h in(0,1):
            L=I[R[I,0]==h]
            if not len(L): continue
            fl=(lambda a:a) if h==0 else (lambda a:a[:,::-1]); sg=1 if h==0 else -1; G=np.stack([x for a,b in W3 for x in(fl(a),fl(b)*sg)]).astype('f8')
            yi,dx,az=ring2(R[L,3]); v=samp(G,yi,R[L,2][:,None,None]/1.5+dx).astype('f8'); w=v[:,0::2]+1j*v[:,1::2]; q=np.exp(-1j*(np.pi/2-az))[:,None]; z=q*w
            sh=rng.integers(1,16,len(L)); wt=np.stack([np.roll(w[i],sh[i],-1) for i in range(len(L))]); zt=q*wt
            for k,y in(('en',w),('rt',z),('tu',zt)): F[k][L]=np.stack([y.real.mean(-1),y.imag.mean(-1)],-1)
            # A: sixteen sums, merged from two halves
            c=(d['pv'][L]/21.6)@np.array([1,1j]); c1=c[:,None,None]; qq=np.broadcast_to(q,w.shape)
            H=lambda s:[(abs(w[...,s])**2).sum(-1),w[...,s].sum(-1),qq[...,s].sum(-1),z[...,s].sum(-1),(qq[...,s]**2).sum(-1),(qq[...,s]**2*w[...,s]).sum(-1),(z[...,s]**2).sum(-1),(w[...,s]**2).sum(-1)]
            E,Wm,Aq,B_,C2,Dq,Fq,Us=[a+b for a,b in zip(H(slice(0,7)),H(slice(7,16)))]
            m=lambda y:np.stack([y.real.mean(-1),y.imag.mean(-1),(y.real**2).mean(-1),(y.imag**2).mean(-1),(y.real*y.imag).mean(-1)],-1); S2=lambda f,T,H_:np.stack([f.real/16,f.imag/16,(T+H_.real)/32,(T-H_.real)/32,H_.imag/32],-1)
            for got,ref in((S2(B_-c1*Aq,E-2*(np.conj(c1)*Wm).real+16*abs(c1)**2,Fq-2*c1*Dq+c1**2*C2),m(q*(w-c1[...,None]))),(S2(Wm,E,Us),m(w)),(S2(B_,E,Fq),m(z))):
                s=np.sqrt(ref[...,2]+ref[...,3])[...,None]; wA=max(wA,float((abs(got-ref)/np.concatenate([s,s,s*s,s*s,s*s],-1)).max()))
            # C: resident state on fixed blocks
            uv=G[:,:,60:120].reshape(3,2,240,60); V=uv[:,0,...,None]*eE+uv[:,1,...,None]*eN; Sf=np.moveaxis(V*ar[...,None],0,2); Mf=np.moveaxis(np.cross(X,V)*ar[...,None],0,2)
            clo,cla=np.deg2rad(R[L,2]),np.deg2rad(R[L,3]); cv=vec(clo,cla); ce,cn=en(clo,cla)
            Wf=np.cross(X,V); o2=lambda p,q:np.moveaxis(p[...,:,None]*q[...,None,:]*ar[...,None,None],0,2); S2_=o2(V,V); M2_=o2(Wf,Wf); C2_=o2(V,Wf); C2_=(C2_+np.swapaxes(C2_,-1,-2))/2
            for b in BS:
                Sb=blk(Sf,b).reshape(-1,9); Mb=blk(Mf,b).reshape(-1,9); dd=np.arccos(np.clip(cv@Xb[b].T,-1,1))
                for r in range(5):
                    mk=((dd>=ED[r])&(dd<ED[r+1])).astype('f8'); a=np.maximum(mk@Ab[b],1e-9)[:,None]; Sr=(mk@Sb/a).reshape(-1,3,3); Mr=(mk@Mb/a).reshape(-1,3,3)
                    F[f'ic{b}'][L,:,r]=np.stack([-(Sr@cv[...,None])[...,0],(Mr@cv[...,None])[...,0]],-1); F[f'co{b}'][L,:,r]=np.stack([(Sr@ce[...,None])[...,0],(Sr@cn[...,None])[...,0]],-1)
                    Q2=np.stack([np.einsum('li,lkij,lj->lk',cv,(mk@blk(Y,b).reshape(-1,27)/a).reshape(-1,3,3,3),cv) for Y in(S2_,M2_,C2_)],-1); F[f'T{b}'][L,:,r]=Q2; F[f'E{b}'][L,:,r,0]=(mk@blk(np.moveaxis((V**2).sum(-1)*ar,0,-1),b).reshape(-1,3)/a)
                    if b==3 and t%37==0:   # direct per cell, by bearing in the local frame
                        full=np.repeat(np.repeat(mk.reshape(-1,80,20),3,1),3,2)*ar; Xc=X[None]; cd=np.einsum('li,xyi->lxy',cv,X); sd=np.sqrt(np.maximum(1-cd**2,1e-30)); out=(Xc*cd[...,None]-cv[:,None,None])/sd[...,None]; tan=np.cross(np.broadcast_to(Xc,out.shape),out)
                        ref=np.stack([np.einsum('lxy,lxyi,kxyi->lk',full*sd,out,V),np.einsum('lxy,lxyi,kxyi->lk',full*sd,tan,V)],-1)/a[...,None]; got=np.stack([-(Sr@cv[...,None])[...,0],(Mr@cv[...,None])[...,0]],-1); wC=max(wC,float(abs(got-ref).max()/abs(ref).max())); vr=np.einsum('lxyi,kxyi->lkxy',out,V); vt=np.einsum('lxyi,kxyi->lkxy',tan,V); f2=(full*sd*sd)[:,None]; r2=np.stack([(f2*vr*vr).sum((-1,-2)),(f2*vt*vt).sum((-1,-2)),-(f2*vr*vt).sum((-1,-2))],-1)/a[...,None]; wT=max(wT,float((abs(Q2-r2).max(-1)/(r2[...,0]+r2[...,1])).max()))
    d['F']=F; print(key,len(use),'lows',round(time.time()-t0),'s',flush=True)
print('A1 largest relative error, 16 sums:',wA,' C1 resident against direct:',wC)
print('T1 largest relative error:',wT); NEW=['en','rt','tu']+[f'{a}{b}' for b in BS for a in('ic','co','T','E')]
OUT={'A1':wA,'C1':wC,'T1':wT}; k,n=1,4; B={}
for key,d in DAT.items():
    j=np.arange(len(d['R'])); rain=[]
    for _ in range(n): j=np.where(j>=0,d['nxt'][j],-1); rain.append(d['H'][j][:,KEY.index('pr')][...,:3].reshape(len(j),-1))
    P_=parts(d,k); P0=np.concatenate([P_[q] for q in 'bsitgc'],1); Pa={'base':P0,**{a:d['F'][a].reshape(len(j),-1) for a in NEW},'rain':np.concatenate(rain,1)}; ok=(j>=0)&(d['prv']>=0)&(d['R'][:,5]>=5)&(d['setid']!='  '); hum=d['H'][:,KEY.index('q')][...,0].mean(-1)
    for s in np.unique(d['setid'][ok]): m=ok&(d['setid']==s); B[s]=dict(p={a:v[m] for a,v in Pa.items()},dp=(d['R'][j,4]-d['R'][:,4])[m][:,None],dx=kmv(d['R'][:,2:4],d['R'][j][:,2:4])[m],g=d['d5'][m],hum=hum[m])
ARM={'base':[],**{f'first{b}':[f'ic{b}',f'co{b}'] for b in BS},**{f'first+energy{b}':[f'ic{b}',f'co{b}',f'E{b}'] for b in BS},**{f'first+tensors{b}':[f'ic{b}',f'co{b}',f'T{b}'] for b in BS}}
for nme,yk in(('pressure','dp'),('position','dx')):
    E={'te':{},'new':{}}
    for a,o in ARM.items():
        XX={s:np.concatenate([v['p'][q] for q in ['base']+o],1) for s,v in B.items()}; mu,sd=XX['tr'].mean(0),XX['tr'].std(0)+1e-9; Z=(XX['tr']-mu)/sd; y=B['tr'][yk]; ym=y.mean(0); G=Z.T@Z; bb=Z.T@(y-ym); best=None
        for l in(1e-4,1e-3,1e-2,.05,.2):
            w=np.linalg.solve(G+np.eye(len(G))*l*len(Z),bb); e=(((XX['va']-mu)/sd@w+ym-B['va'][yk])**2).mean(); best=min(best,(e,l,w),key=lambda q:q[0]) if best else (e,l,w)
        for s in E: E[s][a]=(((XX[s]-mu)/sd@best[2]+ym-B[s][yk])**2).sum(1)
    for s in E:
        g=B[s]['g']; o={'rmse':{a:round(float(np.sqrt(v.mean())),3) for a,v in E[s].items()}}
        for a in list(ARM)[1:]: o[a+' vs base']=boot(E[s][a],E[s]['base'],g)
        for b in BS: o[f'tensors vs first {b}']=boot(E[s][f'first+tensors{b}'],E[s][f'first{b}'],g); o[f'tensors vs energy {b}']=boot(E[s][f'first+tensors{b}'],E[s][f'first+energy{b}'],g); o[f'energy vs first {b}']=boot(E[s][f'first+energy{b}'],E[s][f'first{b}'],g)
        OUT[nme+' '+s]=o; print('==',nme,s,len(g)); [print('  ',a,v) for a,v in o.items()]; sys.stdout.flush()
json.dump(OUT,open(D+'/tensor.json','w'),indent=1)
