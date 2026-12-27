"""Detect and follow the lows of the sealed winters with the unchanged tracker, write the list. No target is evaluated."""
import json, numpy as np, hashlib
D='/home/claude/results/resident-weather'; U4='/home/claude/data/upper4'
S_=[''.join(c['source']) for c in json.load(open('/home/claude/results/notebook.ipynb'))['cells'] if c['cell_type']=='code']
s=[s for s in S_ if "'everything, unmirrored':UN" in s and 'KEY.index' in s and 'nb_=json' not in s and 'S_=' not in s][-1]; s=s[:s.index('yr=1970+')]
bad=s[s.index("nxt=np.full(len(R),-1); order={}"):s.index("import collections")]; s=s.replace(bad,"nxt=np.full(len(R),-1)\n").replace("U='/home/claude/data/upper'","U='"+U4+"'")
g={}; exec(s,g); R,nxt=g['R'],g['nxt']; np.savez(D+'/storm_features_sealed.npz',R=R,H=g['H'],W=g['W'],nxt=nxt); t=np.load(U4+'/t.npy')
prv=np.full(len(R),-1); prv[nxt[nxt>=0]]=np.nonzero(nxt>=0)[0]; tid=np.arange(len(R))
for i in np.argsort(R[:,1],kind='stable'):
    if prv[i]>=0: tid[i]=tid[prv[i]]
b='/home/claude/bundle/nachfuehrung-20261227/sealed_lows.csv'
with open(b,'w') as f:
    f.write('time,hemisphere,storm,lon,lat_northern_sense\n')
    for i in np.lexsort((R[:,2],R[:,0],R[:,1])): f.write(f"{str(t[int(R[i,1])])[:13]},{'NS'[int(R[i,0])]},{tid[i]},{R[i,2]:.2f},{R[i,3]:.2f}\n")
print('lows',len(R),'storms',len(np.unique(tid)),str(t[0])[:13],str(t[-1])[:13],hashlib.sha256(open(b,'rb').read()).hexdigest())
