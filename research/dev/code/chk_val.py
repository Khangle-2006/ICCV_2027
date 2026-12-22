import sys; S=sys.argv[1]; import numpy as np, h5py, collections
f=h5py.File(S+'/data/spelke_bench.h5','r'); z=np.load(S+'/r5/spelke_split.npz'); c=collections.Counter(); ex={}
for k,dv in zip(sorted(f.keys()),z['dev']):
    if not dv: continue
    s=f[k]['segment'][:]; cen=f[k]['centroid'][:]; kind=k.split('_')[0]
    for j in range(len(s)):
        u=np.unique(s[j]); t='two values' if len(u)==2 else f'{min(len(u),9)} values'; mx='255' if u.max()>=254 else ('1' if u.max()<=1.001 else 'other'); c[(kind,str(s.dtype),t,mx)]+=1; ex.setdefault((kind,str(s.dtype),t,mx),(k,j,u[:6].tolist(),u[-3:].tolist()))
for k,v in c.most_common(): print(k,v,ex[k])
bad=0;n=0
for k,dv in zip(sorted(f.keys()),z['dev']):
    if not dv: continue
    s=f[k]['segment'][:]; cen=np.clip(np.round(np.nan_to_num(f[k]['centroid'][:])),0,255).astype(int)
    for j in range(len(s)): n+=1; bad+=not (s[j]>s[j].max()*.5)[cen[j,1],cen[j,0]]
print('points outside with the per-segment rule (more than half of its own maximum):',bad,'of',n)
