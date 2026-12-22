import sys; S=sys.argv[1]; sys.path.insert(0,S+'/r5/code'); import numpy as np, official as of, collections, h5py
f=h5py.File(S+'/data/spelke_bench.h5','r'); k0=sorted(f.keys()); print('fields',{q:(f[k0[0]][q].shape,str(f[k0[0]][q].dtype)) for q in f[k0[0]]}, dict(f.attrs), dict(f[k0[0]].attrs))
D=of.load(S,'dev'); r=[]; 
for i,(k,rgb,s,cen) in enumerate(D):
    c=np.nan_to_num(cen)
    for j in range(len(s)):
        q=np.clip(np.round(c[j]),0,255).astype(int); ys,xs=np.nonzero(s[j]); mean=(xs.mean(),ys.mean()) if len(xs) else (np.nan,)*2; inside=bool(s[j][q[1],q[0]]); swp=bool(s[j][q[0],q[1]]); d=np.hypot(xs-c[j,0],ys-c[j,1]).min() if len(xs) else np.nan; r.append((i,k,j,inside,swp,np.hypot(c[j,0]-mean[0],c[j,1]-mean[1]),np.hypot(c[j,0]-mean[1],c[j,1]-mean[0]),d,s[j].mean()))
print('inside',sum(x[3] for x in r),'of',len(r)); o=[x for x in r if not x[3]]; print('outside: is the stored point the mean of the mask (within 1.5 px)?',sum(x[5]<1.5 for x in o),'| the swapped mean?',sum(x[6]<1.5 and x[5]>=1.5 for x in o),'| distance to the mask',np.percentile([x[7] for x in o],[10,50,90]).round(1))
per=collections.Counter(x[1][:14] for x in o); print(len(per)); print(per.most_common(12)); im=collections.defaultdict(list); [im[x[0]].append(x) for x in r]
print('images where most points are outside', [(i,len(v),sum(q[3] for q in v),sum(q[4] for q in v)) for i,v in im.items() if sum(q[3] for q in v)<.5*len(v)][:20])
