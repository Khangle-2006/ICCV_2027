import numpy as np,glob
S='<WORK>/r5/cpu'; D=[]; H=[]
def load(st,tag,w):
    z=[np.load(x) for x in sorted(glob.glob(f'{S}/ask_{st}_{tag}_p*.npz'))]; i=np.concatenate([q['idx'] for q in z]); r=np.concatenate([q[w] for q in z]); o=np.argsort(i); return i[o],100*r[o]
def ci(d): k=np.random.default_rng(0).integers(0,len(d),(4000,len(d))); return d.mean(0).round(1).tolist(),np.quantile(d[k].mean(1),[.025,.975],axis=0).round(1).tolist()
for st in ('spelke_dev','coco_dev','davis_train'):
    j,b=load(st,'pool','pool') if glob.glob(f'{S}/ask_{st}_pool_p*.npz') else (None,None)
    if j is None: continue
    i,a=load(st,'hull','cut'); _,h=load(st,'hull','half'); u=np.isin(i,j); assert (i[u]==j).all(); a,h=a[u],h[u]; D.append(b-a); H.append(b-h); print(st,len(b),'trusted look',a.mean(0).round(1),'all looks',b.mean(0).round(1),'halving',h.mean(0).round(1),'| all - trusted',ci(b-a))
print('all sets: all - trusted',ci(np.concatenate(D)),'| all - halving',ci(np.concatenate(H)))
