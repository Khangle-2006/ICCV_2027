"""where the untrained chain beats LIGH on COCO panoptic: by size, by rank of the answer, and how the answers are spread"""
import numpy as np, glob, re
D='<LIGH_BIG>/sealed/'; A=np.load('<LIGH_BIG>/out/bysize_areas.npy'); b=np.digitize(A,[0,.002,.01,.05,.2,1.01])-1
def load(t):
    p=sorted(glob.glob(f'{D}one_cocopan_{t}_p*.npz'),key=lambda x:int(re.search(r'_p(\d+)\.npz',x)[1])); z=[np.load(x) for x in p]; r=np.zeros((len(A),z[0]['R'].shape[1])); G=np.empty(len(A),'U20')
    for q in z: r[q['js']]=q['R']; G[q['js']]=q['group']
    return r*100,G
o,G=load('final_s0'); u,_=load('rule'); img=np.array([g.split('/')[1] for g in G])
print('mean by number of answers  LIGH',o[:,1:7].mean(0).round(1),' untrained',u[:,1:7].mean(0).round(1))
for i in range(5): k=b==i; print(i,k.sum(),'LIGH',o[k,1:7].mean(0).round(1),'untrained',u[k,1:7].mean(0).round(1))
print('tokens: LIGH',o[:,0].mean().round(1),'untrained',u[:,0].mean().round(1))
rng=np.random.default_rng(0); U,ix=np.unique(img,return_inverse=True)
for c in (1,2,3,6):
    d=o[:,c]-u[:,c]; s=np.bincount(ix,d); n=np.bincount(ix).astype(float); j=rng.integers(0,len(U),(2000,len(U))); q=s[j].sum(1)/n[j].sum(1); print('answers',c,'LIGH minus untrained',d.mean().round(2),np.percentile(q,[2.5,97.5]).round(2))
