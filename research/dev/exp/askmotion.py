import sys, glob, numpy as np
R='<LIGH_BIG>/sealed/'
f=sorted(glob.glob(R+'ask_motion_test_final_s0_p*.npz')); z=[np.load(q,allow_pickle=True) for q in f]
W={w:np.concatenate([q[w] for q in z])*100 for w in ('cut','half','random','user','set')}; g=np.concatenate([q['group'] for q in z]).astype(str); Y=np.concatenate([q['Y'] for q in z])
u=np.unique(g); m=lambda x: np.array([x[g==c].mean(0) for c in u])
print(len(g),'pokes',len(u),'clips')
for w,x in W.items(): print(w, m(x).mean(0).round(2))
rng=np.random.default_rng(0)
def boot(d): b=d[rng.integers(0,len(d),(2000,len(d)))].mean(1); return d.mean().round(2), np.percentile(b,[2.5,97.5]).round(2)
for a,b in (('cut','random'),('cut','half')):
    for k in (1,3): print(a,'-',b,k,boot(m(W[a]-W[b])[:,k]))
print('chance of yes expected',Y[...,0].mean(0).round(2),'true',Y[...,1].mean(0).round(2))
for lo,hi in ((0,.01),(.01,.3),(.3,.5),(.5,.7),(.7,1.01)):
    s=(Y[...,0]>=lo)&(Y[...,0]<hi); print(lo,hi,s.sum(), Y[...,1][s].mean().round(2) if s.any() else '-')
d=W['cut'][:,1]-W['cut'][:,0]; y=Y[:,0,1]>.5; a=Y[:,0,0]>0
print('first question: asked',a.mean().round(2),'| reply yes',(y&a).mean().round(2),'change of IoU',d[y&a].mean().round(1),'| reply no',(~y&a).mean().round(2),'change',d[~y&a].mean().round(1))
