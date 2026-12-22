"""the halving control was scored in 32 bit, our questions on SpelkeBench in 16 bit: how many objects start from another answer?"""
import numpy as np, glob, re
D='<LIGH_BIG>/sealed/'
def parts(p):
    f={int(re.search(r'_p(\d+)\.npz$',x)[1]):x for x in glob.glob(D+p+'_p*.npz')}; n=len(f); z=[np.load(f[i],allow_pickle=True) for i in range(n)]; o={}
    for k in z[0].files:
        a=np.empty((sum(len(q[k]) for q in z),)+z[0][k].shape[1:],np.result_type(*[q[k] for q in z]))
        for i,q in enumerate(z): a[i::n]=q[k]
        o[k]=a
    return o
a,b=parts('ask_spelke_final_s0'),parts('ask_spelke_final_s0_mid'); d=a['cut'][:,0]-b['mid'][:,0]
print('objects',len(d),'same order',np.array_equal(a['idx'],b['idx']),'start differs by more than .02:',int((abs(d)>.02).sum()),'mean start',a['cut'][:,0].mean(),b['mid'][:,0].mean()); print('largest',np.sort(abs(d))[-8:].round(3))
same=abs(d)<=.02
for w,r in (('ours',a['cut']),('half',a['half']),('mid',b['mid']),('random',a['random'])): print(f'{w:7s} all',(100*r.mean(0)).round(2),'same start',(100*r[same].mean(0)).round(2))
g=a['group'].astype(str); U,ix=np.unique(g,return_inverse=True); rng=np.random.default_rng(0)
for k in (1,2,3):
    x=100*(a['cut'][:,k]-b['mid'][:,k]); s=np.bincount(ix,x); c=np.bincount(ix).astype(float); j=rng.integers(0,len(U),(2000,len(U))); q=s[j].sum(1)/c[j].sum(1); print('after',k,'ours - mid',x.mean().round(2),np.percentile(q,[2.5,97.5]).round(2))
c=parts('ask_davis345_final_s0_mid'); print('davis mid',(100*c['mid'].mean(0)).round(2))
