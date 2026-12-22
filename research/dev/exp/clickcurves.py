import numpy as np, glob, re
D='<LIGH_BIG>/sealed'
def load(st,t):
    f=sorted(glob.glob(f'{D}/noc_{st}_{t}_p*.npz'),key=lambda x:int(re.search(r'_p(\d+)\.npz',x)[1]))
    if not f: return None
    Z=[np.load(x,allow_pickle=True) for x in f]; print(st,t,len(f),Z[0].files,[Z[0][k].shape for k in Z[0].files][:6])
    return Z
for st in ('grabcut','berkeley'):
    R={}
    for t in ('final_s0','rule'):
        Z=load(st,t); k='iou' if 'iou' in Z[0].files else Z[0].files[0]; n=len(Z); N=sum(len(z[k]) for z in Z); r=np.zeros((N,)+Z[0][k].shape[1:]); 
        for i,z in enumerate(Z): r[i::n]=z[k]
        R[t]=r; m=100*r.mean(0); print('   mean IoU after 1..20:',' '.join(f'{v:.1f}' for v in np.ravel(m)[:20]))
    a,b=R['final_s0'],R['rule']; M=np.maximum.accumulate
    for th in (.8,.85,.9):
        n1,n2=[np.where((x>=th).any(1),(x>=th).argmax(1)+1,20) for x in (a,b)]; f1,f2=[(~(x>=th).any(1)).sum() for x in (a,b)]; d=n1-n2; w=np.argsort(-np.abs(d))[:12]; print(f'   {st} NoC{int(th*100)}: LIGH {n1.mean():.2f} untrained {n2.mean():.2f}; never reached: {f1} {f2}; median {np.median(n1):.0f} {np.median(n2):.0f}; LIGH fewer clicks on {np.mean(d<0):.2f}, more on {np.mean(d>0):.2f}; largest differences', [(int(i),int(n1[i]),int(n2[i])) for i in w])
