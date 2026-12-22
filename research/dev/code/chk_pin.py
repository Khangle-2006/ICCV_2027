import sys; S=sys.argv[1]; sys.path.insert(0,S+'/r5/code'); import numpy as np, pin, collections
I,im,M,_,G=pin.load('train',120); print(len(I),'training images',len(M),'objects', collections.Counter(g.split('/')[0] for g in G)); p=[m.mean() for m,g in zip(M,G) if g[0]=='p']; w=[m.mean() for m,g in zip(M,G) if g[0]=='w']; print('size of parts',np.percentile(p,[10,50,90]).round(3),'wholes',np.percentile(w,[10,50,90]).round(3)); print({x.shape[:2] for x in I[:5]}, M[0].dtype, np.unique(M[0]))
c=[]
for k in range(len(I)):
    P=[M[j] for j in np.flatnonzero(im==k) if G[j][0]=='p']; W=[M[j] for j in np.flatnonzero(im==k) if G[j][0]=='w']
    if P and W: u=np.max(P,0); v=np.max(W,0); c.append((u&v).sum()/max((u|v).sum(),1))
print('union of the parts against the whole: mean IoU',np.mean(c).round(3))
