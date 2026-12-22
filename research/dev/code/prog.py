import numpy as np, glob, sys, os, time
for p in sorted(glob.glob('<LIGH_BIG>/data/r4/k400/c*_img.npy')):
    x=np.load(p,mmap_mode='r'); n=len(x); i=np.arange(0,n,8); f=np.array([x[j,128,100:140].any() for j in i]); last=i[np.flatnonzero(f)[-1]] if f.any() else 0; print(os.path.basename(p),n,'filled up to',last,'started',time.strftime('%H:%M:%S',time.localtime(os.stat(p).st_ctime)),'now',time.strftime('%H:%M:%S'))
