import sys,time; S=sys.argv[1]; sys.path.insert(0,S+'/r5/code'); import numpy as np, cocopan, sets5; t=time.time(); I,im,M,_,G=cocopan.load(S,60); print(len(I),'images',len(M),'segments',time.time()-t,'s; per image',len(M)/len(I),'things',np.mean([g[0]=='t' for g in G]).round(3)); a=[M[j].mean() for j in range(len(M))]; print('share of the image',np.percentile(a,[5,25,50,75,95]).round(4),'empty',sum(x==0 for x in a)); c=[]
t=time.time()
for j in range(len(M)): m=M[j]; y,x,p=sets5.Clicker(m).next(np.zeros(m.shape,bool)); c.append(m[y,x]==1 and p)
print('click inside',np.mean(c),'ms per click',1000*(time.time()-t)/len(M))
