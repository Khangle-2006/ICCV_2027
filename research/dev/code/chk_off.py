import sys; S=sys.argv[1]; sys.path.insert(0,S+'/r5/code'); import numpy as np, official as of
D=of.load(S,'dev'); a=b=n=0; c=[]
for k,rgb,s,cen in D:
    q=np.clip(np.round(np.nan_to_num(cen)),0,255).astype(int)
    for j in range(len(s)): xy=s[j][q[j,1],q[j,0]]; rc=s[j][q[j,0],q[j,1]]; a+=xy; b+=rc; n+=1; c.append((len(s),s[j].mean()))
print('segments',n,'inside if (x,y)',a,'inside if (row,col)',b)
z=np.load(S+'/r5/off_dev_r3_order_s0+G_s0_p0.npz'); print(len(z['A']),z['A'].mean(0).round(3)); st=z['strict']; im=z['im']; print('per poke mean of the strict IoU',st.mean().round(3)); c=np.array(c)
per=[(len(D[i][2]),st[im==i].mean()) for i in range(len(z['A']))]; per=np.array(per)
for lo,hi in ((1,3),(3,5),(5,8),(8,99)): m=(per[:,0]>=lo)&(per[:,0]<hi); print('segments per image',lo,hi,m.sum(),per[m,1].mean().round(3) if m.any() else '')
e=np.load(S+'/r5/ans_spelke_dev_s0.npz'); print({k:e[k].shape for k in e.files})
