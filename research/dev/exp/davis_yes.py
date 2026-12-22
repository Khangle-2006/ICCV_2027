"""DAVIS-345: does 'yes' come more often than the belief says because several things are outlined together (rider with mount)? first question, by clip; areas from the stored masks"""
import sys, glob, numpy as np; S=sys.argv[1]
D='<LIGH_BIG>/sealed/'; Z=[np.load(q) for q in sorted(glob.glob(D+'ask_davis345_final_s0_p*.npz'))]; i=np.concatenate([z['idx'] for z in Z]); o=np.argsort(i); Y=np.concatenate([z['Y'] for z in Z])[o]; R=np.concatenate([z['cut'] for z in Z])[o]; clip=np.load(S+'/r5/rev/evalcode/davis345_match.npz')['clip'].astype(str); C=sorted(set(clip)); print(len(C),C)
comp={'bmx-bumps','bmx-trees','horsejump-high','horsejump-low','kite-surf','kite-walk','motocross-bumps','motocross-jump','motorbike','paragliding','paragliding-launch','scooter-black','scooter-gray','stroller','surf','hockey','tennis','swing','soapbox','cyclist'}
k=np.isin(clip,sorted(comp)); by=lambda s,f: np.mean([f[(clip==c)&s].mean() for c in C if ((clip==c)&s).any()])
for n,s in (('several things outlined together',k),('one thing',~k)): print(f'{n}: {s.sum()} frames, {len(set(clip[s]))} clips | mean over clips: chance {by(s,Y[:,0,0]):.2f} came {by(s,Y[:,0,1]):.2f} | first IoU {100*by(s,R[:,0]):.1f} after one {100*by(s,R[:,1]):.1f}')
print(' '.join(f'{c}{"*" if c in comp else ""}:{Y[clip==c,0,1].mean():.1f}' for c in C))
