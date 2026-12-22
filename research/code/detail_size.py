"""COCO practice images (the images of the development set at full size, every thing and piece of stuff; not part of any test): does more detail help on small segments?
First answer by size of the segment when the network sees a longer side of 256 pixels (cap256), the full image (cap0), or 256 pixels times the zoom in closer looks (cap256g1).   usage: detail_size.py S OUT.json"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import HERE, ROOT, BIG
import sys, os, json, numpy as np; S, out = sys.argv[1:3]; sys.path.insert(0, HERE); import cocopan; O = dict(n=0, classes=['below 0.2 %', '0.2 to 1 %', '1 to 5 %', '5 to 20 %', 'above 20 %'])
D=S+'/r5/exp/detail/'; f=D+'cocopan_dev_areas.npy'; z={c:np.load(D+f'one_cocopan_dev_{c}_p0.npz') for c in ('cap256','cap0','cap256g1') if os.path.exists(D+f'one_cocopan_dev_{c}_p0.npz')}; n=len(z['cap256']['js'])
if not os.path.exists(f):
    I,im,M,_,G=cocopan.load(S,10**6,use_dev=True); print('loaded',len(M),'scored',n,len(I)); assert len(M)==n and (G==z['cap256']['group']).all(); cur,a=None,np.zeros(n)
    for j,(k,i) in enumerate(M.key): a[j]=(M.maps[k]==i).mean()
    np.save(f,a)
A=np.load(f); b=np.digitize(A,[0,.002,.01,.05,.2,1.01])-1; g=np.array([q.split('/')[1] for q in z['cap256']['group'].astype(str)]); U,ix=np.unique(g,return_inverse=True); rng=np.random.default_rng(0); J=rng.integers(0,len(U),(2000,len(U)))
O['n'] = np.bincount(b, minlength=5).tolist(); O['mean'] = {c: 100 * float(q['R'][:, 1].mean()) for c, q in z.items()}
for i in range(5):
    k=b==i; [O.setdefault(c, []).append(100 * float(q['R'][k, 1].mean())) for c, q in z.items()]; print(['<0.2','0.2-1','1-5','5-20','>20'][i],'%',k.sum(),{c:(100*q['R'][k,1].mean()).round(1) for c,q in z.items()},'best of 3',{c:(100*q['R'][k,3].mean()).round(1) for c,q in z.items()},'predicted',{c:(100*q['R'][k,-1].mean()).round(1) for c,q in z.items()})
    for c in z:
        if c=='cap256': continue
        d=100*(z[c]['R'][:,1]-z['cap256']['R'][:,1])*k; s=np.bincount(ix,d); m=np.bincount(ix,k).astype(float); q=s[J].sum(1)/m[J].sum(1); e = [float(d[k].mean()), *map(float, np.percentile(q, [2.5, 97.5]))]; O.setdefault('gain ' + c, []).append(e); print('     ', c, 'minus cap256', np.round(e, 2))
json.dump(O, open(out, 'w'), indent=1)
