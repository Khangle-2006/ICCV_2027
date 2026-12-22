"""How much a smaller longer side (168 pixels) would have gained over the 256 that are used: mean difference of the first answer on the three development sets with a 95 % interval
(images resampled; DAVIS: clips; the three sets apart, then their mean).   detail_ci.py S OUT.json"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import HERE, ROOT, BIG
import sys, os, json, numpy as np; S, out = sys.argv[1:3]; os.environ.setdefault('KK_ROOT', S + '/r3work'); sys.path[:0] = [HERE, HERE]; import looks
g = np.random.default_rng(0); R = {}; B = []; M = []
for st in ('spelke_dev', 'coco_dev', 'davis_train'):
    a, b = (np.load(f'{S}/r5/exp/detail/{st}_cap{c}.npz') for c in (168, 256)); assert np.array_equal(a['im'], b['im']); d = 100 * (a['R'][:, 1] - b['R'][:, 1]); k = a['im']
    if st == 'davis_train': base = looks.base(S, st); grp = np.asarray(base[4]).astype(str); sel = np.sort(np.random.default_rng(3).permutation(len(base[1]))[:len(d)]); assert np.array_equal(np.asarray(base[1])[sel], k); k = grp[sel]; print('DAVIS groups', len(np.unique(k)), k[:3])
    u, i = np.unique(k, return_inverse=True); s, c = np.bincount(i, d), np.bincount(i).astype(float); j = g.integers(0, len(u), (2000, len(u))); B.append(s[j].sum(1) / c[j].sum(1)); M.append(d.mean()); R[st] = [float(d.mean()), *np.percentile(B[-1], [2.5, 97.5]).tolist()]
R['mean'] = [float(np.mean(M)), *np.percentile(np.mean(B, 0), [2.5, 97.5]).tolist()]; print({k: np.round(v, 2).tolist() for k, v in R.items()}); json.dump(R, open(out, 'w'))
