"""Where do the decision rules differ? Pokes whose belief has two separate peaks (belief mass of at least m each, sizes at least a factor f apart).
usage: twopeaks.py dev_file.pt"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import numpy as np, torch; from decide import rules, belief
D = torch.load(sys.argv[1], map_location='cpu', weights_only=False); A = {}
for st, d in D.items():
    ks = d['ks'].numpy()[0]; q = torch.sigmoid(d['q'].float()).numpy()[:, 0]; I = d['iou'].numpy()[:, 0, 0]; g = np.arange(len(q)); r = rules(q, ks); w = belief(q, ks); ls = np.log(ks.astype(float)); a = w.argmax(1)
    near = np.abs(ls[None] - ls[a][:, None]) < np.log(1.6); m1 = (w * near).sum(1); w2 = np.where(np.abs(ls[None] - ls[a][:, None]) > np.log(2.5), w, 0); b = w2.argmax(1); m2 = (w * (np.abs(ls[None] - ls[b][:, None]) < np.log(1.6))).sum(1)
    for nm, s in (('all', np.ones(len(q), bool)), ('second peak > .2', m2 > .2), ('second peak > .3', m2 > .3)): A.setdefault(nm, {})[st] = (s.mean(), {k: I[g, v][s].mean() for k, v in r.items()}, I.max(1)[s].mean(), int(s.sum()))
for nm, o in A.items():
    print(f'-- {nm}:', '  '.join(f'{st} {v[0]:.2f} ({v[3]})' for st, v in o.items()))
    for k in next(iter(o.values()))[1]: print(f'   {k:30s}', ' '.join(f'{100 * v[1][k]:6.1f}' for v in o.values()))
    print(f'   {"best stop (oracle)":30s}', ' '.join(f'{100 * v[2]:6.1f}' for v in o.values()))
