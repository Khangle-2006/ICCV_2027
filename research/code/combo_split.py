"""pick_combo.py on SpelkeBench, official measures, apart for the images we developed on and the others.   usage: combo_split.py S DIR OUT.json MODEL...     DIR/combo_{MODEL}_spelke_all.npz (or DIR/fresh/)"""
import sys, os, json, numpy as np; S, d, out = sys.argv[1:4]; z = np.load(S + '/r5/spelke_split.npz', allow_pickle=True); dev = z['dev']; J = {}
for m in sys.argv[4:]:
    f = next(p for p in (f'{d}/combo_{m}_spelke_all.npz', f'{d}/fresh/combo_{m}_spelke_all.npz') if os.path.exists(p)); q = np.load(f, allow_pickle=True); O = {k[2:]: q[k].mean(0) for k in q.files if k.startswith('O ')}; n = len(next(iter(O.values()))); D = np.zeros(n, bool)
    if dev.dtype == bool: D = dev
    else: D[dev.astype(int)] = True
    assert D.sum() == 147 and n == 547, (D.sum(), n)
    for name, s in (('new', ~D), ('dev', D)):
        r = np.random.default_rng(0).integers(s.sum(), size=(4000, s.sum())); e = {k: [float(100 * v[s][:, i].mean()) for i in (0, 1)] for k, v in O.items()}; di = {}
        for a, b in (('ours combined', 'cheap'), ('growth combined', 'cheap'), ('dec combined', 'cheap'), ('ours alone', 'cheap'), ('ours combined', 'growth combined'), ('ours alone', 'own')):
            if a in O and b in O: x = (O[a] - O[b])[s]; di[f'{a} - {b}'] = [[float(100 * x[:, i].mean()), *(float(t) for t in np.percentile(100 * x[:, i][r].mean(1), [2.5, 97.5]))] for i in (0, 1)]
        J[f'{m}|{name}'] = dict(n=int(s.sum()), official=e, diff=di); print(m, name, int(s.sum()), '|', ' | '.join(f'{k} {v[0]:.1f}/{v[1]:.1f}' for k, v in e.items() if k in ('own', 'cheap', 'ours alone', 'ours combined', 'growth combined', 'best')), '|', ' ; '.join(f'{k} ' + ' / '.join(f'{v[0]:+.1f} [{v[1]:+.1f}, {v[2]:+.1f}]' for v in di[k]) for k in ('ours combined - cheap',)))
json.dump(J, open(out, 'w'), indent=1)
