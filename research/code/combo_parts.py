"""PartImageNet in the table of the third cue, parts and wholes apart. pick_combo.py scored all pokes of PartImageNet together (1,213 parts and 399 wholes), while the prediction of 21/12 01:16 was about parts.
This splits its stored per-poke results by the kind of the poke; means and 95 % intervals over images exactly as in pick_combo.py (pokes weighted equally, images resampled, 2000 draws, seed 0).
usage: combo_parts.py DIR OUT.json MODEL...       DIR/fresh/combo_{MODEL}_pin_val.npz  ->  {MODEL: {part: {val, diff}, whole: {val, diff}}}"""
import sys, json, numpy as np; d, out = sys.argv[1:3]; J = {}
PAIRS = (('ours combined', 'cheap'), ('ours combined', 'growth combined'), ('ours combined', 'dec combined'), ('ours combined', 'oursJ combined'), ('ours combined', 'own'), ('growth combined', 'cheap'), ('otsu combined', 'cheap'), ('ours combined', 'otsu combined'), ('dec combined', 'cheap'), ('ours alone', 'cheap'))
for m in sys.argv[3:]:
    z = np.load(f'{d}/fresh/combo_{m}_pin_val.npz', allow_pickle=True); g = z['group'].astype(str); U0 = {k[2:]: z[k].astype(float) for k in z.files if k.startswith('U ')}; J[m] = {}
    for kind in ('part', 'whole'):
        s = np.char.startswith(g, kind + '/'); n = int(s.sum()); u, i = np.unique(g[s], return_inverse=True); w = np.full(n, 1 / n); U = {k: v[:, s] for k, v in U0.items()}
        mean = lambda v: float(100 * (w * v).sum()); r = np.random.default_rng(0).integers(len(u), size=(2000, len(u)))
        def ci(a, b): x = U[a].mean(0) - U[b].mean(0); p, q = np.bincount(i, w * x, len(u)), np.bincount(i, w, len(u)); t = p[r].sum(1) / q[r].sum(1); return [mean(x), *(float(v) for v in np.percentile(100 * t, [2.5, 97.5]))]
        J[m][kind] = dict(n=n, images=len(u), val={k: mean(v.mean(0)) for k, v in U.items()}, diff={f'{a} - {b}': ci(a, b) for a, b in PAIRS if a in U and b in U})
        e = J[m][kind]; print(f'{m:9s} {kind:5s} {n:4d} pokes {len(u):3d} images | cheap {e["val"]["cheap"]:.1f} | ' + ' | '.join(f'{k.split()[0]} {v[0]:+.1f} [{v[1]:+.1f}, {v[2]:+.1f}]' for k, v in e['diff'].items() if k.endswith('- cheap') and 'alone' not in k))
    a = U0['ours combined'].mean(0) - U0['cheap'].mean(0); print(f'{m:9s} both  check: ours combined - cheap {100 * a.mean():+.2f}')
json.dump(J, open(out, 'w'), indent=1)
