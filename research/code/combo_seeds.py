"""Seed-inclusive intervals for the 45 cases of the third cue (written down in research/PREREG.md, 22/12/2026 05:38).
Reads only the stored per-poke results of pick_combo.py (combo_{MODEL}_{SET}.npz); no network is run and no test set is scored again.
Each of 2,000 draws takes the three seeds of LIGH (and of the mask decoder) again with replacement, then the images (clips for FBMS,
held-out motion and DAVIS-345) as pick_combo.py does; SpelkeBench by its official mIoU per image, PartImageNet on its parts alone as in
combo_parts.py. Check first: with the seeds averaged and the draws of pick_combo.py, the intervals printed before must come out again.
usage: combo_seeds.py COMBODIR SUM.json OUT.json     COMBODIR holds combo_*.npz (first cases) and fresh/combo_*.npz (fresh cases)"""
import sys, json, numpy as np
d, sumf, out = sys.argv[1:4]; B = 2000
C = json.load(open(sumf))['cells']; PAIRS = (('ours combined', 'cheap'), ('dec combined', 'cheap'), ('ours combined', 'dec combined'))


def cell(m, st, fresh):
    z = np.load(f'{d}/{"fresh/" if fresh else ""}combo_{m}_{st}.npz', allow_pickle=True); g = z['group'].astype(str)
    if st == 'spelke_all':                                                 # official mIoU per image: one value per image, images weighted equally
        V = {k[2:]: z[k][..., 1].astype(float) for k in z.files if k.startswith('O ')}; G = V['cheap'].shape[1]; i = np.arange(G); w = np.full(G, 1 / G); key = np.arange(G).astype(str)
    else:
        s = np.char.startswith(g, 'part/') if st == 'pin_val' else np.ones(len(g), bool)
        V = {k[2:]: z[k][:, s].astype(float) for k in z.files if k.startswith('U ')}; key, i = np.unique(g[s], return_inverse=True)
        w = np.full(int(s.sum()), 1 / s.sum()) if st == 'pin_val' else z['w'][s].astype(float); G = len(key)
    W = np.bincount(i, w, G)
    return dict(V={k: np.stack([np.bincount(i, w * q, G) for q in v]) for k, v in V.items()}, W=W, G=G, key=key)   # per seed and group: weighted sums


def stat(c, a, b, sd, pick):
    """sd: (B, 3) seeds drawn, or None for the seeds averaged; pick: (B, G) groups drawn -> (B,) differences in points"""
    def side(k):
        v = c['V'][k]
        if len(v) == 1 or sd is None: return np.broadcast_to(v.mean(0), (len(pick), c['G']))
        return v[sd].mean(1)
    x = side(a) - side(b); return 100 * np.take_along_axis(x, pick, 1).sum(1) / c['W'][pick].sum(1)


R, cells = {}, {}
for k, v in C.items():
    m, st = k.split('|'); cells[k] = cell(m, st, v['fresh'])
    c = cells[k]; ref = v['diff']['ours combined - cheap']
    pick = np.random.default_rng(0).integers(c['G'], size=(B, c['G']))     # the draws of pick_combo.py / combo_parts.py
    t = stat(c, 'ours combined', 'cheap', None, pick); old = [float(np.percentile(t, 2.5)), float(np.percentile(t, 97.5))]
    full = 100 * (c['V']['ours combined'].mean(0).sum() - c['V']['cheap'].mean(0).sum()) / c['W'].sum()
    assert abs(full - ref[0]) < 0.051 and abs(old[0] - ref[1]) < 0.051 and abs(old[1] - ref[2]) < 0.051, (k, full, old, ref)
    r = np.random.default_rng(1); sd, pick = r.integers(3, size=(B, 3)), r.integers(c['G'], size=(B, c['G']))
    R[k] = dict(fresh=v['fresh'], **{f'{a} - {b}': [float(100 * (c['V'][a].mean(0).sum() - c['V'][b].mean(0).sum()) / c['W'].sum()),
                                                    *(float(q) for q in np.percentile(stat(c, a, b, sd, pick), [2.5, 97.5]))] for a, b in PAIRS},
                image_only=[ref[1], ref[2]])
print('check passed: seeds averaged, the stored intervals of all', len(C), 'cases come out again')
# means over groups of cases: seeds drawn once for all cases, images drawn once per set and shared by the systems (same images, same points)
S = {}
for name, pk in (('all', lambda v: True), ('fresh', lambda v: v['fresh']), ('first', lambda v: not v['fresh'])):
    ks = [k for k, v in C.items() if pk(v)]; r = np.random.default_rng(2); sd = r.integers(3, size=(B, 3)); sets = sorted({k.split('|')[1] for k in ks}); P = {}
    for st in sets:
        kk = [k for k in ks if k.split('|')[1] == st]; G = cells[kk[0]]['G']
        assert all(np.array_equal(cells[q]['key'], cells[kk[0]]['key']) for q in kk), st
        P[st] = r.integers(G, size=(B, G))
    S[name] = {}
    for a, b in PAIRS:
        t = np.mean([stat(cells[k], a, b, sd, P[k.split('|')[1]]) for k in ks], 0); mu = float(np.mean([R[k][f'{a} - {b}'][0] for k in ks]))
        S[name][f'{a} - {b}'] = dict(mean=mu, lo=float(np.percentile(t, 2.5)), hi=float(np.percentile(t, 97.5)), n=len(ks),
                                    clear=int(sum(R[k][f'{a} - {b}'][1] > 0 for k in ks)), harm=int(sum(R[k][f'{a} - {b}'][2] < 0 for k in ks)),
                                    clear_images=int(sum(C[k]['diff'][f'{a} - {b}'][1] > 0 for k in ks)) if all(f'{a} - {b}' in C[k]['diff'] for k in ks) else None)
    print(f'{name:6s}', ' | '.join(f"{p}: {e['mean']:+.2f} [{e['lo']:+.2f}, {e['hi']:+.2f}], interval above 0 in {e['clear']} of {e['n']} (images only: {e['clear_images']}), below 0 in {e['harm']}" for p, e in S[name].items()))
for k, v in R.items():
    e = v['ours combined - cheap']; print(f"{k:22s} {'fresh' if v['fresh'] else 'first'} ours-cheap {e[0]:+5.1f} seeds+images [{e[1]:+5.1f}, {e[2]:+5.1f}] images [{v['image_only'][0]:+5.1f}, {v['image_only'][1]:+5.1f}]" + ('   <- no longer clear' if v['image_only'][0] > 0 >= e[1] else ''))
json.dump(dict(cells=R, summary=S), open(out, 'w'), indent=1)
