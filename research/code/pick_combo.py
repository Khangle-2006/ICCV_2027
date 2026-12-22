"""Who sets the stop, part two: is there anything in our belief that the segmenter's own cues do not hold?  Q: the confidence of the system in a mask, A: area of the mask, X: a second opinion on the mask
 cheap      Q A^g                        one exponent per system
 ours       V Q^a A^g                    V: expected IoU of the mask under the belief learned from motion (Eq. 6)
 oursJ, growth, dec, otsu    J Q^a A^g   J: overlap of the mask with the plain answer of ours / of the untrained chain / of the mask decoder trained on the same videos / of the untrained chain cut by Otsu's rule
The exponents are fixed on the three development sets (mean IoU of the sets; drawn masks; seed 0) on one grid for all; then every rule is applied once to the test sets with all seeds.
usage: pick_combo.py S DEVDIR TESTDIR OUTDIR MODEL SEEDS DEVSETS TESTSETS      SEEDS 0,1,2 (checkpoints final_sN and dec_sN; dec only as far as there are files)
-> OUTDIR/combo_{MODEL}.json and, for later intervals over seeds and images, OUTDIR/combo_{MODEL}_{SET}.npz: IoU per poke (rule x seed x poke), official AR / mIoU per image (rule x seed x image x 2)"""
import sys, os, glob, json, numpy as np; S, dev, test, out, m = sys.argv[1:6]; SEEDS = [int(x) for x in sys.argv[6].split(',')]; DEV, TEST = (a.split(',') for a in sys.argv[7:9]); AL, GA = np.round(np.arange(0, 2.001, .1), 2), np.round(np.arange(-.5, 2.001, .1), 2); GC = np.round(np.arange(-.5, 3.001, .05), 2); os.makedirs(out, exist_ok=True)
def npz(d, stem, keys): F = [np.load(f, allow_pickle=True) for f in sorted(glob.glob(f'{d}/{stem}.npz'))]; return {k: np.concatenate([f[k] for f in F]) for k in keys} if F else None
OP = {'ours': ('final_s{}', 'V'), 'oursJ': ('final_s{}', 'J'), 'growth': ('growth', 'J'), 'dec': ('dec_s{}', 'J'), 'otsu': ('otsu', 'J')}


def load(d, st, seeds):
    p = npz(d, f'prop_{st}_{m}_p*', ('idx', 'U', 'Q', 'A', 'group', 'im')); o = p['idx'].argsort(); p = {k: v[o] for k, v in p.items()}; K = 3 if p['U'].shape[1] == 4 else 10; g = p['group'].astype(str)
    if st == 'davis345': g = np.load(S + '/r5/rev/evalcode/davis345_match.npz')['clip'].astype(str)
    u, i, c = np.unique(g, return_inverse=True, return_counts=True); n = len(g); w = 1 / c[i] / len(u) if st.startswith(('fbms', 'motion')) else np.full(n, 1 / n); X = {}
    for name, (tag, key) in OP.items():
        X[name] = []
        for s in seeds if '{}' in tag else seeds[:1]:
            v = npz(d, f'value_{st}_{m}_{tag.format(s)}', ('idx', key))
            if v is not None: q = v['idx'].argsort(); assert np.array_equal(v['idx'][q], p['idx']), (st, tag, s); X[name].append(np.log(v[key][q][:, :K].astype(float).clip(1e-6)))
    return dict(U=p['U'][:, :K].astype(float), Q=np.log(p['Q'][:, :K].astype(float).clip(1e-6, 1)), A=np.log(p['A'][:, :K].astype(float).clip(1e-6, 1)), X=X, w=w, i=i, n=len(u), im=p['im'], idx=p['idx'], g=g)


def iou(x, sc): return x['U'][np.arange(len(sc)), sc.argmax(1)]
def mean(x, v): return float(100 * (x['w'] * v).sum())
FIX = os.environ.get('EXPO'); D = {} if FIX else {st: load(dev, st, (0,)) for st in DEV}; E = {k: tuple(v) for k, v in json.load(open(FIX))['exponents'].items()} if FIX else {}        # EXPO: take the exponents from the file of another run, unchanged
if not FIX: cv = np.array([[mean(x, iou(x, x['Q'] + g * x['A'])) for g in GC] for x in D.values()]).mean(0); E['cheap'] = (1., float(GC[cv.argmax()]), float(cv.max()))
for name in (() if FIX else OP):
    if not all(x['X'][name] for x in D.values()): print(m, name, 'no development values'); continue
    t = np.array([[[mean(x, iou(x, x['X'][name][0] + a * x['Q'] + g * x['A'])) for g in GA] for a in AL] for x in D.values()]).mean(0); k = np.unravel_index(t.argmax(), t.shape); E[name] = (float(AL[k[0]]), float(GA[k[1]]), float(t.max()), float(t[0, GA.tolist().index(0.)]))
print(m, 'exponents (a, g), development mean:', {k: v for k, v in E.items()}); J = dict(exponents=E, test={})
for st in TEST:
    x = load(test, st, SEEDS); R = {'own': [x['Q']], 'largest': [x['A']], 'cheap': [x['Q'] + E['cheap'][1] * x['A']], 'best': [x['U']]}
    for name in OP:
        if x['X'][name]: R[name + ' alone'] = x['X'][name]
        if x['X'][name] and name in E: R[name + ' combined'] = [v + E[name][0] * x['Q'] + E[name][1] * x['A'] for v in x['X'][name]]
    C = {k: [c.argmax(1) for c in v] for k, v in R.items()}; U = {k: np.stack([x['U'][np.arange(len(c)), c] for c in v]) for k, v in C.items()}; e = {k: dict(mean=mean(x, v.mean(0)), seeds=[mean(x, q) for q in v]) for k, v in U.items()}; O = {}
    if st.startswith('spelke_all'):
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import official as of; f = npz(test, f'prop_{st}_{m}_p*', ('idx', 'F', 'im')); o = f['idx'].argsort(); F, im = f['F'][o], f['im'][o]; G = [d[2] for d in of.load(S, 'all')]; O = {k: np.zeros((len(v), len(G), 2)) for k, v in C.items()}
        for j in range(len(G)):
            i = np.flatnonzero(im == j); M = np.unpackbits(F[i], axis=-1).astype(bool); memo = {}
            for k, v in C.items():
                for q, c in enumerate(v):
                    t = tuple(c[i])
                    if t not in memo: memo[t] = of.scores(M[np.arange(len(i)), c[i]], G[j])[0][:2]
                    O[k][q, j] = memo[t]
        for k, v in O.items(): e[k]['official'] = [float(z) for z in 100 * v.mean((0, 1))]
    r = np.random.default_rng(0).integers(x['n'], size=(2000, x['n']))
    def ci(a, b): d = U[a].mean(0) - U[b].mean(0); p, q = np.bincount(x['i'], x['w'] * d, x['n']), np.bincount(x['i'], x['w'], x['n']); z = p[r].sum(1) / q[r].sum(1); return [mean(x, d), *(float(t) for t in np.percentile(100 * z, [2.5, 97.5]))]
    pairs = [(a, b) for a, b in (('ours combined', 'cheap'), ('ours combined', 'growth combined'), ('ours combined', 'dec combined'), ('ours combined', 'oursJ combined'), ('ours combined', 'own'), ('growth combined', 'cheap'), ('otsu combined', 'cheap'), ('ours combined', 'otsu combined'), ('dec combined', 'cheap'), ('ours alone', 'cheap')) if a in U and b in U]; e['diff'] = {f'{a} - {b}': ci(a, b) for a, b in pairs}
    if O: rr = np.random.default_rng(0).integers(len(G), size=(2000, len(G))); e['official_diff'] = {f'{a} - {b}': [[float(100 * d[:, y].mean()), *(float(t) for t in np.percentile(100 * d[:, y][rr].mean(1), [2.5, 97.5]))] for y in (0, 1)] for a, b in pairs for d in (O[a].mean(0) - O[b].mean(0),)}
    J['test'][st] = e; np.savez_compressed(f'{out}/combo_{m}_{st}.npz', group=x['g'], im=x['im'], w=x['w'], **{'U ' + k: v.astype(np.float32) for k, v in U.items()}, **{'O ' + k: v.astype(np.float32) for k, v in O.items()})
    print(f'{st:12s}', ' | '.join(f'{k} ' + (f'{v["official"][0]:.1f}/{v["official"][1]:.1f}' if 'official' in v else f'{v["mean"]:.1f}') for k, v in e.items() if isinstance(v, dict) and 'mean' in v)); print(' ' * 13 + ' | '.join(f'{k} ' + (' / '.join(f'{v[0]:+.1f} [{v[1]:+.1f}, {v[2]:+.1f}]' for v in (e['official_diff'][k] if O else [e['diff'][k]]))) for k in e['diff']), flush=True)
json.dump(J, open(f'{out}/combo_{m}{"_fixed" if FIX else ""}.json', 'w'), indent=1)
