"""Who sets the stop, part three: the score head of the segmenter, fitted again to our labels of motion (sam_refit.py), against the stop of LIGH.
The same training signal without our method: if the re-fitted score chooses as well as our belief, what LIGH lends is the signal, not the method.
 own        Q                  the segmenter's own confidence
 cheap      Q A^g              its two cues (exponent from pick_combo.py)
 refit      Q'                 the re-fitted score; the kind (rule / head / wide) with the best mean on the development sets, three training seeds
 refitcues  Q' A^g             one exponent, set on the development sets
 ours       V Q^a A^g          our stop as a third cue (exponents from pick_combo.py)
 oursrefit  V Q'^a A^g         our stop next to the re-fitted score, two exponents set on the development sets (seed s of LIGH with seed s of the fit)
usage: refit_combo.py S DEVDIR TESTDIR REFIT.npz MODEL COMBO.json OUT.json DEVSETS [TESTSETS]       without TESTSETS only the development sets are scored
-> OUT.json: kind, exponents, development means, per test set means over seeds, official AR / mIoU on SpelkeBench, differences with 95 % intervals over images (clips)"""
import sys, os, glob, json, itertools, numpy as np
S, dev, test, rf, m, cj, out = sys.argv[1:8]; DEV = sys.argv[8].split(','); TEST = sys.argv[9].split(',') if len(sys.argv) > 9 else []
SEEDS = (0, 1, 2); AL, GA, GC = np.round(np.arange(0, 2.001, .1), 2), np.round(np.arange(-.5, 2.001, .1), 2), np.round(np.arange(-.5, 3.001, .05), 2)
Z = np.load(rf, allow_pickle=True); RJ = json.load(open(rf[:-4] + '.json')); E0 = json.load(open(cj))['exponents']
KIND = max(RJ['best'], key=lambda k: np.mean(list(RJ['dev'][RJ['best'][k]].values())))       # rule, head or wide: the best on the development sets
def npz(d, stem, keys): F = [np.load(f, allow_pickle=True) for f in sorted(glob.glob(f'{d}/{stem}.npz'))]; return {k: np.concatenate([f[k] for f in F]) for k in keys} if F else None


def load(d, st, seeds):
    p = npz(d, f'prop_{st}_{m}_p*', ('idx', 'U', 'Q', 'A', 'group', 'im')); o = p['idx'].argsort(); p = {k: v[o] for k, v in p.items()}; K = 3; g = p['group'].astype(str); n = len(g)
    if st == 'davis345': g = np.load(S + '/r5/rev/evalcode/davis345_match.npz')['clip'].astype(str)
    ti = Z[f'{st}/idx']; q = ti.argsort(); assert np.array_equal(ti[q], p['idx']), (st, 'pokes differ')
    # the stored masks are ordered by Q, the tokens are not; the second pass of SAM 2.1 gives scores and areas that differ slightly (median 2e-4), so the masks are matched by score and area together
    tq, ta = Z[f'{st}/Q'][q].astype(float), np.log(Z[f'{st}/A'][q].astype(float).clip(1e-6)); pa = np.log(p['A'][:, :K].astype(float).clip(1e-6)); r = np.arange(n)[:, None]
    P = np.array(list(itertools.permutations(range(K)))); cost = np.stack([np.abs(tq[:, a] - p['Q'][:, :K]).sum(1) + np.abs(ta[:, a] - pa).sum(1) for a in P], 1); perm = P[cost.argmin(1)]; c2 = np.sort(cost, 1)
    bad = (np.abs(tq[r, perm] - p['Q'][:, :K]).max(1) >= .05) | (np.abs(ta[r, perm] - pa).max(1) >= .15); amb = (c2[:, 0] > .5 * c2[:, 1]) & (c2[:, 0] > .01)
    assert bad.mean() <= .01, (st, 'masks differ', int(bad.sum()))          # PREREG 22/12/2026: at most 1 % of the pokes of a set beyond the tolerance (small masks of SAM 2.1's second pass)
    (bad.any() or amb.any()) and print(f'{st}: {bad.sum()} pokes beyond the tolerance of the match, {amb.sum()} ambiguous (two near-equal masks); the best match is kept', flush=True)
    F = [np.log(np.asarray(z, float)[q][r, perm].clip(1e-3)) for z in Z[f'{st}/{KIND}']]
    V = []
    for s in seeds:
        v = npz(d, f'value_{st}_{m}_final_s{s}', ('idx', 'V')); qq = v['idx'].argsort(); assert np.array_equal(v['idx'][qq], p['idx']), (st, s); V.append(np.log(v['V'][qq][:, :K].astype(float).clip(1e-6)))
    k = np.char.startswith(g, 'part/') if st == 'pin_val' else np.ones(n, bool)       # PartImageNet: its parts alone, as in the table of the third cue
    g = g[k]; u, i, c = np.unique(g, return_inverse=True, return_counts=True); w = 1 / c[i] / len(u) if st.startswith(('fbms', 'motion')) else np.full(len(g), 1 / len(g))
    return dict(U=p['U'][k, :K].astype(float), Q=np.log(p['Q'][k, :K].astype(float).clip(1e-6, 1)), A=np.log(p['A'][k, :K].astype(float).clip(1e-6, 1)), F=[f[k] for f in F], V=[v[k] for v in V], w=w, i=i, n=len(u), im=p['im'][k], idx=p['idx'][k], g=g)


def iou(x, sc): return x['U'][np.arange(len(sc)), sc.argmax(1)]
def mean(x, v): return float(100 * (x['w'] * v).sum())
Dx = {st: load(dev, st, (0,)) for st in DEV}; E = {'cheap': (1., E0['cheap'][1]), 'ours': (E0['ours'][0], E0['ours'][1])}
cv = np.array([[mean(x, iou(x, x['F'][0] + g * x['A'])) for g in GC] for x in Dx.values()]).mean(0); E['refitcues'] = (1., float(GC[cv.argmax()]))
t = np.array([[[mean(x, iou(x, x['V'][0] + a * x['F'][0] + g * x['A'])) for g in GA] for a in AL] for x in Dx.values()]).mean(0); k = np.unravel_index(t.argmax(), t.shape); E['oursrefit'] = (float(AL[k[0]]), float(GA[k[1]]))
def rules(x):
    return {'own': [x['Q']], 'cheap': [x['Q'] + E['cheap'][1] * x['A']], 'refit': x['F'], 'refitcues': [f + E['refitcues'][1] * x['A'] for f in x['F']], 'ours alone': x['V'],
            'ours': [v + E['ours'][0] * x['Q'] + E['ours'][1] * x['A'] for v in x['V']], 'oursrefit': [v + E['oursrefit'][0] * f + E['oursrefit'][1] * x['A'] for v, f in zip(x['V'], x['F'])], 'best': [x['U']]}
DV = {st: {k: mean(x, np.mean([iou(x, c) for c in v], 0)) for k, v in rules(x).items()} for st, x in Dx.items()}
print(m, 'kind', KIND, '| exponents', E); print('development (seed 0):', ' | '.join(f'{k} ' + ' '.join(f'{DV[st][k]:.1f}' for st in DEV) + f' = {np.mean([DV[st][k] for st in DEV]):.1f}' for k in DV[DEV[0]]))
J = dict(model=m, kind=KIND, exponents=E, dev=DV, test={})
for st in TEST:
    x = load(test, st, SEEDS); C = {k: [c.argmax(1) for c in v] for k, v in rules(x).items()}; U = {k: np.stack([x['U'][np.arange(len(c)), c] for c in v]) for k, v in C.items()}; e = {k: dict(mean=mean(x, v.mean(0)), seeds=[mean(x, q) for q in v]) for k, v in U.items()}; O = {}
    if st.startswith('spelke_all'):
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import official as of; f = npz(test, f'prop_{st}_{m}_p*', ('idx', 'F', 'im')); o = f['idx'].argsort(); Fm, im = f['F'][o], f['im'][o]; G = [d[2] for d in of.load(S, 'all')]; O = {k: np.zeros((len(v), len(G), 2)) for k, v in C.items()}
        for j in range(len(G)):
            i = np.flatnonzero(im == j); M = np.unpackbits(Fm[i], axis=-1).astype(bool); memo = {}
            for k, v in C.items():
                for q, c in enumerate(v):
                    tt = tuple(c[i])
                    if tt not in memo: memo[tt] = of.scores(M[np.arange(len(i)), c[i]], G[j])[0][:2]
                    O[k][q, j] = memo[tt]
        for k, v in O.items(): e[k]['official'] = [float(z) for z in 100 * v.mean((0, 1))]
    r = np.random.default_rng(0).integers(x['n'], size=(2000, x['n']))
    def ci(a, b): d = U[a].mean(0) - U[b].mean(0); p, q = np.bincount(x['i'], x['w'] * d, x['n']), np.bincount(x['i'], x['w'], x['n']); z = p[r].sum(1) / q[r].sum(1); return [mean(x, d), *(float(v) for v in np.percentile(100 * z, [2.5, 97.5]))]
    pairs = (('refit', 'own'), ('refitcues', 'cheap'), ('ours', 'refitcues'), ('oursrefit', 'refitcues'), ('oursrefit', 'ours'), ('ours alone', 'refit')); e['diff'] = {f'{a} - {b}': ci(a, b) for a, b in pairs}
    if O: rr = np.random.default_rng(0).integers(len(G), size=(2000, len(G))); e['official_diff'] = {f'{a} - {b}': [[float(100 * d[:, y].mean()), *(float(v) for v in np.percentile(100 * d[:, y][rr].mean(1), [2.5, 97.5]))] for y in (0, 1)] for a, b in pairs for d in (O[a].mean(0) - O[b].mean(0),)}
    J['test'][st] = e
    print(f'{st:12s}', ' | '.join(f'{k} ' + (f'{v["official"][0]:.1f}/{v["official"][1]:.1f}' if 'official' in v else f'{v["mean"]:.1f}') for k, v in e.items() if isinstance(v, dict) and 'mean' in v)); print(' ' * 13 + ' | '.join(f'{k} ' + (' / '.join(f'{v[0]:+.1f} [{v[1]:+.1f}, {v[2]:+.1f}]' for v in (e['official_diff'][k] if O else [e['diff'][k]]))) for k in e['diff']), flush=True)
json.dump(J, open(out, 'w'), indent=1)
