"""Classical stops of the untrained chain against LIGH on the test sets; paired 95 % intervals over images (SpelkeBench) or clips (FBMS, held-out motion), three seeds of LIGH averaged.
usage: classic_sum.py S CLASSICDIR CHAINDIR OUT.json"""
import sys, os, glob, json, numpy as np; S, cd, hd, out = sys.argv[1:5]; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import official as of; RULES = ('level', 'cond', 'gap', 'lgap', 'otsu', 'lotsu'); J = {}
def load(d, stem):
    F = [np.load(f, allow_pickle=True) for f in sorted(glob.glob(f'{d}/{stem}_p*.npz'))]; assert F, (d, stem); z = {k: np.concatenate([f[k] for f in F]) for k in ('idx', 'im', 'group', 'U', 'T')}; o = z['idx'].argsort(); return {k: v[o] for k, v in z.items()}
def ci(d, w, seed=0):
    r = np.random.default_rng(seed).integers(len(d), size=(4000, len(d))); x = (d * w)[r].sum(1) / w[r].sum(1); return [float(100 * (d * w).sum() / w.sum()), *(float(v) for v in np.percentile(100 * x, [2.5, 97.5]))]
for st in ('spelke_all', 'fbms_test', 'motion_test'):
    R = {r: load(cd, f'chain_{st}_{r}') for r in RULES}; L = [load(hd, f'chain_{st}_final_s{s}') for s in (0, 1, 2)]; n = len(L[0]['idx']); e = dict(n=n, mean={}, diff={})
    for z in (*R.values(), *L): assert np.array_equal(z['idx'], L[0]['idx']), st
    if st == 'spelke_all':
        G = [d[2] for d in of.load(S, 'all')]; im = L[0]['im'].astype(int)
        def per(z): return np.array([of.scores(np.unpackbits(z['T'][im == j], axis=-1).astype(bool), G[j])[0][:2] for j in range(len(G))], float)
        V = {r: per(z) for r, z in R.items()}; V['ligh'] = np.mean([per(z) for z in L], 0); w = np.ones(len(G))
        for k, v in V.items(): e['mean'][k] = [float(100 * v[:, i].mean()) for i in (0, 1)]; k != 'ligh' and e['diff'].update({k: [ci(V['ligh'][:, i] - v[:, i], w) for i in (0, 1)]})
    else:
        u, i = np.unique(L[0]['group'].astype(str), return_inverse=True); per = lambda x: np.bincount(i, x) / np.bincount(i); V = {r: per(z['U'].astype(float)) for r, z in R.items()}; V['ligh'] = np.mean([per(z['U'].astype(float)) for z in L], 0); w = np.ones(len(u))
        for k, v in V.items(): e['mean'][k] = [float(100 * v.mean())]; k != 'ligh' and e['diff'].update({k: [ci(V['ligh'] - v, w)]})
    J[st] = e; print(st, n, '|', ' | '.join(f'{k} ' + '/'.join(f'{x:.1f}' for x in v) for k, v in e['mean'].items())); print('   LIGH minus', ' | '.join(f'{k} ' + ' / '.join(f'{v[0]:+.1f} [{v[1]:+.1f}, {v[2]:+.1f}]' for v in q) for k, q in e['diff'].items() if k in ('level', 'otsu')), flush=True)
json.dump(J, open(out, 'w'), indent=1)
