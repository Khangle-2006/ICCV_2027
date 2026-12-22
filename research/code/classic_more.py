"""Otsu's stop of the untrained chain as an answer on the sets outside the domain: against the tuned threshold and LIGH (three seeds), one poke; mean over objects, paired 95 % intervals over images (DAVIS: clips).
usage: classic_more.py S CLASSICDIR CHAINDIR classic.json       adds the sets to the file of classic_sum.py"""
import sys, glob, json, numpy as np; S, cd, hd, out = sys.argv[1:5]; J = json.load(open(out))
def load(d, stem):
    F = [np.load(f, allow_pickle=True) for f in sorted(glob.glob(f'{d}/{stem}_p*.npz'))]; assert F, (d, stem); z = {k: np.concatenate([f[k] for f in F]) for k in ('idx', 'im', 'group', 'U')}; o = z['idx'].argsort(); return {k: v[o] for k, v in z.items()}
for st in ('davis345', 'grabcut', 'berkeley', 'sbd', 'pin_val', 'cocopan'):
    R = dict(otsu=load(cd, f'chain_{st}_otsu'), level=load(hd, f'chain_{st}_growth')); L = [load(hd, f'chain_{st}_final_s{s}') for s in (0, 1, 2)]; g = L[0]['group'].astype(str)
    for z in (*R.values(), *L): assert np.array_equal(z['idx'], L[0]['idx']), st
    if st == 'davis345': g = np.load(S + '/r5/rev/evalcode/davis345_match.npz')['clip'].astype(str)
    for kind in ('part', 'whole') if st == 'pin_val' else ('',):
        s = np.array([x.startswith(kind) for x in g]); q = np.array([x.split('/')[-1] if kind else x for x in g[s]]); u, i, c = np.unique(q, return_inverse=True, return_counts=True); V = {k: z['U'][s].astype(float) for k, z in R.items()}; V['ligh'] = np.mean([z['U'][s].astype(float) for z in L], 0); e = dict(n=int(s.sum()), mean={k: [float(100 * v.mean())] for k, v in V.items()}, diff={}); r = np.random.default_rng(0).integers(len(u), size=(4000, len(u)))
        for a, b, k in (('ligh', 'otsu', 'otsu'), ('ligh', 'level', 'level'), ('otsu', 'level', 'otsu_level')): d = np.bincount(i, V[a] - V[b]); x = 100 * d[r].sum(1) / c[r].sum(1); e['diff'][k] = [[float(100 * (V[a] - V[b]).mean()), *(float(v) for v in np.percentile(x, [2.5, 97.5]))]]
        J[st + ('.' + kind if kind else '')] = e; f = lambda v: f'{v[0][0]:+.1f} [{v[0][1]:+.1f}, {v[0][2]:+.1f}]'; print(f"{st + ('.' + kind if kind else ''):16s} n {e['n']:5d}/{len(u):4d} | level {e['mean']['level'][0]:.1f} | Otsu {e['mean']['otsu'][0]:.1f} | LIGH {e['mean']['ligh'][0]:.1f} | LIGH - Otsu {f(e['diff']['otsu'])} | LIGH - level {f(e['diff']['level'])}")
json.dump(J, open(out, 'w'), indent=1)
