"""Summary of samlig.py: means and 95 % intervals (groups of objects resampled), seeds averaged.   usage: samlig_sum.py DIR OUT.json TAG[,TAG2..] SET..."""
import sys, glob, json, numpy as np; D, out, tags = sys.argv[1], sys.argv[2], sys.argv[3].split(','); J = {}; NM = ('sam', 'lig3', 'lig4', 'ans', 'ligh', 'best3', 'small', 'middle', 'large')
def get(st, tag):
    F = [np.load(f, allow_pickle=True) for f in sorted(glob.glob(f'{D}/samlig_{st}_{tag}_p*.npz'))]
    if not F: return None
    R = {k: np.concatenate([f[k] for f in F]) for k in F[0].files}; o = R['idx'].argsort(); R = {k: v[o] for k, v in R.items()}; assert len(np.unique(R['idx'])) == len(o) == R['idx'][-1] + 1, (st, tag, len(o), 'parts are missing'); return R
def ci(x, g, n=2000):
    u, i = np.unique(g, return_inverse=True); a, c = np.zeros((len(u), x.shape[1])), np.bincount(i); np.add.at(a, i, x); r = np.random.default_rng(0).integers(len(u), size=(n, len(u))); m = a[r].sum(1) / c[r].sum(1)[:, None]; return [[round(float(v), 2) for v in (p, *q)] for p, q in zip(100 * x.mean(0), 100 * np.quantile(m, (.025, .975), axis=0).T)]
for st in sys.argv[4:]:
    L = [x for x in (get(st, t) for t in tags) if x]
    if not L: continue
    g = L[0]['group']; F = np.mean([x['F'] for x in L], 0); W = {k: np.mean([x[k] for x in L], 0) for k in L[0] if k not in ('F', 'Y', 'idx', 'group')}; Y = np.mean([x['Y'] for x in L], 0); o = dict(n=len(F), seeds=len(L), first={k: v for k, v in zip(NM, ci(F, g))}); o['minus'] = {k: v for k, v in zip(NM, ci(F[:, 1:2] - F, g))}; o['ways'] = {k: ci(v, g) for k, v in W.items()}; o['Y'] = [[round(float(v), 3) for v in r] for r in Y.mean(0)]; o['diff'] = {f'cut-{w}.{k}': ci(W[f'cut.{k}'] - W[f'{w}.{k}'], g) for w in ('half', 'random', 'user') if f'{w}.new' in W for k in ('belief', 'new')}; J[st] = o
    print(f'== {st}: {o["n"]} objects, {o["seeds"]} seeds\n   first: ' + ', '.join(f'{k} {v[0]:.1f}' for k, v in o['first'].items()) + '\n   LIGH chooses among 3, minus: ' + ', '.join(f'{k} {v[0]:+.1f} [{v[1]:+.1f}, {v[2]:+.1f}]' for k, v in o['minus'].items() if k != 'lig3')); [print(f'   {k:16s}', ' '.join(f'{v[0]:.1f}' for v in r)) for k, r in o['ways'].items()]; [print(f'   {k:18s}', ' | '.join(f'{v[0]:+.1f} [{v[1]:+.1f}, {v[2]:+.1f}]' for v in r[1:])) for k, r in o['diff'].items()]; print('   yes believed, true, gain expected', o['Y'])
json.dump(J, open(out, 'w'), indent=1)
