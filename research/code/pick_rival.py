"""A cheap rival for "who sets the stop": the system's own confidence times a power of the area of the mask, Q A^g, with one exponent per system that is fixed on development sets (drawn masks), next to our rules on the same masks.
Also, fixed in the same way: V Q^a, and V Q^a A^g (does our belief add anything to the cheap rule?). Nothing here looks at the truth of the set that is scored.
usage: pick_rival.py S DEVDIR TESTDIR OUT.json MODELS DEVSETS TESTSETS     env OFFICIAL=1: AR and mIoU of the benchmark's own programme for spelke_all"""
import sys, os, glob, json, numpy as np; S, dev, test, out = sys.argv[1:5]; MODELS, DEV, TEST = (a.split(',') for a in sys.argv[5:8]); GAM = np.round(np.arange(-.5, 3.001, .05), 2); ALP = np.round(np.arange(0, 4.001, .1), 2)
def npz(d, stem, keys): F = [np.load(f, allow_pickle=True) for f in sorted(glob.glob(f'{d}/{stem}.npz'))]; return {k: np.concatenate([f[k] for f in F]) for k in keys} if F else None
def load(d, st, m, seeds):
    p = npz(d, f'prop_{st}_{m}_p*', ('idx', 'U', 'Q', 'A', 'group'))
    if p is None: return None
    o = p['idx'].argsort(); p = {k: v[o] for k, v in p.items()}; K = 3 if p['U'].shape[1] == 4 else 10; g = p['group'].astype(str)
    if st == 'davis345': g = np.load(S + '/r5/rev/evalcode/davis345_match.npz')['clip'].astype(str)
    u, i, c = np.unique(g, return_inverse=True, return_counts=True); n = len(g); w = 1 / c[i] / len(u) if st.startswith(('fbms', 'motion')) else np.full(n, 1 / n); V = []
    for s in seeds:
        v = npz(d, f'value_{st}_{m}_final_s{s}', ('idx', 'V'))
        if v is not None: q = v['idx'].argsort(); assert np.array_equal(v['idx'][q], p['idx']); V.append(v['V'][q][:, :K].astype(float))
    return dict(U=p['U'][:, :K].astype(float), Q=p['Q'][:, :K].astype(float).clip(1e-6, 1), A=p['A'][:, :K].astype(float).clip(1e-6, 1), V=V, w=w, i=i, n=len(u), im=p['group'])
def pick(x, sc): return sc.argmax(1)
def score(x, c): return float(100 * (x['w'] * x['U'][np.arange(len(c)), c]).sum())
def ci(x, d, B=2000): a, b = np.bincount(x['i'], x['w'] * d, x['n']), np.bincount(x['i'], x['w'], x['n']); r = np.random.default_rng(0).integers(x['n'], size=(B, x['n'])); m = a[r].sum(1) / b[r].sum(1); return [float(100 * (x['w'] * d).sum()), *(float(v) for v in np.percentile(100 * m, [2.5, 97.5]))]
J = {}
for m in MODELS:
    X = {st: load(dev, st, m, (0,)) for st in DEV}; miss = [s for s, x in X.items() if x is None]; X = {s: x for s, x in X.items() if x}
    if not X: print(m, 'no development masks'); continue
    tab = np.array([[score(x, pick(x, np.log(x['Q']) + g * np.log(x['A']))) for g in GAM] for x in X.values()]); g = float(GAM[tab.mean(0).argmax()]); own = {s: score(x, pick(x, x['Q'])) for s, x in X.items()}
    print(f'{m}: development sets {",".join(X)}' + (f' (missing: {",".join(miss)})' if miss else '') + f' | best exponent {g:.2f}: ' + ' '.join(f'{s} {own[s]:.1f}->{tab[k, GAM.tolist().index(g)]:.1f}' for k, s in enumerate(X)) + ' | curve of the mean ' + ' '.join(f'{a:.2f}:{v:.1f}' for a, v in zip(GAM[::10], tab.mean(0)[::10])))
    a = None
    if all(x['V'] for x in X.values()): t2 = np.array([[score(x, pick(x, np.log(x['V'][0].clip(1e-6)) + q * np.log(x['Q']))) for q in ALP] for x in X.values()]); a = float(ALP[t2.mean(0).argmax()]); print(f'   V Q^a: best a {a:.1f}, development mean {t2.mean(0).max():.1f}; V alone {t2.mean(0)[0]:.1f}; V Q {t2.mean(0)[10]:.1f}')
    ab = None
    if a is not None:
        L2, G2 = np.round(np.arange(0, 2.001, .1), 2), np.round(np.arange(-.5, 2.001, .1), 2); t3 = np.array([[[score(x, pick(x, np.log(x['V'][0].clip(1e-6)) + q * np.log(x['Q']) + z * np.log(x['A']))) for z in G2] for q in L2] for x in X.values()]).mean(0); y = np.unravel_index(t3.argmax(), t3.shape); ab = (float(L2[y[0]]), float(G2[y[1]])); print(f'   V Q^a A^g: best a {ab[0]:.1f} g {ab[1]:.1f}, development mean {t3.max():.1f} (Q A^g {tab.mean(0).max():.1f})')
    J[m] = dict(combined=ab, gamma=g, alpha=a, dev={s: dict(own=own[s], rival=float(tab[k, GAM.tolist().index(g)])) for k, s in enumerate(X)}, dev_curve={f'{q:.2f}': float(v) for q, v in zip(GAM, tab.mean(0))}, test={})
    for st in TEST:
        x = load(test, st, m, (0, 1, 2)); n = len(x['U']); k = np.arange(n); U = x['U']; cr = pick(x, np.log(x['Q']) + g * np.log(x['A'])); co = pick(x, x['Q']); cv = [pick(x, v) for v in x['V']]; cb = [pick(x, v * x['Q']) for v in x['V']]; ca = [pick(x, np.log(v.clip(1e-6)) + a * np.log(x['Q'])) for v in x['V']] if a is not None else None; cc = [pick(x, np.log(v.clip(1e-6)) + ab[0] * np.log(x['Q']) + ab[1] * np.log(x['A'])) for v in x['V']] if ab else None
        mean = lambda cs: np.mean([U[k, c] for c in cs], 0); e = dict(own=score(x, co), rival=score(x, cr), belief=float(100 * (x['w'] * mean(cv)).sum()), both=float(100 * (x['w'] * mean(cb)).sum()), best=score(x, U.argmax(1)), best_gamma=float(GAM[np.argmax([score(x, pick(x, np.log(x['Q']) + q * np.log(x['A']))) for q in GAM])]), largest=score(x, x['A'].argmax(1)))
        e['d_belief'] = ci(x, mean(cv) - U[k, cr]); e['d_both'] = ci(x, mean(cb) - U[k, cr]); e['seeds_ahead'] = int(sum(score(x, c) > e['rival'] for c in cv))
        if ca: e['tuned'] = float(100 * (x['w'] * mean(ca)).sum()); e['d_tuned'] = ci(x, mean(ca) - U[k, cr]); e['combined'] = float(100 * (x['w'] * mean(cc)).sum()); e['d_combined'] = ci(x, mean(cc) - U[k, cr]); e['d_combined_own'] = ci(x, mean(cc) - U[k, co]); e['seeds_combined'] = int(sum(score(x, c) > e['rival'] for c in cc))
        if st == 'spelke_all' and os.environ.get('OFFICIAL'):
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import official as of; f = npz(test, f'prop_{st}_{m}_p*', ('idx', 'F', 'im')); o = f['idx'].argsort(); F, im = f['F'][o], f['im'][o]; G = [d[2] for d in of.load(S, 'all')]; ch = {'own': co, 'rival': cr, 'largest': x['A'].argmax(1), **{f'belief#{q}': c for q, c in enumerate(cv)}, **{f'both#{q}': c for q, c in enumerate(cb)}, **({f'tuned#{q}': c for q, c in enumerate(ca)} if ca else {}), **({f'combined#{q}': c for q, c in enumerate(cc)} if cc else {})}; R = {q: np.zeros((len(G), 2)) for q in ch}
            for j in range(len(G)):
                i = np.flatnonzero(im == j); M = np.unpackbits(F[i], axis=-1).astype(bool); memo = {}
                for q, c in ch.items():
                    t = tuple(c[i]); memo.setdefault(t, None)
                    if memo[t] is None: memo[t] = of.scores(M[np.arange(len(i)), c[i]], G[j])[0][:2]
                    R[q][j] = memo[t]
            O = {q: np.mean([v for z, v in R.items() if z.split('#')[0] == q], 0) for q in dict.fromkeys(z.split('#')[0] for z in R)}; r = np.random.default_rng(0).integers(len(G), size=(2000, len(G))); e['official'] = {q: [float(z) for z in 100 * v.mean(0)] for q, v in O.items()}; e['official_d'] = {q: [[float(100 * d[:, y].mean()), *(float(z) for z in np.percentile(100 * d[:, y][r].mean(1), [2.5, 97.5]))] for y in (0, 1)] for q in ('belief', 'both', 'tuned', 'combined') if q in O for d in (O[q] - O['rival'],)}
        J[m]['test'][st] = e; print(f'   {st:12s} own {e["own"]:.1f} largest {e["largest"]:.1f} Q A^g {e["rival"]:.1f} (best g in hindsight {e["best_gamma"]:.2f}) | V {e["belief"]:.1f} VQ {e["both"]:.1f}' + (f' VQ^a {e["tuned"]:.1f} VQ^aA^g {e["combined"]:.1f}' if ca else '') + f' best {e["best"]:.1f} | V - rival {e["d_belief"][0]:+.1f} [{e["d_belief"][1]:+.1f}, {e["d_belief"][2]:+.1f}] VQ - rival {e["d_both"][0]:+.1f} [{e["d_both"][1]:+.1f}, {e["d_both"][2]:+.1f}] seeds of V ahead {e["seeds_ahead"]}/3' + (f' COMBINED - rival {e["d_combined"][0]:+.1f} [{e["d_combined"][1]:+.1f}, {e["d_combined"][2]:+.1f}] seeds {e["seeds_combined"]}/3' if ca else '') + (' || official ' + ' '.join(f'{q} {v[0]:.1f}/{v[1]:.1f}' for q, v in e['official'].items()) + ''.join(f' | {q} - rival ' + ' / '.join(f'{v[0]:+.1f} [{v[1]:+.1f}, {v[2]:+.1f}]' for v in e['official_d'][q]) for q in ('belief', 'combined') if q in e['official_d']) if 'official' in e else ''), flush=True)
json.dump(J, open(out, 'w'), indent=1)
