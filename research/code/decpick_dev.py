"""The method chooses among the twelve masks of the mask decoder (same videos, no masks drawn by people). Development sets.   decpick_dev.py DIR SEED SET ...
rules: dec own = its own predicted IoU Q | V = expected IoU under our belief | VQ = V times Q | near = the mask closest to our answer | ours = our own answer | union: our answer or the decoder's VQ choice, whichever has the larger V x value"""
import sys, glob, numpy as np
R, s = sys.argv[1], sys.argv[2]
def npz(stem): return [np.load(f, allow_pickle=True) for f in sorted(glob.glob(f'{R}/{stem}.npz'))]
def ci(d, g, B=2000):
    u, i, c = np.unique(g, return_inverse=True, return_counts=True); a = np.bincount(i, d); r = np.random.default_rng(0).integers(len(u), size=(B, len(u))); m = a[r].sum(1) / c[r].sum(1); return f'{100 * d.mean():+.1f} [{100 * np.percentile(m, 2.5):+.1f}, {100 * np.percentile(m, 97.5):+.1f}]'
for st in sys.argv[3:]:
    P, C, V = npz(f'prop_{st}_dec_s{s}_p*')[0], npz(f'chain_{st}_final_s{s}_p*')[0], npz(f'value_{st}_dec_s{s}_final_s{s}')[0]
    o, q, w = P['idx'].argsort(), C['idx'].argsort(), V['idx'].argsort(); assert np.array_equal(P['idx'][o], C['idx'][q]) and np.array_equal(P['idx'][o], V['idx'][w]); U, Q, g = P['U'][o], P['Q'][o], P['group'][o].astype(str); ours, Vv, J = C['U'][q], V['V'][w], V['J'][w]; n = len(U); k = np.arange(n); pw = 1 / np.unique(g, return_inverse=True, return_counts=True)[2][np.unique(g, return_inverse=True)[1]]
    W = pw / pw.sum() if st.startswith(('fbms', 'motion')) else np.full(n, 1 / n); c = dict(own=Q.argmax(1), V=Vv.argmax(1), VQ=(Vv * Q).argmax(1), near=J.argmax(1), best=U.argmax(1)); u = {a: U[k, i] for a, i in c.items()}; u['ours'] = ours
    print(f'{st:12s} n {n} ' + ' '.join(f'{a} {100 * (W * x).sum():.1f}' for a, x in u.items()) + ' | V - own ' + ci(u['V'] - u['own'], g) + ' VQ - own ' + ci(u['VQ'] - u['own'], g) + ' | V - ours ' + ci(u['V'] - ours, g) + ' VQ - ours ' + ci(u['VQ'] - ours, g))
