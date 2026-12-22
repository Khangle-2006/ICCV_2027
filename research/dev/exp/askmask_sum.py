"""practice: mean of askmask.py over the parts.  usage: askmask_sum.py DIR TAG MODEL SET..."""
import sys, glob, numpy as np; D, tag, model = sys.argv[1:4]
for st in sys.argv[4:]:
    F = [np.load(f, allow_pickle=True) for f in sorted(glob.glob(f'{D}/askmask_{st}_{model}_{tag}_p*.npz'))]
    if not F: continue
    R = {k: np.concatenate([f[k] for f in F]) for k in F[0].files}; g = R['group'].astype(str); u, i = np.unique(g, return_inverse=True); n = len(g); w = 1 / np.bincount(i)[i] / len(u) if st.startswith(('fbms', 'motion')) else np.full(n, 1 / n); m = lambda x: 100 * (w[:, None] * x).sum(0); rng = np.random.default_rng(0).integers(len(u), size=(2000, len(u)))
    def ci(d): a, b = np.bincount(i, w * d), np.bincount(i, w); v = 100 * a[rng].sum(1) / b[rng].sum(1); return f'{100 * (w * d).sum():+.1f} [{np.percentile(v, 2.5):+.1f}, {np.percentile(v, 97.5):+.1f}]'
    print(f'{st} {model} {n} pokes | ' + ' | '.join(f'{k} ' + ' '.join(f'{v:.1f}' for v in m(R[k])) for k in ('cut', 'half', 'random', 'own', 'flat', 'set')) + f" | yes {R['Y'][:, 0].mean():.2f} true {R['Y'][:, 1].mean():.2f} gain {100 * R['Y'][:, 2].mean():.1f}"); print('     ours - half ' + ' '.join(ci(R['cut'][:, k] - R['half'][:, k]) for k in (1, 2, 3)) + ' | - random ' + ' '.join(ci(R['cut'][:, k] - R['random'][:, k]) for k in (1, 2, 3)) + ' | - own ' + ' '.join(ci(R['cut'][:, k] - R['own'][:, k]) for k in (1, 2, 3)) + ' | - flat ' + ' '.join(ci(R['cut'][:, k] - R['flat'][:, k]) for k in (0, 1, 2, 3)))
