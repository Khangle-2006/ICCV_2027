"""practice sets only: does the system's own confidence add anything to our belief? rules: V, Q, V + Q, V x Q, rank sum, V z-scored + Q z-scored within a poke"""
import sys, glob, numpy as np; P = sys.argv[1]; tag = sys.argv[2]
for st in sys.argv[4:]:
    for model in sys.argv[3].split(','):
        f = glob.glob(f'{P}/prop_{st}_{model}_p0.npz'); v = glob.glob(f'{P}/value_{st}_{model}_{tag}.npz')
        if not f or not v: continue
        f, v = np.load(f[0]), np.load(v[0]); U, Q, A, V, J, g = f['U'], f['Q'], f['A'], v['V'], v['J'], f['group']; n = len(U); k = np.arange(n); z = lambda x: (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-6); rk = lambda x: x.argsort(1).argsort(1)
        mean = lambda u: 100 * (np.mean([u[g == c].mean() for c in np.unique(g)]) if st.startswith(('fbms', 'motion')) else u.mean())
        for nm, T in ((('three', slice(0, 3)),) if U.shape[1] == 4 else (('first', slice(0, 10)), ('refined', slice(10, 20)), ('all 20', slice(0, 20)))):
            u, q, w, a, j = U[:, T], Q[:, T].clip(0, 1), V[:, T], A[:, T], J[:, T]; R = {'V': w, 'Q': q, 'J': j, 'V+Q': w + q, 'V*Q': w * q, 'ranks': rk(w) + rk(q) + 1e-3 * w, 'z': z(w) + z(q), 'V+Q/2': w + q / 2}
            print(f'{st:12s} {model:9s}{nm:8s}| ' + ' | '.join(f'{a_} {mean(u[k, r.argmax(1)]):.1f}' for a_, r in R.items()) + f' | best {mean(u.max(1)):.1f}')
