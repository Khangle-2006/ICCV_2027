"""offline: other ways to choose among SAM's three masks, from the stored values of sampick.py (development sets)"""
import sys, glob, numpy as np; D = sys.argv[1]; R = {}
for st in sys.argv[2:]:
    F = [np.load(f, allow_pickle=True) for f in sorted(glob.glob(f'{D}/sampick_{st}_final_s0_p*.npz')) or sorted(glob.glob(f'{D}/samgain_{st}_final_s0_p*.npz'))]
    if not F: continue
    z = {k: np.concatenate([f[k] for f in F]) for k in F[0].files}; U, Q, V, W, J, A, T = (z[k][:, :3] if k != 'T' else z[k] for k in 'UQVWJAT'); n = len(U); k = np.arange(n); o = A.argsort(1); big = o[:, 2]; by = lambda s: 100 * U[k, s.argmax(1)].mean(); best = U.argmax(1); r = {}
    r['sam'] = 100 * U[:, 0].mean(); r['largest'] = 100 * U[k, big].mean(); r['belief'] = by(V); r['answer'] = by(J); rk = A.argsort(1).argsort(1)
    for c in (.02, .05, .1, .15, .2): r[f'V+{c}rank'] = by(V + c * rk)
    for c in (.25, .5, 1.): r[f'V*area^{c / 10}'] = by(V * A ** (c / 10))
    r['Vmax over .5 then largest'] = 100 * U[k, np.where(V.max(1) < .5, big, V.argmax(1))].mean(); r['best3'] = 100 * U.max(1).mean(); r['ligh'] = 100 * T[:, 0].mean(); R[st] = r
    c = V.argmax(1); print(f'{st} n={n}: LIGH picks smallest/middle/largest {[round(float((rk[k, c] == i).mean()), 2) for i in range(3)]}, best is {[round(float((rk[k, best] == i).mean()), 2) for i in range(3)]}, SAM picks {[round(float((rk[:, 0] == i).mean()), 2) for i in range(3)]}; corr of V and U within object {np.mean([np.corrcoef(a, b)[0, 1] for a, b in zip(U, V) if a.std() > .02 and b.std() > 1e-4]):.2f}, of Q and U {np.mean([np.corrcoef(a, b)[0, 1] for a, b in zip(U, Q) if a.std() > .02 and b.std() > 1e-4]):.2f}; right mask (within .01 of the best) LIGH {(U[k, c] > U.max(1) - .01).mean():.2f} SAM {(U[:, 0] > U.max(1) - .01).mean():.2f} largest {(U[k, big] > U.max(1) - .01).mean():.2f}; area of the best mask, median {100 * np.median(A[k, best]):.1f} %')
for key in next(iter(R.values())): v = [R[s][key] for s in R]; print(f'  {key:28s}', ' '.join(f'{x:5.1f}' for x in v), f'| {np.mean(v):5.1f}')
