"""offline: ways to turn LIGH's belief into a choice among SAM's three masks, from samdump.py (development sets). All without free numbers unless the name says so."""
import sys, glob, numpy as np; D, tag = sys.argv[1], sys.argv[2]; R, CI = {}, {}
for st in sys.argv[3:]:
    F = [np.load(f, allow_pickle=True) for f in sorted(glob.glob(f'{D}/samdump_{st}_{tag}_p*.npz'))]
    if not F: continue
    z = {k: np.concatenate([f[k] for f in F]).astype(np.float64) if F[0][k].dtype.kind == 'f' else np.concatenate([f[k] for f in F]) for k in F[0].files}; U, Q, A = z['U'][:, :3], z['Q'][:, :3], z['A'][:, :3]; G = z['G'][:, :3, :3]; P = z['P'] / z['P'].sum((1, 2), keepdims=True); Z, I = z['Z'], z['I'][:, :3]; n = len(U); k = np.arange(n); r = {}; rk = A.argsort(1).argsort(1); B = z['B']
    def by(s): return U[k, s.argmax(1)]
    V = (I * P[:, None]).sum((2, 3)); r['SAM'] = U[:, 0]; r['largest'] = U[k, A.argmax(1)]; r['V: expected IoU with the regions'] = by(V)
    lz, la = np.log(np.maximum(Z, 1e-9)), np.log(np.maximum(A, 1e-6)); d = np.abs(lz[:, None] - la[:, :, None, None])                                                  # n x 3 x L x K
    near = d.argmin(1); p1 = np.stack([(P * (near == i)).sum((1, 2)) for i in range(3)], 1); r['size: nearest mask, most belief'] = by(p1); r['size: nearest mask, expected IoU among masks'] = by((G * p1[:, None]).sum(2))
    ov = I.argmax(1); p2 = np.stack([(P * (ov == i)).sum((1, 2)) for i in range(3)], 1); r['overlap: best mask, most belief'] = by(p2); r['overlap: best mask, expected IoU among masks'] = by((G * p2[:, None]).sum(2))
    s = I / np.maximum(I.sum(1, keepdims=True), 1e-6); p3 = (P[:, None] * s).sum((2, 3)); r['overlap: soft, expected IoU among masks'] = by((G * p3[:, None]).sum(2))
    for w in (.2, .1): s = np.exp((I - I.max(1, keepdims=True)) / w); s /= s.sum(1, keepdims=True); p4 = (P[:, None] * s).sum((2, 3)); r[f'overlap: softmax {w}, expected IoU among masks'] = by((G * p4[:, None]).sum(2))
    M = I.max(1); pw = P * M; pw /= pw.sum((1, 2), keepdims=True); p5 = np.stack([(pw * (ov == i)).sum((1, 2)) for i in range(3)], 1); r['overlap x fit: expected IoU among masks'] = by((G * p5[:, None]).sum(2))
    mean = np.exp((P * lz).sum((1, 2))); r['nearest to the mean size'] = by(-np.abs(np.log(mean)[:, None] - la))
    # the size the belief says with probability 1/2
    o = []
    for i in range(n): x, w = lz[i].ravel(), P[i].ravel(); j = x.argsort(); o.append(x[j][np.searchsorted(w[j].cumsum(), .5)])
    r['nearest to the median size'] = by(-np.abs(np.array(o)[:, None] - la)); ratio = np.exp(-np.abs(lz[:, None] - la[:, :, None, None])); r['expected size ratio (Lambda)'] = by((ratio * P[:, None]).sum((2, 3)))
    r['V + expected size ratio'] = by(V + (ratio * P[:, None]).sum((2, 3)))
    for c in (.05, .1): r[f'V + {c} rank of size'] = by(V + c * rk)
    r['best of 3'] = U.max(1); r['LIGH alone'] = z['T'][:, 0]; R[st] = {a: 100 * v.mean() for a, v in r.items()}; CI[st] = r
L = list(R); print(' ' * 52, ' '.join(f'{s[:8]:>8s}' for s in L), '    mean')
for a in next(iter(R.values())): v = [R[s][a] for s in L]; print(f'{a:52s}', ' '.join(f'{x:8.1f}' for x in v), f'{np.mean(v):8.1f}')
