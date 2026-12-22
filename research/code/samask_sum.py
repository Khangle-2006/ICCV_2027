"""samask.py's parts together: IoU after 0..N replies for every way, differences to ours with 95 % intervals by picture (motion, fbms: by clip).   usage: samask_sum.py DIR TAG OUT.json SET..."""
import sys, re, glob, json, numpy as np; D, tag, out = sys.argv[1:4]; Q = {}; rng = np.random.default_rng(0)
for st in sys.argv[4:]:
    f = sorted(glob.glob(f'{D}/samask_{st}_{tag}_p*.npz'), key=lambda q: int(re.search(r'_p(\d+)\.npz', q)[1])); Z = [np.load(q) for q in f]
    if not Z: print(st, 'nothing'); continue
    o = np.argsort(np.concatenate([z['idx'] for z in Z])); g = np.concatenate([z['group'] for z in Z])[o].astype(str); R = {k: 100 * np.concatenate([z[k] for z in Z])[o] for k in Z[0].files if k not in ('idx', 'group')}; n = len(o); assert n == np.concatenate([z['idx'] for z in Z]).max() + 1, (st, n, 'not all parts'); g = np.array([q.split('/')[-1] for q in g]); u, k = np.unique(g, return_inverse=True); cnt = np.bincount(k); clip = st.startswith(('motion', 'fbms'))
    def mean(x): return np.mean([x[k == i].mean() for i in range(len(u))]) if clip else x.mean()
    def ci(x): s = np.bincount(k, x); w = rng.integers(0, len(u), (2000, len(u))); b = (s / cnt)[w].mean(1) if clip else s[w].sum(1) / cnt[w].sum(1); return [float(mean(x)), *map(float, np.percentile(b, [2.5, 97.5]))]
    X = R.pop('X') / 100; q = dict(n=n, first=100 * mean(X[:, 0]), belief=100 * mean(X[:, 1]), best3=100 * mean(X[:, 2]), best4=100 * mean(X[:, 3]), predicted=100 * mean(X[:, 4]), nested=100 * mean(X[:, 7]), yes=mean(X[:, 8]), true=mean(X[:, 9]), expect=100 * mean(X[:, 10]))
    for w, r in R.items(): q[w] = [mean(r[:, i]) for i in range(r.shape[1])]
    for a, b in (('cut', 'half'), ('cut', 'random'), ('cut', 'edge'), ('cut.belief', 'half.belief'), ('cut.belief', 'random.belief')):
        if a in R and b in R: q[f'{a} - {b}'] = [ci(R[a][:, i] - R[b][:, i]) for i in range(1, R[a].shape[1])]
    q['belief - first'] = ci(100 * (X[:, 1] - X[:, 0])); Q[st] = q; print(f'\n== {st}: {n} objects, {len(u)} groups | ' + ' '.join(f'{a} {q[a]:.2f}' for a in ('first', 'belief', 'best3', 'best4', 'predicted', 'nested', 'yes', 'true', 'expect')), '| belief - first', np.round(q['belief - first'], 2))
    for w in R: print(f'   {w:16s}', ' '.join(f'{v:5.1f}' for v in q[w]))
    for w in q:
        if ' - ' in w and w != 'belief - first': print(f'   {w:28s}', ' | '.join('{:+.1f} [{:+.1f}, {:+.1f}]'.format(*v) for v in q[w]))
json.dump(Q, open(out, 'w'), indent=1, default=float)
