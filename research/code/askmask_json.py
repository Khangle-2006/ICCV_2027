"""Questions about the masks of another system with our belief (askmask.py), mean over the seeds; differences with 95 % intervals over the images (clips for fbms, davis345, motion), values of a poke averaged over the seeds first.
usage: askmask_json.py DIRS OUT.json SEEDS MODEL,MODEL SET...        (MODEL with its first column: unsamv20, sam21_l0; env ADD=1 keeps what the file holds)"""
import sys, os, glob, json, numpy as np; DIRS, out, seeds, models = sys.argv[1].split(','), sys.argv[2], sys.argv[3].split(','), sys.argv[4].split(','); R = json.load(open(out)) if os.environ.get('ADD') and os.path.exists(out) else {}
WAYS = ('cut', 'half', 'random', 'own', 'flat', 'set')


def load(st, md, s):
    F = next((f for f in (sorted(glob.glob(f'{d}/askmask_{st}_{md}_{s}_p*.npz')) for d in DIRS) if f), [])
    if not F: return None
    z = [np.load(f, allow_pickle=True) for f in F]; r = {k: np.concatenate([f[k] for f in z]) for k in z[0].files}; o = np.argsort(r['idx']) if 'idx' in r else np.arange(len(r['group'])); return {k: v[o] for k, v in r.items()}


for st in sys.argv[5:]:
    for md in models:
        Q = {s: load(st, md, s) for s in seeds}; have = [s for s in seeds if Q[s] is not None]
        if not have: continue
        q = [Q[s] for s in have]; g = q[0]['group'].astype(str); assert all((x['group'].astype(str) == g).all() for x in q), (st, md); u, i = np.unique(g, return_inverse=True); n = len(g); clip = st.startswith(('fbms', 'motion', 'davis')); w = 1 / np.bincount(i)[i] / len(u) if st.startswith(('fbms', 'motion')) else np.full(n, 1 / n); rng = np.random.default_rng(0).integers(len(u), size=(5000, len(u)))
        def ci(d): a, b = np.bincount(i, w * d), np.bincount(i, w); v = 100 * a[rng].sum(1) / b[rng].sum(1); return [float(100 * (w * d).sum()), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
        M = {k: np.mean([x[k] for x in q], 0) for k in WAYS}; e = dict(n=n, groups=len(u), seeds=len(have), mean={k: [float(100 * v) for v in (w[:, None] * M[k]).sum(0)] for k in WAYS}, by_seed={k: [[float(100 * v) for v in (w[:, None] * x[k]).sum(0)] for x in q] for k in WAYS}, diff={k: [ci(M['cut'][:, j] - M[k][:, j]) for j in range(4)] for k in WAYS[1:]}, gain=[ci(M['cut'][:, j] - M['cut'][:, 0]) for j in range(4)], yes=float(np.mean([x['Y'][:, 0].mean() for x in q])), true=float(np.mean([x['Y'][:, 1].mean() for x in q])))
        R[f'{st}|{md}'] = e; f3 = lambda v: ' '.join(f'{x:.1f}' for x in v); print(f'{st} {md} {n} pokes, {len(u)} groups, {len(have)} seeds | ' + ' | '.join(f'{k} {f3(e["mean"][k])}' for k in WAYS)); print('    first gain ' + '%.1f [%.1f, %.1f]' % tuple(e['gain'][1]) + ' | ' + ' | '.join(f'- {k} ' + ', '.join('%+.1f [%.1f, %.1f]' % tuple(v) for v in e['diff'][k][1:]) for k in ('half', 'random', 'own', 'flat')))
json.dump(R, open(out, 'w'))
