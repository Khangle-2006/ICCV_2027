"""Are the masks that another system gives for one click nested?  Of the pairs of its masks for the same click that differ (IoU below .75): the share in which at least 90 % of the smaller one lies inside the larger one (the measure that the paper uses for regions of motion).
usage: nestmask.py DIRS OUT.json MODELS SET...      (SAM: its three masks; UnSAMv2: the ten granularities)"""
import sys, glob, json, os, numpy as np; DIRS, out, MODELS = sys.argv[1].split(','), sys.argv[2], sys.argv[3].split(','); J = json.load(open(out)) if os.path.exists(out) else {}
for st in sys.argv[4:]:
    for model in MODELS:
        F = next((g for g in (sorted(glob.glob(f'{d}/prop_{st}_{model}_p*.npz')) for d in DIRS) if g), [])
        if not F: continue
        a, b, G = [], [], []
        for f in F:
            z = np.load(f, allow_pickle=True); B, H, g = z['B'], z['H'], z['group'].astype(str); K = 3 if B.shape[1] == 4 else 10
            for i in range(len(B)):
                X = np.unpackbits(B[i, :K], axis=-1).reshape(K, 256, 256)[:, :int(np.ceil(H[i, 0])), :int(np.ceil(H[i, 1]))].reshape(K, -1).astype(np.float32); s = X.sum(1); it = X @ X.T; u, v = np.triu_indices(K, 1); ok = (s[u] > 0) & (s[v] > 0); u, v = u[ok], v[ok]; iou = it[u, v] / (s[u] + s[v] - it[u, v]); d = iou < .75; a.append(d.sum()); b.append((it[u, v] / np.minimum(s[u], s[v]) >= .9)[d].sum()); G.append(g[i])
        a, b = np.array(a, float), np.array(b, float); u, i = np.unique(G, return_inverse=True); x, y = np.bincount(i, a), np.bincount(i, b); r = np.random.default_rng(0).integers(len(u), size=(2000, len(u))); m = 100 * y[r].sum(1) / x[r].sum(1); J[f'{st}|{model}'] = dict(pokes=len(a), pairs=int(a.sum()), inside=float(100 * b.sum() / a.sum()), ci=[float(v) for v in np.percentile(m, [2.5, 97.5])]); print(st, model, J[f'{st}|{model}'], flush=True)
json.dump(J, open(out, 'w'), indent=1)
