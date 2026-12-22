"""Questions on held-out motion (test clips) when points where the flow decides nothing are left out for every way of asking (k1), and the share of our questions that fell on such points when they are kept (k0): mean over seeds, means over clips, 95 % intervals by clip.
usage: known_test_sum.py DIR LOGDIR OUT.json SEEDS(0,1,2)"""
import sys, re, ast, json, glob, numpy as np; D, LD, out = sys.argv[1:4]; SD = sys.argv[4].split(','); rng = np.random.default_rng(0); R = {}


def load(k, s):
    f = sorted(glob.glob(f'{D}/ask_motion_test_{k}_s{s}_p*.npz'), key=lambda q: int(re.search(r'_p(\d+)', q)[1])); Z = [np.load(q) for q in f]; n = len(Z); assert n, (k, s); N = sum(len(z['idx']) for z in Z); o = {}
    for key in Z[0].files:
        a = np.zeros((N,) + Z[0][key].shape[1:], Z[0][key].dtype)
        for i, z in enumerate(Z): a[i::n] = z[key]
        o[key] = a
    return o


for k in ('k1', 'k0'):
    Z = [load(k, s) for s in SD]; g = Z[0]['group']; assert all(np.array_equal(z['idx'], Z[0]['idx']) for z in Z); C = np.unique(g); by = lambda x: np.array([x[g == c].mean(0) for c in C]); boot = rng.integers(0, len(C), (2000, len(C))); ways = [w for w in ('cut', 'mid', 'random') if w in Z[0] and (k == 'k1' or w == 'cut')]; m = {w: np.mean([z[w] for z in Z], 0) for w in ways}
    r = dict(n=len(g), clips=len(C), seeds=len(Z), yes=np.mean([z['Y'][..., 0].mean(0) for z in Z], 0).tolist(), true=np.mean([z['Y'][..., 1].mean(0) for z in Z], 0).tolist()); [r.__setitem__(w, (100 * by(m[w]).mean(0)).tolist()) for w in ways]
    for w in ways[1:]:
        for q in (1, 2, 3): d = 100 * by(m['cut'][:, q] - m[w][:, q]); r[f'{w}.{q}'] = [d.mean(), *np.percentile(d[boot].mean(1), [2.5, 97.5])]
    R[k] = r
T = [ast.literal_eval(x) for s in SD for f in glob.glob(f'{LD}/known_test_s{s}_k0_*.txt') for x in re.findall(r'undecided points: (\{.*\})', open(f).read())]
if T: R['share'] = {w: 100 * sum(q[w][1] for q in T) / max(1, sum(q[w][0] for q in T)) for w in T[0]}
json.dump(R, open(out, 'w'), indent=1, default=float); print(json.dumps(R, default=lambda v: round(float(v), 2))[:3000])
