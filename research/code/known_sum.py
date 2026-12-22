"""Questions on practice clips with and without undecided points (askknown.py): mean over clips, 95 % intervals by clip, and the share of our questions that fell on an undecided point.   usage: known_sum.py DIR LOG OUT.json"""
import sys, re, ast, json, glob, numpy as np; D, log, out = sys.argv[1:4]; rng = np.random.default_rng(0); R = {}
def load(k):
    f = sorted(glob.glob(f'{D}/ask_motion_dev_{k}_p*.npz'), key=lambda q: int(re.search(r'_p(\d+)', q)[1])); Z = [np.load(q) for q in f]; n = len(Z); N = sum(len(z['idx']) for z in Z); o = {}
    for key in Z[0].files: a = np.zeros((N,) + Z[0][key].shape[1:], Z[0][key].dtype); [a.__setitem__(slice(i, None, n), z[key]) for i, z in enumerate(Z)]; o[key] = a
    return o
for k in ('k0', 'k1'):
    z = load(k); g = z['group']; C = np.unique(g); by = lambda x: np.array([x[g == c].mean(0) for c in C]); boot = rng.integers(0, len(C), (2000, len(C))); r = dict(n=len(g), clips=len(C), yes=z['Y'][..., 0].mean(0).tolist(), true=z['Y'][..., 1].mean(0).tolist())
    for w in ('cut', 'mid', 'random'): r[w] = (100 * by(z[w]).mean(0)).tolist()
    for w in ('mid', 'random'):
        for q in (1, 3): d = 100 * by(z['cut'][:, q] - z[w][:, q]); r[f'{w}.{q}'] = [d.mean(), *np.percentile(d[boot].mean(1), [2.5, 97.5])]
    R[k] = r
t = open(log).read(); m = re.findall(r"undecided points: (\{.*\})", t); S = [ast.literal_eval(x) for x in m]; U = [q for q in S if q['value'][1] > 0]; R['share'] = {w: 100 * sum(q[w][1] for q in U) / sum(q[w][0] for q in U) for w in ('value', 'mid', 'random')}; R['undecided'] = None
a, b = load('k0'), load('k1'); assert np.array_equal(a['idx'], b['idx']); g = a['group']; C = np.unique(g); d = np.array([100 * (b['cut'][g == c, 3] - a['cut'][g == c, 3]).mean() for c in C]); R['gain3'] = [d.mean(), *np.percentile(d[rng.integers(0, len(C), (2000, len(C)))].mean(1), [2.5, 97.5])]
json.dump(R, open(out, 'w'), indent=1, default=float); print(json.dumps(R, default=lambda v: round(float(v), 2))[:3000])
