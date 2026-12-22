"""Is it enough to know how large things usually are?  Two controls for "who sets the stop" that never look at the image, on the same masks as pick_sum.py:
size: one target area for all images (share of the picture); the mask whose area is closest to it is taken (largest min(a, t) / max(a, t)); the best of 40 targets IN HINDSIGHT on this very set
mean: the belief of our model averaged over all other pokes of the set (a belief over areas that knows the set, but not this picture); the mask with the largest expected min / max is taken, i.e. the same rule as ours with nested regions
nest: our own belief of this very poke reduced to areas, with the same formula (what is left of the choice if the place of the regions is ignored)
usage: pick_area.py DIRS OUT.json SEEDS MODELS SET...          env S=scratch folder, ADD=1 keeps what OUT.json holds"""
import sys, os, glob, json, time, numpy as np; DIRS, out = sys.argv[1].split(','), sys.argv[2]; SEEDS = sys.argv[3].split(','); MODELS = sys.argv[4].split(','); S = os.environ.get('S', ''); J = json.load(open(out)) if os.path.exists(out) and os.environ.get('ADD') else {}; TG = np.geomspace(.0005, 1., 40); t0 = time.time()


def files(stem): return next((g for g in (sorted(glob.glob(f'{d}/{stem}.npz')) for d in DIRS) if g), [])
def npz(stem, keys): F = [np.load(f, allow_pickle=True) for f in files(stem)]; return {k: np.concatenate([f[k] for f in F]) for k in keys} if F else None
def ci(d, w, i, n, B=2000): a, b = np.bincount(i, w * d, n), np.bincount(i, w, n); r = np.random.default_rng(0).integers(n, size=(B, n)); m = a[r].sum(1) / b[r].sum(1); return [float(100 * (w * d).sum()), *(float(x) for x in np.percentile(100 * m, [2.5, 97.5]))]
def near(a, t): return np.minimum(a, t) / np.maximum(np.maximum(a, t), 1e-9)


def areas(st, tag, K=56):
    """-> idx, s, p: for every poke the areas of the regions of all its looks (share of the picture) and the belief (sums to one)"""
    I, X, P = [], [], []
    for f in (np.load(g, allow_pickle=True) for g in files(f'chain_{st}_{tag}_p*')):
        o, ps = 0, float(f['ps']); grid, win, ring, p = f['grid'], f['win'], f['ring'], f['P']
        for i in range(len(grid)):
            s = np.zeros(p.shape[1:])
            for l in range(p.shape[1]): n = int(grid[i, l, 0]) * int(grid[i, l, 1]); c = np.bincount(np.minimum(ring[o:o + n], K), minlength=K + 1)[:K]; o += n; s[l] = c.cumsum() * ps * ps / max(float(win[i, l, 2]) * float(win[i, l, 3]), 1.)
            I.append(int(f['idx'][i])); X.append(s.ravel()); P.append(p[i].ravel() / max(p[i].sum(), 1e-9))
    o = np.argsort(I); return np.array(I)[o], np.array(X)[o], np.array(P)[o]


def official(st, stem, choice):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import official as of; f = npz(stem, ('idx', 'F', 'im')); o = f['idx'].argsort(); F, im = f['F'][o], f['im'][o]; G = [d[2] for d in of.load(S, dict(spelke_all='all', spelke_offdev='dev')[st])]; R = {a: np.zeros((len(G), 2)) for a in choice}
    for g in range(len(G)):
        i = np.flatnonzero(im == g); assert len(i) == len(G[g]); X = np.unpackbits(F[i], axis=-1).astype(bool); memo = {}
        for a, c in choice.items():
            k = tuple(c[i])
            if k not in memo: memo[k] = of.scores(X[np.arange(len(i)), c[i]], G[g])[0][:2]
            R[a][g] = memo[k]
    return R


for st in sys.argv[5:]:
    AR = {}
    for model in MODELS:
        p = npz(f'prop_{st}_{model}_p*', ('idx', 'U', 'A', 'group'))
        if p is None: continue
        o = p['idx'].argsort(); p = {k: v[o] for k, v in p.items()}; grp = p['group'].astype(str); val = {}
        for t in SEEDS:
            v = npz(f'value_{st}_{model}_{t}', ('idx', 'V'))
            if v is not None: q = v['idx'].argsort(); assert np.array_equal(v['idx'][q], p['idx']); val[t] = v['V'][q]
            if v is not None and t not in AR: AR[t] = areas(st, t); assert np.array_equal(AR[t][0], p['idx'])
        if not val: continue
        if st == 'davis345' and S: grp = np.load(S + '/r5/rev/evalcode/davis345_match.npz')['clip'].astype(str)
        E = {}                                                                                                   # expected min / max of every mask: under the mean belief of the other pokes, and under the belief of this poke
        for t in val:
            _, s, b = AR[t]; n = len(s); lo = np.log(np.maximum(s, 1e-6)); ed = np.linspace(np.log(1e-5), 0, 301); bi = np.clip(np.digitize(lo, ed) - 1, 0, 299); H = np.zeros((n, 300)); np.add.at(H, (np.arange(n)[:, None], bi), b); ce = np.exp((ed[1:] + ed[:-1]) / 2); tot = H.sum(0); A = p['A'].astype(float); N = near(A[:, :, None], ce[None, None]); E[t] = (np.einsum('nmk,nk->nm', N, (tot[None] - H) / max(n - 1, 1)), np.einsum('nmk,nk->nm', N, H))
        for kind in (('part', 'whole') if st.startswith('pin_') else ('',)):
            s_ = np.array([g.startswith(kind) for g in grp]); U, A = p['U'][s_].astype(float), p['A'][s_].astype(float); g = np.array([q.split('/')[-1] if kind else q for q in grp[s_]]); n = len(U); k = np.arange(n); u, gi, c = np.unique(g, return_inverse=True, return_counts=True); ng = len(u); w = 1 / c[gi] / ng if st.startswith(('fbms', 'motion')) else np.full(n, 1 / n)
            for fam, a0, K in ((('', 0, 3),) if U.shape[1] == 4 else ((':first', 0, 10), (':refined', 10, 10))):
                sl = slice(a0, a0 + K); top = lambda x: a0 + x.argmax(1); C = {f'size{i}': [top(near(A[:, sl], t))] for i, t in enumerate(TG)}; C['belief'] = [top(v[s_][:, sl]) for v in val.values()]; C['mean'] = [top(E[t][0][s_][:, sl]) for t in val]; C['nest'] = [top(E[t][1][s_][:, sl]) for t in val]
                iou = {a: np.mean([U[k, c_] for c_ in cs], 0) for a, cs in C.items()}; m = {a: float(100 * (w * v).sum()) for a, v in iou.items()}; b = max((a for a in m if a.startswith('size')), key=m.get); e = dict(n=n, groups=ng, seeds=len(val), target=float(TG[int(b[4:])]), mean=dict(size=m[b], mean=m['mean'], nest=m['nest'], belief=m['belief']), diff={a: ci(iou['belief'] - iou[x], w, gi, ng) for a, x in (('size', b), ('mean', 'mean'), ('nest', 'nest'))}); key = f'{st}{"." + kind if kind else ""}|{model}{fam}'
                if st in ('spelke_all', 'spelke_offdev'):
                    ch = {f'{a}#{i}': c_ for a, cs in C.items() for i, c_ in enumerate(cs)}; O = official(st, f'prop_{st}_{model}_p*', ch); O = {a: np.mean([O[f'{a}#{i}'] for i in range(len(cs))], 0) for a, cs in C.items()}; tp = [max((a for a in O if a.startswith('size')), key=lambda a: O[a][:, j].mean()) for j in (0, 1)]; O['size'] = np.stack([O[tp[j]][:, j] for j in (0, 1)], 1); r = np.random.default_rng(0).integers(len(O['size']), size=(2000, len(O['size'])))
                    e['official'] = {a: [float(x) for x in 100 * O[a].mean(0)] for a in ('size', 'mean', 'nest', 'belief')}; e['official_target'] = [float(TG[int(t[4:])]) for t in tp]; e['official_diff'] = {a: [[float(100 * d[:, j].mean()), *(float(x) for x in np.percentile(100 * d[:, j][r].mean(1), [2.5, 97.5]))] for j in (0, 1)] for a in ('size', 'mean', 'nest') for d in (O['belief'] - O[a],)}
                J[key] = e; print(f'{key:30s} n {n:5d}/{ng:4d} seeds {len(val)} | one target {m[b]:.1f} (area {100 * e["target"]:.1f} %) mean belief {m["mean"]:.1f} areas only {m["nest"]:.1f} BELIEF {m["belief"]:.1f} | ' + ' | '.join(f'- {a} {v[0]:+.1f} [{v[1]:+.1f}, {v[2]:+.1f}]' for a, v in e['diff'].items()) + (' || official AR/mIoU ' + ' '.join(f'{a} {v[0]:.1f}/{v[1]:.1f}' for a, v in e['official'].items()) + ' | ' + ' | '.join(f'- {a} {v[0][0]:+.1f} [{v[0][1]:+.1f}, {v[0][2]:+.1f}] / {v[1][0]:+.1f} [{v[1][1]:+.1f}, {v[1][2]:+.1f}]' for a, v in e['official_diff'].items()) if 'official' in e else '') + f' {time.time() - t0:.0f}s', flush=True)
json.dump(J, open(out, 'w'), indent=1)
