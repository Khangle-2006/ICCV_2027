"""Yes/no questions about the masks of ANOTHER system, asked with the belief that was learned from video. Nothing is run again: masks from prop2.py, belief from chain9.py.
The stops of our chain are the hypotheses (h = look, stop; weight p_h), the masks A_1..A_K of the system are the only possible answers: V_m = sum_h p_h IoU(A_m, region h). A question is one point; under hypothesis h the reply is yes
exactly if region h contains the point; a reply is wrong with chance .1. Asked is the point with the highest expected V of the best mask after the reply, among the middles of the cells into which the masks cut the picture.
ways: cut = ours | half = the point whose reply is the least certain | random = a random pixel on which the masks disagree | own = our criterion, but with a belief fitted to the values that the system itself gives to its masks |
      flat = our criterion with every mask of the system equally likely |
      set = the best of 1, 2, 4, 8 masks, chosen to have the highest expected best IoU (a user who sees them and picks)
usage: askmask.py S DIRS CHAIN_TAG SET MODEL FIRST COUNT [part nparts]     columns FIRST .. FIRST+COUNT-1 of the masks          env N=3 EPS=.1 MAX SEALED     -> askmask_{SET}_{MODEL}{FIRST}_{CHAIN_TAG}_p{part}.npz"""
import sys, os, glob, time; S, DIRS, tag, st, model, a0, cnt = sys.argv[1:8]; a0, cnt = int(a0), int(cnt); part, np_ = (int(sys.argv[8]), int(sys.argv[9])) if len(sys.argv) > 9 else (0, 1); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); os.environ.setdefault('KK_ROOT', S + '/r3work'); N, EPS = int(os.environ.get('N', 3)), float(os.environ.get('EPS', .1)); argv, sys.argv = sys.argv, [sys.argv[0], DIRS, tag, st]
import numpy as np, torch, cv2, pick9, clicksets; from scipy.optimize import nnls; torch.set_num_threads(1); K = pick9.K; t0 = time.time(); D = pick9.chains(st, tag); _, _, M, C, grp = clicksets.load(S, st, int(os.environ.get('MAX', 10 ** 9))); rng = np.random.default_rng(part)


def middle(m):
    """middle of the largest circle inside the region, pixel of the 256 x 256 grid"""
    d = cv2.distanceTransform(np.pad(m, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]; return np.unravel_index(int(d.argmax()), d.shape)


def table(d, A, h, w):
    """IoU of every mask with every region (masks x hypotheses), the weights, and a function: which hypotheses contain a point (fractions of the picture)"""
    B = torch.from_numpy(A).double(); E, P, G = [], [], []
    for l, (win, th, tw, ring, p) in enumerate(d['looks']):
        k = np.flatnonzero(p > 0)
        if not len(k): continue
        x, area = pick9.on_tokens(B, h, w, win, th, tw, d['ps']); r = torch.from_numpy(np.minimum(ring, K).astype(np.int64)); c = torch.zeros(len(B), K + 1, dtype=torch.double).index_add_(1, r, x)[:, :K].cumsum(1); t = torch.zeros(K + 1, dtype=torch.double).index_add_(0, r, torch.ones(len(r), dtype=torch.double))[:K].cumsum(0); e = (c / (t[None] + area[:, None] - c).clamp_min(1e-6)).numpy(); E.append(e[:, k]); P.append(p[k]); G.append((win, th, tw, ring, k))

    def inside(x, y):
        o = []
        for win, th, tw, ring, k in G: r, c = int((y * win[2] - win[0]) // d['ps']), int((x * win[3] - win[1]) // d['ps']); o.append(ring[r * tw + c] <= k if 0 <= r < th and 0 <= c < tw else np.zeros(len(k), bool))
        return np.concatenate(o)
    P = np.concatenate(P).astype(float); return np.concatenate(E, 1), P / P.sum(), inside


F = pick9.load(f'prop_{st}_{model}', ('B', 'H', 'U', 'Q', 'idx', 'group', 'click')); X = [(f, i) for f in F for i in range(len(f['idx']))]; X = sorted(X, key=lambda q: q[0]['idx'][q[1]])[part::np_]; n = len(X); WAYS = ('cut', 'half', 'random', 'own', 'flat'); R = {w: np.zeros((n, N + 1), np.float32) for w in WAYS + ('set',)}; Y = np.zeros((n, 4), np.float32); idx, group = [], []
for q, (f, i) in enumerate(X):
    j = int(f['idx'][i]); idx.append(j); group.append(f['group'][i]); h, w = (float(v) for v in f['H'][i]); hh, ww = int(np.ceil(h)), int(np.ceil(w)); A = np.unpackbits(f['B'][i, a0:a0 + cnt], axis=-1).astype(bool); A[:, hh:] = False; A[:, :, ww:] = False; U = f['U'][i, a0:a0 + cnt]; m = M[j]; assert np.allclose(C[j][:2], f['click'][i]) and len(M) >= len(X), 'other pokes than those of the masks (MAX?)'; truth = lambda x, y: m[min(int(y * m.shape[0]), m.shape[0] - 1), min(int(x * m.shape[1]), m.shape[1] - 1)] == 1
    E, p0, inside = table(D[j], A.astype(np.float64), h, w); a = A.reshape(cnt, -1).astype(np.float32); it = a @ a.T; s = a.sum(1); L = np.where(it > 0, it / np.maximum(s[:, None] + s[None] - it, 1), np.eye(cnt)); own = nnls(L, f['Q'][i, a0:a0 + cnt].clip(0, 1).astype(float))[0]; own = own / own.sum() if own.sum() > 0 else np.full(cnt, 1 / cnt)
    code = np.zeros(A.shape[1:], np.int64)
    for c in range(cnt): code |= A[c].astype(np.int64) << c
    u, z = np.unique(code[:hh, :ww], return_counts=True); cells = [(int(v), int(k)) for v, k in zip(u, z) if 0 < v < (1 << cnt) - 1 and k >= 8]; cells = [v for v, _ in sorted(cells, key=lambda b: -b[1])[:24]]; pts = []
    for v in cells: r, c = middle(code == v); pts.append(((c + .5) / w, (r + .5) / h, v))
    dis = np.argwhere((code > 0) & (code < (1 << cnt) - 1)); inn = [inside(x, y) for x, y, _ in pts]; V = E @ p0; S_ = [int(V.argmax())]
    for k in range(min(7, cnt - 1)): best = E[S_].max(0); S_.append(int(np.array([-1 if c in S_ else (p0 * np.maximum(best, E[c])).sum() for c in range(cnt)]).argmax()))
    R['set'][q] = [U[S_[:2 ** k]].max() for k in range(N + 1)]
    for way in WAYS:
        if way in ('own', 'flat'): e_, p, member = L, own.copy() if way == 'own' else np.full(cnt, 1 / cnt), [np.array([(v >> c) & 1 for c in range(cnt)], bool) for _, _, v in pts]
        else: e_, p, member = E, p0.copy(), inn
        R[way][q, 0] = U[int((e_ @ p).argmax())]
        for k in range(N):
            if not pts: R[way][q, k + 1] = R[way][q, k]; continue
            if way == 'random': r, c = dis[rng.integers(len(dis))]; x, y = (c + .5) / w, (r + .5) / h; t = inside(x, y); g = 1.
            else:
                sc = []
                for t in member: y_ = np.where(t, 1 - EPS, EPS); sc.append((e_ @ (p * y_)).max() + (e_ @ (p * (1 - y_))).max() - (e_ @ p).max() if way != 'half' else -abs((p * t).sum() - .5))
                b = int(np.argmax(sc)); x, y, _ = pts[b]; t = member[b]; g = sc[b] if way != 'half' else 1.
            if g < 1e-3: R[way][q, k + 1] = R[way][q, k]; continue                                  # nothing to gain: no question
            yes = truth(x, y)
            if way == 'cut' and k == 0: Y[q] = (p * t).sum(), yes, g, 0
            p = p * np.where(t == yes, 1 - EPS, EPS); p /= p.sum(); R[way][q, k + 1] = U[int((e_ @ p).argmax())]
    if q % 200 == 199: print(f'   {q + 1}/{n} {time.time() - t0:.0f}s', flush=True)
np.savez(f'{DIRS.split(",")[0]}/askmask_{st}_{model}{a0}_{tag}_p{part}.npz', **R, Y=Y, idx=np.array(idx), group=np.array(group)); print(f'{st} {model}{a0} {tag} {n} pokes | ' + ' | '.join(f'{w} ' + ' '.join(f'{v:.1f}' for v in 100 * r.mean(0)) for w, r in R.items()) + f' | yes {Y[:, 0].mean():.2f}, true {Y[:, 1].mean():.2f}, gain expected {100 * Y[:, 2].mean():.1f} | {time.time() - t0:.0f}s', flush=True)
