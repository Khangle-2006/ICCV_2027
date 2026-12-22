"""What does the belief buy?  Every decision that is read off the belief, against the simplest rule that does without one, replayed from the stored chains (chain9m.py); no network is run.
All IoUs are those of the regions of the chain on the tokens (before the pixel step), by exact area, pixels without a label left out - the same for both sides of every comparison.
 first    value: the stop with the largest value (ours, needs no belief) | likely: the most probable stop | half: the tokens that belong with a chance above one half (trusted look)
 more     gain: further answers by expected gain | free: the best values that overlap less than half with every earlier answer         -> best of the first 1..8
 ask      POINT-READING:  points  value (Eq. 5) | mid (splits the belief most evenly) | bisect (no belief: the middle, on the log scale, of the sizes that the replies leave open) | random (a ring in doubt)
          readings  belief (stops that contradict a reply keep a tenth of their weight, largest expected IoU) | left (no belief: the largest value among the stops of all looks that agree with the replies) | own (the same, trusted look only)
usage: buys.py S DIR SET TAG OUT.npz [max pokes]        env SEALED=open for test sets"""
import sys, os, glob, math, time; S, DIR, st, tag, out = sys.argv[1:6]; mx = int(sys.argv[6]) if len(sys.argv) > 6 else 10 ** 9; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); os.environ.setdefault('KK_ROOT', S + '/r3work')
import numpy as np, cv2, torch; torch.cuda.is_available = lambda: False; torch.set_num_threads(1); cv2.setNumThreads(1); K, ZO, DOUBT, N, M8 = 56, np.array([1., 1.5, 2., 3.]), .1, 3, 8; WAYS = ('value-belief', 'mid-belief', 'random-belief', 'bisect-left', 'bisect-own', 'value-left', 'mid-left'); t0 = time.time()
if st.startswith('pairs'): import pinpairs; I, im, M, C, G = pinpairs.load('val' if st.endswith('val') else 'train', 400); C = [(float(c[0]), float(c[1]), 1) for c in C]
else: import clicksets; I, im, M, C, G = clicksets.load(S, st, {'davis_train': 400, 'coco_dev': 400, 'cocopan': 400, 'pin_val': 400, 'pin2_val': 400, 'sbd': 500}.get(st, 10 ** 9))
F = [np.load(f, allow_pickle=True) for f in sorted(glob.glob(f'{DIR}/chain_{st}_{tag}_p*.npz'))]; assert F, (DIR, st, tag); memo = {}


def ladder(ks):
    """sizes of the stops (L x K) -> per look min/max, over looks the same on one scale"""
    k = ks.tobytes()
    if k not in memo:
        s = ks.astype(float); a = (s / ZO[:, None] ** 2).reshape(-1); memo[k] = np.minimum(s[:, :, None], s[:, None]) / np.maximum(np.maximum(s[:, :, None], s[:, None]), 1e-9), np.minimum(a[:, None], a[None]) / np.maximum(np.maximum(a[:, None], a[None]), 1e-12), np.diff(ks, axis=1, prepend=0) <= 0, a
    return memo[k]


def share(m, win, th, tw, ps):
    """how much of every token of a look the pixels of m cover (any size of m), and the area of m, in tokens"""
    H, W = m.shape; y, x, h, w = (float(v) for v in win); J = np.zeros((H + 1, W + 1)); J[1:, 1:] = m.cumsum(0).cumsum(1); ry, rx = np.clip((np.arange(th + 1) * ps + y) / h * H, 0, H), np.clip((np.arange(tw + 1) * ps + x) / w * W, 0, W)
    a = np.minimum(ry.astype(int), H - 1); f = (ry - a)[:, None]; t = J[a] * (1 - f) + J[a + 1] * f; b = np.minimum(rx.astype(int), W - 1); g = (rx - b)[None]; t = t[:, b] * (1 - g) + t[:, b + 1] * g; s = t[1:, 1:] - t[:-1, 1:] - t[1:, :-1] + t[:-1, :-1]; u = (H / h * ps) * (W / w * ps); return (s / u).reshape(-1), m.sum() / u


def smooth(s): p = np.pad(s, 1); return sum(p[1 + i:p.shape[0] - 1 + i, 1 + j:p.shape[1] - 1 + j] for i in (-1, 0, 1) for j in (-1, 0, 1)) / 9 * (s > 0)


def poke(win, grid, rings, P, q, ps, m, rng):
    """one poke -> first (3), more (2 x 8), ask (ways x N + 1), promised value before and after the first question, replies asked"""
    L = len(win); R = [r.reshape(g) for r, g in zip(rings, grid)]; ks = np.stack([np.bincount(np.minimum(r.ravel(), K), minlength=K + 1)[:K].cumsum() for r in R]); Lam, La, dup, a = ladder(ks); seen = (q > 0).any(1); E = np.zeros((L, K)); yes, no = (m == 1).astype(float), (m == 0).astype(float)
    for l in range(L):
        if not seen[l]: continue
        i = np.minimum(R[l].ravel(), K); s1, A = share(yes, win[l], *grid[l], ps); s0, _ = share(no, win[l], *grid[l], ps); c1, c0 = (np.bincount(i, s, K + 1)[:K].cumsum() for s in (s1, s0)); E[l] = c1 / np.maximum(A + c0, 1e-9)
    dead = (dup | ~seen[:, None]).reshape(-1); qf = np.where(dead, -1, q.reshape(-1)); j0 = int(q.reshape(-1).argmax()); l0, k0 = j0 // K, j0 % K; e = E.reshape(-1)
    tail = P[l0][::-1].cumsum()[::-1] / max(P[l0].sum(), 1e-12); first = [E[l0, k0], E[l0, int(P[l0].argmax())], E[l0, max(int((tail > .5).sum()) - 1, 0)]]
    # ---- further answers
    p = P.reshape(-1) / max(int(seen.sum()), 1); d, have, near = dead.copy(), La[j0].copy(), None; d[j0] = True; G_ = [e[j0]]; la = np.log(np.maximum(a, 1e-12))
    for _ in range(M8 - 1):
        g = np.maximum(La, have[None]) @ p; g[d] = -1; j = int(g.argmax()); w = np.where(d | (abs(la - la[j]) >= .12), -1, q.reshape(-1)); j = int(w.argmax()); have = np.maximum(have, La[j]); d[j] = True; G_.append(e[j])
    c = (np.arange(64) + .5) / 64; B = []
    for l in range(L): ty, tx = np.floor((c * win[l][2] - win[l][0]) / ps).astype(int), np.floor((c * win[l][3] - win[l][1]) / ps).astype(int); ok = ((ty >= 0) & (ty < grid[l][0]))[:, None] & ((tx >= 0) & (tx < grid[l][1])); B.append(np.where(ok, R[l][ty.clip(0, grid[l][0] - 1)][:, tx.clip(0, grid[l][1] - 1)], 255).ravel().astype(int))
    n_ = np.concatenate([np.bincount(np.minimum(b, K), minlength=K + 1)[:K].cumsum() for b in B]).astype(float); u, O = qf.copy(), []
    for _ in range(M8):
        j = int(u.argmax()); O.append(e[j] if u[j] > 0 else 0.); inj = B[j // K] <= j % K; i = np.concatenate([np.bincount(np.minimum(b, K)[inj], minlength=K + 1)[:K].cumsum() for b in B]); u[i / np.maximum(n_ + n_[j] - i, 1e-6) >= .5] = -1; u[j] = -1
    more = np.maximum.accumulate(np.array([G_, O]), 1)
    # ---- questions
    inner = {}
    def token(l, r):
        """innermost token of ring r of look l -> x, y as fractions"""
        if (l, r) not in inner: s = smooth((R[l] == r).astype(float)); j = int(s.argmax()); tw = grid[l][1]; inner[l, r] = ((j % tw + .5) * ps + win[l][1]) / win[l][3], ((j // tw + .5) * ps + win[l][0]) / win[l][2], s.max() > 0
        return inner[l, r]
    def where(x, y):
        o = np.full(L, -1)
        for l in range(L):
            ty, tx = math.floor((y * win[l][2] - win[l][0]) / ps), math.floor((x * win[l][3] - win[l][1]) / ps)
            if 0 <= ty < grid[l][0] and 0 <= tx < grid[l][1]: o[l] = R[l][ty, tx]
        return o
    kk = np.arange(K)[None]; A_ = np.zeros((len(WAYS), N + 1)); asked = np.zeros(len(WAYS)); prom = [0., 0., 0.]; h, w = m.shape
    for wi, way in enumerate(WAYS):
        point, read = way.split('-'); keep, agree, shut = np.ones((L, K)), np.ones((L, K), bool), np.zeros((L, K), bool); j = j0; A_[wi, 0] = e[j0]
        for t in range(N):
            p2 = P * keep; l = (np.einsum('lk,lkm->lm', p2, Lam) if t and read == 'belief' else q).max(1).argmax() if read == 'belief' else j // K; closed = dup[l] | shut[l]
            if point == 'bisect':
                z = np.flatnonzero(agree[l] & ~dup[l]); r = None                                                    # sizes that the replies leave open; a question about ring r separates the stops below r from r and above
                if len(z) > 1: f = np.arange(z[0] + 1, z[-1] + 1); f = f[~closed[f] & [token(l, i)[2] for i in f]]; r = int(f[abs(np.log(ks[l][f]) - (math.log(ks[l][z[0]]) + math.log(ks[l][z[-1]])) / 2).argmin()]) if len(f) else None
            else:
                up = p2[l][::-1].cumsum()[::-1] / max(p2[l].sum(), 1e-12); f = np.flatnonzero(~closed & (up > 1e-4) & (up < 1 - 1e-4)); f = np.array([i for i in f if token(l, i)[2]], int); r = None
                if len(f):
                    pf = p2.reshape(-1); tot = max(pf.sum(), 1e-9); sh = np.stack([where(*token(l, i)[:2]) for i in f]); sh = np.where(sh < 0, 999, sh); Y = (np.arange(K)[None, None] >= sh[..., None]).reshape(len(f), -1); U, V = (pf * Y) @ La, (pf * ~Y) @ La; val = (((1 - DOUBT) * U + DOUBT * V).max(1) + ((1 - DOUBT) * V + DOUBT * U).max(1)) / tot; now = (pf @ La).max() / tot; even = abs((pf * Y).sum(1) / tot - .5)
                    if point == 'random': r = int(rng.choice(f))
                    elif point == 'mid' or val.max() >= now + 1e-3: good = np.flatnonzero(even <= even.min() + 1e-3) if point == 'mid' else np.flatnonzero(val >= val.max() - 1e-3); z = ks[l][f[good]].astype(float); g = good[int((z * z >= z[0] * z[-1]).argmax())]; r = int(f[g])
                    if way == 'value-belief' and t == 0 and r is not None: prom = [now, float(val[g]), 1.]
            if r is not None:
                x, y, _ = token(l, r); ans = bool(m[min(int(y * h), h - 1), min(int(x * w), w - 1)] == 1); s = where(x, y); fit = np.where(s[:, None] < 0, not ans, (kk >= s[:, None]) == ans); keep = keep * np.where(fit, 1 - DOUBT, DOUBT); agree &= fit; asked[wi] += 1
                for i in range(L):
                    if 0 <= s[i] < K: shut[i, s[i]] = True
                if read == 'belief': v = np.einsum('lk,lkm->lm', P * keep, Lam); v[~seen] = -1; j = int(v.argmax())
                else:
                    v = np.where(agree & ~dup & seen[:, None], q, -1)
                    if read == 'own': v[np.arange(L) != l0] = -1
                    if v.max() > 0: j = int(v.argmax())
            A_[wi, t + 1] = e[j]
    return first, more, A_, prom, asked


idx, im_, res = [], [], [[], [], [], [], []]; cl = []
for f in F:
    ring, o, ps = f['ring'], 0, int(f['ps'])
    for i, j in enumerate(f['idx']):
        g = [tuple(int(v) for v in x) for x in f['grid'][i]]; r = []
        for th, tw in g: r.append(ring[o:o + th * tw].astype(int)); o += th * tw
        if len(idx) >= mx: continue
        j = int(j); assert np.allclose(f['click'][i], C[j][:2], atol=1e-6), (st, j); out_ = poke(f['win'][i].astype(float), g, r, f['P'][i].astype(float), f['q'][i].astype(float), ps, M[j], np.random.default_rng(j)); idx.append(j); im_.append(int(f['im'][i])); cl.append(str(f['group'][i])); [a.append(b) for a, b in zip(res, out_)]
        if len(idx) % 500 == 0: print(f'   {len(idx)} {time.time() - t0:.0f}s', flush=True)
o = np.argsort(idx); A = {k: np.array(v, np.float32)[o] for k, v in zip(('first', 'more', 'ask', 'prom', 'asked'), res)}; np.savez_compressed(out, idx=np.array(idx)[o], im=np.array(im_)[o], group=np.array(cl)[o], ways=np.array(WAYS), **A)
pr = lambda v: ' '.join(f'{100 * x:.1f}' for x in v); print(f'{st} {tag} {len(idx)} pokes, {time.time() - t0:.0f}s | first value/likely/half {pr(A["first"].mean(0))} | best of 2 4 8: gain {pr(A["more"][:, 0].mean(0)[[1, 3, 7]])}, no overlap {pr(A["more"][:, 1].mean(0)[[1, 3, 7]])}'); [print(f'   {w:14s} {pr(A["ask"][:, i].mean(0))}   asked {A["asked"][:, i].mean():.2f}') for i, w in enumerate(WAYS)]; h_ = A['prom'][:, 2] > 0; print(f'   first question: promised {100 * (A["prom"][h_, 1] - A["prom"][h_, 0]).mean():.1f}, obtained {100 * (A["ask"][h_, 0, 1] - A["ask"][h_, 0, 0]).mean():.1f} where asked ({100 * h_.mean():.0f} %)', flush=True)
