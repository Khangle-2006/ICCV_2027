"""The decision rules of the paper on the masks of ANOTHER segmenter: the mask decoder answers one poke with twelve masks (three for each of four looks) and a predicted IoU for each. Nothing is trained
for it; code/decisions.py of the release turns masks + predicted IoUs into a belief, further answers and questions. Replies come from the truth, as for LIGH (ask9.py).
first: highest predicted IoU; alt: answers that add most to the expected IoU; overlap: the usual rule, next best that overlaps less than half with every earlier one; top: next best;
ask: the question with the highest expected IoU after the reply; half: the ring that splits the belief most evenly; random: a random pixel the belief does not decide.
usage: dec_ask.py S NAME SET [MAX]   env MASKS=all|first (twelve masks, or the three of the first look), PIX=plain|ours (masks as the decoder draws them, or after our pixel step), PART=i/n   -> OUT/decask_NAME_SET_MASKS.npz and one printed line"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import HERE, ROOT, BIG
import sys, os, time, importlib.util; S, name, st = sys.argv[1:4]; mx = int(sys.argv[4]) if len(sys.argv) > 4 else 10 ** 9; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); os.environ.setdefault('KK_ROOT', S + '/r3work'); _a = sys.argv; sys.argv = [_a[0], S, name, st]; import dec_one as d1, numpy as np, cv2, torch, sets5, engine9 as e9, looks; sys.argv = _a; OUT = d1.OUT; t0 = time.time()
sp = importlib.util.spec_from_file_location('decisions', ROOT + '/code/decisions.py'); D = importlib.util.module_from_spec(sp); sys.modules['decisions'] = D; sp.loader.exec_module(D)
imgs, im, cen, masks, grp, g0 = looks.base(S, st); sel = np.sort(np.random.default_rng(3).permutation(len(im))[:mx]); M = [(np.asarray(masks(j)[0]) > 0).astype(np.int8) for j in sel]; im, cen = np.asarray(im)[sel], np.asarray(cen)[sel]; m = d1.DecModel(S, name); n = len(M); d1.HOW, d1.STEP, d1.LOOKS = 'top', os.environ.get('PIX', 'plain'), 4; ALL = os.environ.get('MASKS', 'all') == 'all'; NQ, NA = 3, 8; rng = np.random.default_rng(0); T = [time.time() - t0, 0., 0.]; i_, n_ = map(int, os.environ.get('PART', '0/1').split('/'))
R = {k: np.zeros((n, NA)) for k in ('alt', 'overlap', 'top')}; Q = {k: np.zeros((n, NQ + 1)) for k in ('ask', 'half', 'random')}; nest, exp, some = np.zeros(n), np.zeros((n, 2)), np.zeros(n); g = {}
for j in range(i_, n, n_): g.setdefault((imgs[im[j]].shape[:2], M[j].shape), []).append(j)


def ring_half(b):
    """the known rule: the ring whose reply splits the belief most evenly, its innermost pixel; among rings that split it alike the middle one on a log scale, as in our own rule"""
    c = []
    for i in range(len(b.p) - 1):
        ring = b.masks[i + 1] & ~b.masks[i]
        if not ring.any() or any(ring[y, x] for (x, y), _ in b.asked): continue
        u = b.p[i + 1:].sum() / max(b.p.sum(), 1e-12)
        if .001 < u < .999: c.append((abs(u - .5), i, ring))
    if not c: return None
    low = min(q[0] for q in c); good = [q for q in c if q[0] <= low + 1e-3]; mid = np.sqrt(b.size[good[0][1]] * b.size[good[-1][1]]); ring = next(q[2] for q in good if b.size[q[1]] >= mid - 1e-9)
    d = cv2.distanceTransform(np.pad(ring, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]; y, x = np.unravel_index(int(d.argmax()), d.shape); return int(x), int(y)


def ring_random(b):
    on = np.flatnonzero(b.p > 1e-3 * b.p.sum())
    if len(on) < 2: return None
    free = b.masks[on[-1]] & ~b.masks[on[0]]; ys, xs = np.nonzero(free)
    if not len(ys): return None
    k = int(rng.integers(len(ys))); return int(xs[k]), int(ys[k])


for (sh, ms), q in g.items():
    for a in range(0, len(q), 12):
        js = q[a:a + 12]; t1 = time.time(); s = m.start(imgs, im[js], [[(float(cen[j][0]), float(cen[j][1]), 1)] for j in js]); s['L'] = s['L'] if ALL else s['L'][:1]; K = 3 * len(s['L']); X, v = m.several(s, ms, m=K); sc = torch.sigmoid(v.reshape(len(js), -1)).sort(1, descending=True)[0].cpu().numpy(); X = X.cpu().numpy() > 0; T[1] += time.time() - t1; t1 = time.time()
        for b, j in enumerate(js):
            A = X[:, b]; io = np.array([sets5.iou(x.astype(np.int8), M[j]) for x in A]); f = lambda order: np.maximum.accumulate(np.concatenate([io[order], np.zeros(NA)])[:NA])
            B = D.Belief(A, sc[b]); nest[j] = D.nestedness([x for x in A if x.any()]); R['top'][j] = f(np.arange(K)); R['alt'][j] = f(B.alternatives(NA)); keep, rest = [], []
            for k in range(K): (keep if all((A[k] & A[i]).sum() < .5 * (A[k] | A[i]).sum() for i in keep) else rest).append(k)
            R['overlap'][j] = f(keep + rest); exp[j] = sc[b].max(), io[0]
            for w in Q:
                B = D.Belief(A, sc[b]); Q[w][j, 0] = io[B.best()]
                for t in range(NQ):
                    xy = (lambda o: o and o.xy)(B.question()) if w == 'ask' else ring_half(B) if w == 'half' else ring_random(B)
                    if xy is not None: B.reply(xy, M[j][xy[1], xy[0]] == 1); some[j] += w == 'ask'
                    Q[w][j, t + 1] = io[B.best()]
        T[2] += time.time() - t1
mine = np.arange(i_, n, n_); n, nest, exp, some, im = len(mine), nest[mine], exp[mine], some[mine], im[mine]; R, Q = ({k: v[mine] for k, v in X_.items()} for X_ in (R, Q)); tag = f"{name}_{st}_{'all' if ALL else 'first'}" + (f'_p{i_}' if n_ > 1 else ''); np.savez(f'{OUT}/decask_{tag}.npz', nest=nest, exp=exp, some=some, im=im, **{f'set_{k}': v for k, v in R.items()}, **{f'q_{k}': v for k, v in Q.items()})
p = lambda v: ' '.join(f'{100 * x:.1f}' for x in v.mean(0)); print(tag, n, f'nested {nest.mean():.3f} expects {100 * exp[:, 0].mean():.1f} gets {100 * exp[:, 1].mean():.1f} questions asked {some.mean():.2f} |', ' | '.join(f'{k} {p(v[:, [0, 1, 2, 3, 5, 7]])}' for k, v in R.items()), '|', ' | '.join(f'{k} {p(v)}' for k, v in Q.items()), f'| {time.time() - t0:.0f}s: load, network and pixels, decisions', np.round(T).tolist(), flush=True)
