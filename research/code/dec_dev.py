"""The mask decoder on one development set, every way of using it in one pass: first answer from one look or from four, with our pixel step or without; further answers by little overlap or by predicted IoU alone.
usage: dec_dev.py S NAME SET [MAX]   -> OUT/decdev_NAME_SET.npz and one printed line"""
import sys, os, time; S, name, st = sys.argv[1:4]; mx = int(sys.argv[4]) if len(sys.argv) > 4 else 10 ** 9; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); os.environ.setdefault('KK_ROOT', S + '/r3work'); _a = sys.argv; sys.argv = [_a[0], S, name, st]; import dec_one as d1, numpy as np, torch, sets5, engine9 as e9, looks; sys.argv = _a; OUT = d1.OUT; t0 = time.time()
imgs, im, cen, masks, grp, g0 = looks.base(S, st); sel = np.sort(np.random.default_rng(3).permutation(len(im))[:mx]); M = [(np.asarray(masks(j)[0]) > 0).astype(np.int8) for j in sel]; im, cen = np.asarray(im)[sel], np.asarray(cen)[sel]; m = d1.DecModel(S, name); n = len(M); NM = 6; R = {}; g = {}
for j in range(n): g.setdefault((imgs[im[j]].shape[:2], M[j].shape), []).append(j)
iou = lambda X, b: [sets5.iou(x, M[j]) for x, j in zip(X.cpu().numpy(), b)]
for (sh, ms), q in g.items():
    for a in range(0, len(q), 12):
        b = q[a:a + 12]; s = m.start(imgs, im[b], [[(float(cen[j][0]), float(cen[j][1]), 1)] for j in b])
        for lk in (1, 4):
            d1.LOOKS = lk
            for px in ('ours', 'plain', 'token'): d1.STEP = px; R.setdefault(f'first, {lk} look, {px}', np.zeros(n))[b] = iou(m.answer(s, ms, token=px == 'token')[0], b)
        d1.STEP = 'ours'
        for how in ('overlap', 'top'): d1.HOW = how; X = m.several(s, ms, m=NM)[0]; R.setdefault(f'best of, {how}', np.zeros((n, NM)))[b] = np.maximum.accumulate(np.array([iou(x, b) for x in X]), 0).T
np.savez(f'{OUT}/decdev_{name}_{st}.npz', **R); print(name, st, n, {k: (100 * v.mean(0)).round(1).tolist() for k, v in R.items()}, f'{time.time() - t0:.0f}s', flush=True)
