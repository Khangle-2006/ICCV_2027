"""Several answers from one belief. q = M w: the value of every region (4 looks x 56 stops) is its mean IoU with the candidate truths, M = IoU between regions,
w >= 0 the belief. The m answers maximise the expected IoU of the best of them: sum_b w_b max_a M_ab (greedy). Against: best value first, then best value among
regions that overlap less than t (the rule of round 4).   usage: multi.py S ans_file SET [max] """
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import HERE, ROOT, BIG
import sys, os, time; S, fn, st = sys.argv[1:4]; mx = int(sys.argv[4]) if len(sys.argv) > 4 else 300; sys.path.insert(0, HERE); os.environ.setdefault('KK_ROOT', S + '/r3work')
import numpy as np, cv2, looks; from scipy.optimize import nnls; from concurrent.futures import ProcessPoolExecutor
z = np.load(fn); z = {k: z[k] for k in z.files}; sel = z['sel']; imgs, im, cen, masks, grp, g0 = looks.base(S, st); C = 64; c = (np.arange(C) + .5) / C; pick = np.sort(np.random.default_rng(0).permutation(len(sel))[:mx])


def regions(i):
    out = []
    for l in range(4):
        y, x, H, W, th, tw = (int(v) for v in z['win'][i, l]); ty, tx = np.floor((c * H - y) / 14).astype(int), np.floor((c * W - x) / 14).astype(int); seen = ((ty >= 0) & (ty < th))[:, None] & ((tx >= 0) & (tx < tw))[None]; sh = z['shell'][i, l][:th * tw].reshape(th, tw)[ty.clip(0, th - 1)][:, tx.clip(0, tw - 1)]; out.append(np.where(seen, sh, 99).reshape(1, -1) <= np.arange(56)[:, None])
    return np.concatenate(out).astype(np.float32)


def one(i):
    A = regions(i); n = A.sum(1); I = A @ A.T; M = I / np.maximum(n[:, None] + n[None] - I, 1e-6); v = z['val'][i].reshape(-1).copy(); ok = (v > -50) & (n > 0); v = np.where(v > 1.0001, 1 / (1 + np.exp(-v)), v) if v.max() > 1.0001 or v.min() < 0 else v; v[~ok] = 0
    T = np.stack([cv2.resize((np.asarray(m) > 0).astype(np.float32), (C, C), interpolation=cv2.INTER_AREA).reshape(-1) for m in masks(int(sel[i]))]); tn = T.sum(1); it = A @ T.T; G = it / np.maximum(n[:, None] + tn[None] - it, 1e-6); r = {}
    for t in (.5, .7, .3):
        u, a = v.copy(), []
        while len(a) < 5 and u.max() > 0: j = int(u.argmax()); a.append(j); u[M[j] >= t] = -1
        r[f'overlap < {t}'] = a
    w, _ = nnls(np.concatenate([M[:, ok], .03 * np.eye(ok.sum())]), np.concatenate([v, np.zeros(ok.sum())])); w = w / max(w.sum(), 1e-9); Mo = M[:, ok]; a = [int(v.argmax())]; best = Mo[a[0]]
    for _ in range(4): g = (np.maximum(Mo, best) * w).sum(1); j = int(g.argmax()); a.append(j); best = np.maximum(best, Mo[j])
    r['belief, greedy'] = a; a = []; best = np.zeros(Mo.shape[1])
    for _ in range(5): g = (np.maximum(Mo, best) * w).sum(1); j = int(g.argmax()); a.append(j); best = np.maximum(best, Mo[j])
    r['belief, greedy from its own best'] = a; r['oracle'] = [int(G[:, 0].argmax())] * 5; return {k: np.maximum.accumulate(np.concatenate([G[a], np.repeat(G[a[-1:]], 5 - len(a), 0)]))[:5] for k, a in r.items()}


if __name__ == '__main__':
    t0 = time.time()
    with ProcessPoolExecutor(8) as ex: R = list(ex.map(one, pick, chunksize=8))
    print(os.path.basename(fn), len(R), f'{time.time() - t0:.0f}s  | best of 1..5 answers (first target)' + (' | second target' if R[0]['oracle'].shape[1] > 1 else ''))
    for k in R[0]: m = np.stack([r[k] for r in R]).mean(0); print(f'{k:34s}', ' '.join(f'{100 * x:.1f}' for x in m[:, 0]), '|', ' '.join(f'{100 * x:.1f}' for x in (m[:, 1] if m.shape[1] > 1 else [])))
