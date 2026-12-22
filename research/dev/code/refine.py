"""Sharper borders for a chosen token region, tested without the network on stored answers (answers.py).
usage: refine.py S SET SEED PART NPARTS  -> r5/ref_SET_PART.npz (IoU per poke and method)"""
import sys, os; S, st, seed, part, nparts = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]); CF = [tuple(float(v) for v in c.split(':')) for c in sys.argv[6].split(',')]; sys.path[:0] = [S + '/r4/code']; os.environ.setdefault('KK_ROOT', S + '/r3work')
import numpy as np, cv2, looks, scipy.sparse as sp, scipy.sparse.linalg as sl; cv2.setNumThreads(1)
A = {k: v for k, v in np.load(f'{S}/r5/ans_{st}_s{seed}.npz').items()}; imgs, im, cen, masks, grp, g0 = looks.base(S, st); N = 448


def guided(I, p, r, eps):
    b = lambda x: cv2.boxFilter(x, -1, (2 * r + 1, 2 * r + 1)); mI = b(I); mp = b(p); cov = np.stack([b(I[..., c] * p) - mI[..., c] * mp for c in range(3)], -1); v = np.zeros(I.shape[:2] + (3, 3), np.float32)
    for i in range(3):
        for j in range(3): v[..., i, j] = b(I[..., i] * I[..., j]) - mI[..., i] * mI[..., j] + (eps if i == j else 0)
    a = np.linalg.solve(v, cov[..., None])[..., 0]; q = mp - (a * mI).sum(-1); return (np.stack([b(a[..., c]) for c in range(3)], -1) * I).sum(-1) + b(q)


def walker(I, f0, reg, beta, lam, band=14):
    """pixel springs in a band around the border: min sum w_ij (f_i - f_j)^2 + lam sum (f_i - f0_i)^2 ; fixed outside the band"""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * band + 1,) * 2); m = reg.astype(np.uint8); inn, out = cv2.erode(m, k) > 0, cv2.dilate(m, k) == 0; unk = ~(inn | out)
    if unk.sum() < 10: return reg
    h, w = reg.shape; idx = -np.ones((h, w), int); idx[unk] = np.arange(unk.sum()); n = int(unk.sum()); diag = np.full(n, lam, float); rhs = lam * f0[unk].astype(float); r_, c_, v_ = [], [], []
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        a = (slice(0, h - dy), slice(max(0, -dx), w - max(0, dx))); b = (slice(dy, h), slice(max(0, dx), w + min(0, dx))); wt = np.exp(-beta * ((I[a] - I[b]) ** 2).sum(-1)) / np.hypot(dy, dx); ia, ib = idx[a], idx[b]; fa, fb = inn[a].astype(float), inn[b].astype(float)
        g = (ia >= 0) & (ib >= 0); r_ += [ia[g], ib[g]]; c_ += [ib[g], ia[g]]; v_ += [-wt[g], -wt[g]]; np.add.at(diag, ia[ia >= 0], wt[ia >= 0]); np.add.at(diag, ib[ib >= 0], wt[ib >= 0]); g = (ia >= 0) & (ib < 0); np.add.at(rhs, ia[g], wt[g] * fb[g]); g = (ib >= 0) & (ia < 0); np.add.at(rhs, ib[g], wt[g] * fa[g])
    M = sp.csr_matrix((np.concatenate(v_), (np.concatenate(r_), np.concatenate(c_))), (n, n)) + sp.diags(diag); x, _ = sl.cg(M, rhs, x0=f0[unk].astype(float), maxiter=60, M=sp.diags(1 / diag)); o = inn.copy(); o[unk] = x > .5; return o


META = ['token', 'smooth'] + [f'b{a:g} l{b:g} band{c:g} s{d:g}' for a, b, c, d in CF]; rows = []; ids = np.arange(len(A['sel']))[part::nparts]
for c in ids:
    j = A['sel'][c]; l, k = A['pick'][c]; y, x, H, W, th, tw = A['win'][c][l]; R = A['R'][c][l][:th * tw]; sh = A['shell'][c][l][:th * tw]; reg = (sh <= k).reshape(th, tw); lr = np.log(np.maximum(R, 1e-12)).reshape(th, tw).astype(np.float32); n = reg.sum(); s = np.sort(lr.reshape(-1))[::-1]; t = (s[n - 1] + s[min(n, len(s) - 1)]) / 2; lr.reshape(-1)[lr.reshape(-1) >= 0] = 0
    big = cv2.resize(imgs[im[j]], (W, H), interpolation=cv2.INTER_AREA if H < imgs[im[j]].shape[0] else cv2.INTER_CUBIC)[y:y + th * 14, x:x + tw * 14]; I = cv2.cvtColor(big, cv2.COLOR_RGB2LAB).astype(np.float32) / 255; tok = np.kron(reg, np.ones((14, 14))) > 0; up = cv2.resize(np.maximum(lr, t - 3), (tw * 14, th * 14), interpolation=cv2.INTER_CUBIC); sm = up >= t; q = np.sort(up.reshape(-1))[::-1]; sa = up >= q[min(int(n * 196), len(q)) - 1]; F0 = lambda s_: (1 / (1 + np.exp(-(up - t) * s_))).astype(np.float32); C = [tok, sm] + [walker(I, F0(s_), sm, be, la, int(bd)) for be, la, bd, s_ in CF]
    G = []; rr = []
    for m in masks(j)[:1]:
        m = (m > 0).astype(np.uint8); full = [np.zeros((H, W), np.uint8) for _ in C]; hh, ww = m.shape
        def back(M): f = np.zeros((H, W), np.uint8); f[y:y + th * 14, x:x + tw * 14] = M; return cv2.resize(f, (ww, hh), interpolation=cv2.INTER_LINEAR if False else cv2.INTER_NEAREST) > 0
        g = m > 0; iou = lambda M: (M & g).sum() / max((M | g).sum(), 1); rr = [iou(back(M)) for M in C]
    rows.append(rr)
np.savez(f'{S}/r5/ref_{st}_{part}.npz', ids=ids, r=np.array(rows), names=np.array(META))
