"""One elastic system over all looks: the same place seen at two zooms is the same matter, so a coarse token is tied to the mean of the fine tokens that show it.
Best stop per look and over looks, with and without the ties (no training: springs of a trained reader).   usage: couple.py S READER SET N_OBJECTS kappa,kappa,.. [all|next]"""
import sys, os, time; S, rd, st, mx, kp = sys.argv[1:6]; mx = int(mx); kp = [float(v) for v in kp.split(',')]; pairs = sys.argv[6] if len(sys.argv) > 6 else 'next'; sys.path.insert(0, S + '/r5/code'); os.environ.setdefault('KK_ROOT', S + '/r3work')
import numpy as np, torch, cv2, engine9 as e9, nets9 as n9; torch.cuda.set_per_process_memory_fraction(.35); dev = 'cuda'; import looks
imgs, im, cen, masks, grp, g0 = looks.base(S, st); sel = np.sort(np.random.default_rng(5).permutation(len(im))[:mx]); M = [(np.asarray(masks(j)[0]) > 0).astype(np.uint8) for j in sel]; I = [imgs[im[j]] for j in sel]; ce = [cen[j] for j in sel]; m = e9.Model(S, rd); ps = m.ps; t0 = time.time()


def boxes(l, b):
    """token squares of look l in frame fractions: y0, y1 (th), x0, x1 (tw)"""
    y, x, H, W, th, tw = (float(v) for v in l['w'][b]); a = (torch.arange(int(th), device=dev) * ps + y) / H; c = (torch.arange(int(tw), device=dev) * ps + x) / W; return a, a + ps / H, c, c + ps / W


def tie(la, lb, b):
    """coarse look la, fine look lb -> Q (coarse x fine, rows sum to 1), which coarse tokens are fully shown in lb"""
    a, c = boxes(la, b), boxes(lb, b); ov = lambda p0, p1, q0, q1: (torch.minimum(p1[:, None], q1[None]) - torch.maximum(p0[:, None], q0[None])).clamp_min(0) / (p1 - p0)[:, None]; oy, ox = ov(a[0], a[1], c[0], c[1]), ov(a[2], a[3], c[2], c[3]); Q = torch.einsum('ij,kl->ikjl', oy, ox).reshape(len(oy) * len(ox), -1); return Q, Q.sum(1) > .99


R = []
for j in range(len(M)):
    G = M[j]; H0, W0 = I[j].shape[:2]; cx, cy = ce[j][0], ce[j][1]; s = m.start(I, [j], [[(float(cx), float(cy), 1)]]); L = s['L']; n = [l['th'] * l['tw'] for l in L]; o = np.cumsum([0] + n); N = o[-1]; cov, tot = [], []
    for l in L: y, x, HH, WW, th, tw = (int(v) for v in l['w'][0]); g = cv2.resize(G.astype(np.float32), (WW, HH), interpolation=cv2.INTER_AREA if HH < G.shape[0] else cv2.INTER_LINEAR); cov.append(torch.from_numpy(g[y:y + th * ps, x:x + tw * ps].reshape(th, ps, tw, ps).mean((1, 3)).reshape(-1)).to(dev)); tot.append(float(g.sum() / ps ** 2))
    A0 = torch.zeros(N, N, dtype=torch.double, device=dev); deg = []
    for k, l in enumerate(L): a = n9.system(l['W'], l['rho'])[0]; A0[o[k]:o[k + 1], o[k]:o[k + 1]] = a; deg.append(l['W'].sum(-1).mean().item())
    T = torch.zeros_like(A0); P = [(a, b) for a in range(len(L)) for b in range(a + 1, len(L)) if pairs == 'all' or b == a + 1]
    for a, b in P: Q, ok = tie(L[a], L[b], 0); D = torch.zeros(int(ok.sum()), N, dtype=torch.double, device=dev); D[torch.arange(len(D)), o[a] + torch.nonzero(ok)[:, 0]] = 1; D[:, o[b]:o[b + 1]] -= Q[ok].double(); T += D.T @ D * ((deg[a] + deg[b]) / 2)
    idx = torch.tensor([int(l['idx'][0][0]) + int(o[k]) for k, l in enumerate(L)], device=dev); row = []
    for kappa in kp:
        F = torch.linalg.cholesky(A0 + kappa * T); E = torch.zeros(N, len(L), dtype=torch.double, device=dev); E[idx, torch.arange(len(L))] = 1; X = torch.cholesky_solve(E, F); r = (X @ torch.linalg.solve(X[idx], torch.ones(len(L), 1, dtype=torch.double, device=dev)))[:, 0].float().clamp_min(1e-12); v = []
        for k, l in enumerate(L): gr = n9.Grown(l['u'], l['th'], l['tw'], idx[None, None, k] - int(o[k]), l['W'], r[None, None, o[k]:o[k + 1]], f=l['f']); i = gr.prefix(cov[k][None, None]); v.append(float((i / (gr.ks + tot[k] - i)).max()))
        row.append(v + [max(v)])
    R.append(row)
R = np.array(R); print(rd, st, len(R), f'{time.time() - t0:.0f}s, ties between', pairs, 'looks | best stop at zoom 1, 1.5, 2, 3, best look')
for k, v in zip(kp, R.mean(0)): print(f'kappa {k:6g}', v.round(3))
