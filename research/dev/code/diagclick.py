"""Where do further clicks lose? After every click: IoU (token level) of the region picked, of the best stop in any look, of the best stop in the look picked, of the
region R > 1/2.   usage: diagclick.py S READER STAGE2 SET N_CLICKS N_OBJECTS"""
import sys, os, time; S, rd, s2, st, n, mx = sys.argv[1:7]; n, mx = int(n), int(mx); sys.path.insert(0, S + '/r5/code'); os.environ.setdefault('KK_ROOT', S + '/r3work')
import numpy as np, torch, cv2, engine9 as e9, sets5; torch.cuda.set_per_process_memory_fraction(.35); dev = 'cuda'; import looks
imgs, im, cen, masks, grp, g0 = looks.base(S, st); sel = np.sort(np.random.default_rng(3).permutation(len(im))[:mx]); M = [(np.asarray(masks(j)[0]) > 0).astype(np.int8) for j in sel]; I = [imgs[im[j]] if imgs[im[j]].shape[:2] == m.shape else cv2.resize(imgs[im[j]], m.shape[::-1], interpolation=cv2.INTER_CUBIC) for j, m in zip(sel, M)]
m = e9.Model(S, rd, None if s2 == 'none' else s2); R = []; t0 = time.time()
for js in e9.batches(I, range(len(I)), m.ps, bs=12):
    ck = [sets5.Clicker(M[j]) for j in js]; sh = M[js[0]].shape; pred = [np.zeros(sh, bool)] * len(js); cv = []
    for k in range(n):
        new = [e9.frac(c.next(p), sh) for c, p in zip(ck, pred)]
        if k == 0:
            s = m.start(I, js, [[c] for c in new])
            for l in s['L']:
                c = []; tot = []
                for b, j in enumerate(js): y, x, H, W, th, tw = l['w'][b]; g = cv2.resize(M[j].astype(np.float32), (int(W), int(H)), interpolation=cv2.INTER_AREA if H < sh[0] else cv2.INTER_LINEAR); ps = m.ps; c.append(g[y:y + th * ps, x:x + tw * ps].reshape(th, ps, tw, ps).mean((1, 3)).reshape(-1)); tot.append(g.sum() / ps ** 2)
                cv.append((torch.from_numpy(np.stack(c)).to(dev), torch.tensor(tot, device=dev).float()))
        else: m.click(s, new)
        P, o = m.answer(s, sh); P = P.cpu().numpy(); pred = list(P); fin = [sets5.iou(p, M[j]) for p, j in zip(pred, js)]; B = len(js); V = []; H = []
        for (c, tot), r in zip(cv, o['rd']): K = len(r['ks']); z = torch.zeros(B, K + 1, device=dev).scatter_add_(1, r['shell'], c)[:, :K].cumsum(1); V.append(z / (r['ks'] + tot[:, None] - z)); h = (r['R'] > .5).float(); i = (h * c).sum(1); H.append(i / (h.sum(1) + tot - i))
        V = torch.stack(V, 1); ok = torch.from_numpy(np.stack([l['ok'] for l in s['L']], 1)).to(dev); V = torch.where(ok[..., None], V, torch.zeros_like(V)); H = torch.where(ok, torch.stack(H, 1), torch.zeros_like(ok).float()); b = torch.arange(B, device=dev); R.append(np.stack([np.full(B, k + 1), fin, V[b, o['look'], o['stop']].cpu(), V[b, o['look']].amax(-1).cpu(), V.amax((1, 2)).cpu(), H[b, o['look']].cpu(), H.amax(1).cpu(), V[:, 0].amax(-1).cpu(), [float(c[-1][2]) for c in s['clicks']], o['look'].cpu()], 1))
R = np.concatenate(R); print(st, mx, f'{time.time() - t0:.0f}s\nclick | final pixels | token level: picked, best stop same look, best stop any look, R>.5 same look, R>.5 best look, best stop zoom 1 | share positive | look')
for k in range(1, n + 1): print(k, R[R[:, 0] == k][:, 1:].mean(0).round(3))
