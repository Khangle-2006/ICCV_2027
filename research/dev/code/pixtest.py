"""usage: pixtest.py S SET SEED "beta:lam:band:slope[:L],..."   IoU of pixel growth on the stored answers; everything on the GPU"""
import sys, os, time; S, st, seed = sys.argv[1:4]; sys.path[:0] = [S + '/r5/code', S + '/r4/code']; os.environ.setdefault('KK_ROOT', S + '/r3work')
import numpy as np, cv2, torch, torch.nn.functional as F, looks, pixgrow as pg; torch.cuda.set_per_process_memory_fraction(.3); dev = 'cuda'; t0 = time.time(); pack = f'{S}/r5/pack_{st}_s{seed}.npz'
if not os.path.exists(pack):
    A = dict(np.load(f'{S}/r5/ans_{st}_s{seed}.npz')); imgs, im, cen, masks, grp, g0 = looks.base(S, st); n = len(A['sel']); C = np.zeros((n, 448, 448, 3), np.uint8); L = np.full((n, 32, 32), -27., np.float32); Rg = np.zeros((n, 32, 32), bool); T = np.zeros(n, np.float32); Wn = np.zeros((n, 6), int); G = []
    for c in range(n):
        j = A['sel'][c]; l, k = A['pick'][c]; y, x, H, W, th, tw = A['win'][c][l]; a = imgs[im[j]]; C[c, :th * 14, :tw * 14] = cv2.resize(a, (W, H), interpolation=cv2.INTER_AREA if H < a.shape[0] else cv2.INTER_CUBIC)[y:y + th * 14, x:x + tw * 14]; lr = np.log(np.maximum(A['R'][c][l][:th * tw], 1e-12)); g = A['shell'][c][l][:th * tw] <= k; s = np.sort(lr)[::-1]; m = int(g.sum()); T[c] = (s[m - 1] + s[min(m, len(s) - 1)]) / 2; L[c, :th, :tw] = lr.reshape(th, tw); Rg[c, :th, :tw] = g.reshape(th, tw); Wn[c] = A['win'][c][l]; G.append(np.stack([q > 0 for q in masks(j)]))
    hw = np.array([g.shape[1:] for g in G]); mh, mw = hw.max(0); G = np.stack([np.pad(g, ((0, 0), (0, mh - g.shape[1]), (0, mw - g.shape[2]))) for g in G]); np.savez(pack, hw=hw, C=C, L=L, Rg=Rg, T=T, Wn=Wn, G=np.packbits(G, -1), gs=np.array(G.shape), group=A['group'], old=A['iou'])
P = dict(np.load(pack)); n = len(P['C']); Wn = torch.from_numpy(P['Wn']).to(dev); G = torch.from_numpy(np.unpackbits(P['G'], axis=-1, count=int(P['gs'][-1])).astype(bool)).to(dev); hh, ww = G.shape[-2:]; HW = torch.from_numpy(P['hw']).to(dev); print(st, n, f'ready {time.time() - t0:.0f}s', flush=True)


def back(M, w, s):
    """pixel masks of a look -> masks at the size of the ground truth (nearest, as cv2 does it)"""
    y, x, H, W, th, tw = w.T[:, :, None]; h0, w0 = HW[s, 0][:, None], HW[s, 1][:, None]; r0, c0 = torch.arange(hh, device=dev)[None], torch.arange(ww, device=dev)[None]; r = torch.where(r0 < h0, r0 * H // h0 - y, -1); c = torch.where(c0 < w0, c0 * W // w0 - x, -1); ok = ((r >= 0) & (r < th * 14))[:, :, None] & ((c >= 0) & (c < tw * 14))[:, None]; b = torch.arange(len(M), device=dev)[:, None, None]; return M[b, r.clamp(0, 447)[:, :, None], c.clamp(0, 447)[:, None]] & ok


def run(cfg):
    out = []
    for a in range(0, n, 24 * STEP):
        s = slice(a, a + 24); L, T, w = torch.from_numpy(P['L'][s]).to(dev), torch.from_numpy(P['T'][s]).to(dev)[:, None, None], Wn[s]; reg = torch.from_numpy(P['Rg'][s]).to(dev); tok = reg.repeat_interleave(14, 1).repeat_interleave(14, 2)
        if cfg == 'token': M = tok
        else:
            be, la, bd, sl = [float(v) for v in cfg.split(':')[:4]]; loc = cfg.endswith('L'); up = F.interpolate(torch.maximum(L, T - 3)[:, None], (448, 448), mode='bicubic', align_corners=False)[:, 0]; f0 = torch.sigmoid((up - T) * sl); yy = torch.arange(448, device=dev); live = (yy[None] < w[:, 4:5] * 14)[:, :, None] & (yy[None] < w[:, 5:6] * 14)[:, None]; I = pg.lab(torch.from_numpy(P['C'][s]).to(dev).permute(0, 3, 1, 2).float() / 255); base = (f0 > .5) if bd > 0 else tok; M = pg.grow_pixels(I, f0, base & live, live, be, la, int(abs(bd)), iters=int(os.environ.get('IT', 30)), local=loc) > .5 if be > 0 else f0 > .5
        B = back(M, w, s)[:, None]; g = G[s]; out.append(((B & g).sum((2, 3)).float() / (B | g).sum((2, 3)).clamp_min(1)).cpu().numpy())
    return np.concatenate(out)


STEP = int(os.environ.get('STEP', 1)); res = {}
with torch.no_grad():
    for c in ['token'] + sys.argv[4].split(','): t1 = time.time(); r = run(c); res[c] = r; print(f'   {c:22s}', r.mean(0).round(4), f'{time.time() - t1:.1f}s', flush=True)
np.savez(f'{S}/r5/pix_{st}_s{seed}.npz', group=P['group'], **{k.replace(':', '_'): v for k, v in res.items()})
